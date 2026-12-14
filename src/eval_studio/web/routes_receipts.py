"""Receipts Vault, Verification, Offline Re-Scoring, Noise Floor, and Multi-Run Compare."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from fastapi import APIRouter, Depends, HTTPException, Query

from eval_studio.cache.triage_store import ClinicianReviewRecord, TriageStore
from eval_studio.core.execution import validate_filter_names
from eval_studio.core.gate import GatePolicy, evaluate_gate
from eval_studio.core.runner import build_judge_from_args, rescore_receipt
from eval_studio.core.schema import FilterEnsembleSpec, ScoredSample, TaskSpec
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.receipts.triage import (
    SingleTriageFilter,
    compute_triage_summary,
    stream_filtered_samples,
)
from eval_studio.receipts.verify import verify_receipt
from eval_studio.stats.ablation import (
    AblationArmInput,
    PromptRubricDiff,
    compute_harness_ablation,
    compute_prompt_rubric_diff,
)
from eval_studio.stats.aggregation import mcnemar_test
from eval_studio.stats.inference import (
    apply_multiplicity_correction,
    cluster_bootstrap_ci,
    compute_repeat_variance_from_samples,
    detect_cluster_ids,
    paired_cluster_bootstrap_test,
)
from eval_studio.stats.noise_floor import measure_noise_floor
from eval_studio.stats.subgroups import (
    SubgroupReceiptInput,
    compute_pareto_frontier,
    compute_subgroup_matrix,
)
from eval_studio.tasks.loader import load_task_spec
from eval_studio.tasks.slice_export import export_slice_as_byot_task
from eval_studio.web.routes_runs import launch_background_run
from eval_studio.web.schemas import (
    AblationRequest,
    AblationResponse,
    AblationRowSchema,
    CategoryBreakdownEntry,
    ClinicianReviewItem,
    ClinicianReviewRequest,
    ClinicianReviewResponse,
    CompareMetricEntry,
    CompareRequest,
    CompareResponse,
    CompareRunSummary,
    DiffHunkLineSchema,
    FieldDiffSchema,
    GateCheckSchema,
    GateRequest,
    GateResponse,
    InterJudgeAgreementSummary,
    ItemDiff,
    McNemarSummary,
    MetricCoverageDiffResponse,
    MetricDeltaResponse,
    NoiseFloorRequest,
    NoiseFloorResponse,
    PairedBootstrapSummary,
    PairwiseComparison,
    ParetoFrontierSchema,
    ParetoPointSchema,
    PromptRubricDiffSchema,
    ReceiptCalibrationResponse,
    ReceiptDetailResponse,
    ReceiptListItem,
    ReceiptSamplesResponse,
    ReceiptsListResponse,
    RerunFailedRequest,
    RescoreRequest,
    RescoreResponse,
    RunLaunchRequest,
    RunLaunchResponse,
    SampleTriageItem,
    SampleTriageRequest,
    SampleTriageResponse,
    SliceExportRequest,
    SliceExportResponse,
    SubgroupCellSchema,
    SubgroupMatrixSchema,
    SubgroupRowSchema,
    TriageSummaryResponse,
    VarianceDecompositionSummary,
    VerifyReceiptResponse,
)
from eval_studio.web.server import (
    AppState,
    assert_unsafe_plugins_allowed,
    get_studio_state,
)

router = APIRouter(prefix="/api/receipts", tags=["receipts"])

StateDep = Annotated[AppState, Depends(get_studio_state)]

_SAFE_DIR_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _discover_receipt_dirs(receipts_dir: Path) -> list[Path]:
    """Find receipt directories containing manifest.json, skipping _subtask_* folders."""
    if not receipts_dir.is_dir():
        return []
    found: list[Path] = []
    for entry in sorted(receipts_dir.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name.startswith("_subtask_"):
            continue
        if (entry / "manifest.json").is_file():
            found.append(entry)
    return found


def _resolve_receipt_dir(receipt_id: str, state: AppState) -> Path:
    """Resolve a receipt directory by dir_name or manifest.run_id safely inside receipts_dir."""
    cleaned = receipt_id.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned:
        raise HTTPException(status_code=400, detail=f"Invalid receipt_id: {receipt_id}")

    root = state.config.receipts_dir.resolve()
    direct = (root / cleaned).resolve()
    if direct.is_relative_to(root) and (direct / "manifest.json").is_file():
        return direct

    for candidate in _discover_receipt_dirs(root):
        try:
            manifest = ReceiptManifest.model_validate_json(
                (candidate / "manifest.json").read_text(encoding="utf-8")
            )
            if manifest.run_id == cleaned or candidate.name == cleaned:
                return candidate
        except Exception:
            continue

    raise HTTPException(status_code=404, detail=f"Receipt not found: {receipt_id}")


def _load_manifest_and_samples(receipt_dir: Path) -> tuple[ReceiptManifest, list[ScoredSample]]:
    manifest_path = receipt_dir / "manifest.json"
    samples_path = receipt_dir / "samples.jsonl"
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail=f"Missing manifest.json in {receipt_dir.name}")
    manifest = ReceiptManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    samples: list[ScoredSample] = []
    if samples_path.is_file():
        for line in samples_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped:
                samples.append(ScoredSample.model_validate_json(stripped))
    return manifest, samples


def _extract_sample_decision(sample: ScoredSample) -> str:
    """Extract primary string decision from filtered responses or raw responses."""
    for outputs in sample.filtered_responses.values():
        if outputs:
            return str(outputs[0]).strip()
    if sample.raw_responses:
        return (sample.raw_responses[0].text or "").strip()
    return ""


def _flatten_sample_scores(sample: ScoredSample) -> dict[str, float]:
    """Flatten ScoredSample.metrics (filter -> metric -> score) matching manifest metric keys."""
    flat: dict[str, float] = {}
    for filter_name, m_map in sample.metrics.items():
        for m_name, val in m_map.items():
            fval = float(val)
            flat[f"{filter_name}:{m_name}"] = fval
            if m_name not in flat:
                flat[m_name] = fval
    return flat


def _primary_metric_name(manifest: ReceiptManifest) -> str | None:
    if not manifest.metrics:
        return None
    for preferred in ("exact_match", "acc", "acc_norm", "acc_bytes", "llm_judge", "f1"):
        if preferred in manifest.metrics:
            return preferred
    return next(iter(manifest.metrics.keys()))


def _load_sample_category_map(manifest: ReceiptManifest) -> dict[str, str]:
    """Load sample_id -> category mapping from task YAML metadata.items when available."""
    if not manifest.task_path:
        return {}
    task_file = Path(manifest.task_path)
    if not task_file.is_file():
        return {}
    try:
        spec = load_task_spec(task_file)
    except Exception:
        return {}
    raw_items = spec.metadata.get("items")
    if not isinstance(raw_items, list):
        return {}
    mapping: dict[str, str] = {}
    for entry in raw_items:
        if isinstance(entry, dict):
            sid = str(entry.get("sample_id") or entry.get("item_id") or "").strip()
            cat = str(entry.get("category") or "").strip()
            if sid and cat:
                mapping[sid] = cat
    return mapping


def _is_binary_scores(values: list[float]) -> bool:
    return bool(values) and all(v in (0.0, 1.0) for v in values)


@router.get("", response_model=ReceiptsListResponse)
def list_receipts(state: StateDep) -> ReceiptsListResponse:
    """List all Portable Eval Receipts sorted newest-first."""
    items: list[ReceiptListItem] = []
    ws = state.config.workspace_dir.resolve()

    for receipt_dir in _discover_receipt_dirs(state.config.receipts_dir):
        try:
            manifest = ReceiptManifest.model_validate_json(
                (receipt_dir / "manifest.json").read_text(encoding="utf-8")
            )
        except Exception:
            continue

        rel_path = (
            receipt_dir.resolve().relative_to(ws).as_posix()
            if receipt_dir.resolve().is_relative_to(ws)
            else receipt_dir.resolve().as_posix()
        )
        metrics_dict = {k: v.model_dump(mode="json") for k, v in manifest.metrics.items()}
        items.append(
            ReceiptListItem(
                run_id=manifest.run_id,
                dir_name=receipt_dir.name,
                path=rel_path,
                created_at_utc=manifest.created_at_utc,
                backend=manifest.backend,
                model_id=manifest.model_id,
                task_name=manifest.task_name,
                total_cost_usd=manifest.total_cost_usd,
                total_prompt_tokens=manifest.total_prompt_tokens,
                total_completion_tokens=manifest.total_completion_tokens,
                metrics=metrics_dict,
                task_sha256=manifest.task_sha256,
                manifest_sha256=manifest.manifest_sha256,
                source_paper_path=manifest.source_paper_path,
                source_paper_sha256=manifest.source_paper_sha256,
                audit_flags=list(manifest.audit_flags),
                reportable=manifest.reportable,
                safety_gate_passed=manifest.safety_gate_passed,
                critical_harm_count=manifest.critical_harm_count,
            )
        )

    items.sort(key=lambda r: r.created_at_utc, reverse=True)
    return ReceiptsListResponse(receipts=items)


# Static POST routes MUST be registered before /{receipt_id} to avoid path shadowing.


@router.post("/noise-floor", response_model=NoiseFloorResponse)
def compute_noise_floor_endpoint(
    payload: NoiseFloorRequest,
    state: StateDep,
) -> NoiseFloorResponse:
    """Compute item-level decision flip rate between two receipts."""
    base_dir = _resolve_receipt_dir(payload.baseline_id, state)
    pert_dir = _resolve_receipt_dir(payload.perturbed_id, state)
    _, base_samples = _load_manifest_and_samples(base_dir)
    _, pert_samples = _load_manifest_and_samples(pert_dir)

    if len(base_samples) != len(pert_samples):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Sample count mismatch: baseline has {len(base_samples)} samples, "
                f"perturbed has {len(pert_samples)}."
            ),
        )

    pert_map = {s.sample_id: _extract_sample_decision(s) for s in pert_samples}
    base_decisions: list[str] = []
    pert_decisions: list[str] = []
    for sample in base_samples:
        if sample.sample_id in pert_map:
            base_decisions.append(_extract_sample_decision(sample))
            pert_decisions.append(pert_map[sample.sample_id])

    if len(base_decisions) != len(base_samples):
        raise HTTPException(
            status_code=422,
            detail="Baseline and perturbed receipts do not share identical sample_ids.",
        )

    report = measure_noise_floor(
        base_decisions,
        pert_decisions,
        perturbation=payload.perturbation,
    )
    return NoiseFloorResponse(
        n_decisions=report.n_decisions,
        n_flips=report.n_flips,
        flip_rate=report.flip_rate,
        perturbation=report.perturbation,
    )


@router.post("/compare", response_model=CompareResponse)
def compare_receipts_endpoint(
    payload: CompareRequest,
    state: StateDep,
) -> CompareResponse:
    """Compare multiple receipts with CIs, paired bootstrap, McNemar, and category breakdown."""
    loaded: list[tuple[str, Path, ReceiptManifest, list[ScoredSample]]] = []
    for rid in payload.receipt_ids:
        rdir = _resolve_receipt_dir(rid, state)
        manifest, samples = _load_manifest_and_samples(rdir)
        loaded.append((rid, rdir, manifest, samples))

    runs_out: list[CompareRunSummary] = []
    triage_store = TriageStore(state.effective_cache_dir())
    # Track category / task breakdown: (group, category) -> {receipt_id: [scores]}
    cat_scores: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for rid, rdir, manifest, samples in loaded:
        cids_run, ckey_run = detect_cluster_ids(samples, cluster_by=payload.cluster_by)
        n_clusters_run = len(set(cids_run)) if cids_run else None
        use_cluster_run = (
            payload.bootstrap_mode == "cluster"
            or (payload.bootstrap_mode == "auto" and ckey_run is not None)
        )
        metric_entries: dict[str, CompareMetricEntry] = {}
        for m_name, m_sum in manifest.metrics.items():
            se = m_sum.stderr if m_sum.stderr is not None else 0.0
            ci_low = m_sum.value - 1.96 * se
            ci_high = m_sum.value + 1.96 * se
            if (
                use_cluster_run
                and samples
                and n_clusters_run is not None
                and n_clusters_run < len(samples)
            ):
                pairs = [
                    (sc, cid)
                    for s, cid in zip(samples, cids_run, strict=True)
                    if (sc := _flatten_sample_scores(s).get(m_name)) is not None
                ]
                if pairs:
                    cres = cluster_bootstrap_ci(
                        [p[0] for p in pairs],
                        [p[1] for p in pairs],
                        bootstrap_iters=payload.bootstrap_iters,
                    )
                    ci_low = cres.ci_low
                    ci_high = cres.ci_high
            metric_entries[m_name] = CompareMetricEntry(
                value=m_sum.value,
                stderr=m_sum.stderr,
                ci_low=ci_low,
                ci_high=ci_high,
                n_samples=m_sum.n_samples,
                unresolved=m_sum.unresolved,
            )

        latencies = [
            r.latency_ms
            for s in samples
            for r in s.raw_responses
            if r.latency_ms is not None and r.latency_ms >= 0.0
        ]
        mean_latency = (sum(latencies) / len(latencies)) if latencies else None

        prim = _primary_metric_name(manifest)
        var_raw = manifest.variance_decomposition
        if var_raw is None:
            v_res = compute_repeat_variance_from_samples(samples, prim)
            if v_res is not None:
                var_raw = {
                    "within_item_variance": v_res.within_item_variance,
                    "between_item_variance": v_res.between_item_variance,
                    "total_variance": v_res.total_variance,
                    "icc": v_res.icc,
                    "n_items": v_res.n_items,
                    "mean_repeats": v_res.mean_repeats,
                }
        var_summary = (
            VarianceDecompositionSummary.model_validate(var_raw)
            if isinstance(var_raw, dict)
            else None
        )
        ija_summary = (
            InterJudgeAgreementSummary.model_validate(manifest.inter_judge_agreement)
            if isinstance(manifest.inter_judge_agreement, dict)
            else None
        )

        reviews_for_run = triage_store.get_clinician_reviews(rdir.name)
        cal_resp = (
            _compute_receipt_calibration(rdir.name, samples, reviews_for_run, manifest)
            if reviews_for_run
            else None
        )

        runs_out.append(
            CompareRunSummary(
                receipt_id=rid,
                run_id=manifest.run_id,
                dir_name=rdir.name,
                model_id=manifest.model_id,
                backend=manifest.backend,
                task_name=manifest.task_name,
                total_cost_usd=manifest.total_cost_usd,
                total_prompt_tokens=manifest.total_prompt_tokens,
                total_completion_tokens=manifest.total_completion_tokens,
                mean_latency_ms=mean_latency,
                source_paper_path=manifest.source_paper_path,
                audit_flags=list(manifest.audit_flags),
                reportable=manifest.reportable,
                safety_gate_passed=manifest.safety_gate_passed,
                critical_harm_count=manifest.critical_harm_count,
                critical_harm_rate=manifest.critical_harm_rate,
                severity_weighted_score=manifest.severity_weighted_score,
                inter_judge_agreement=ija_summary,
                variance_decomposition=var_summary,
                n_clusters=n_clusters_run,
                cluster_by=ckey_run,
                clinician_calibration=cal_resp,
                metrics=metric_entries,
            )
        )

        # Populate category breakdown from sample scores (using task item categories when present)
        prim = _primary_metric_name(manifest)
        group_label = manifest.task_name
        cat_map = _load_sample_category_map(manifest)
        default_cat = (
            Path(manifest.source_paper_path).stem if manifest.source_paper_path else "overall"
        )
        for s in samples:
            s_scores = _flatten_sample_scores(s)
            if prim is None or prim not in s_scores:
                continue
            cat = cat_map.get(s.sample_id, default_cat)
            cat_scores[(group_label, cat)][rid].append(s_scores[prim])

    # Determine baseline
    baseline_idx = 0
    if payload.baseline_id:
        for i, (rid, rdir, manifest, _) in enumerate(loaded):
            if payload.baseline_id in (rid, rdir.name, manifest.run_id):
                baseline_idx = i
                break

    base_rid, _, base_manifest, base_samples = loaded[baseline_idx]
    base_by_id = {s.sample_id: s for s in base_samples}

    pairwise_out: list[PairwiseComparison] = []
    for idx, (chal_rid, _, chal_manifest, chal_samples) in enumerate(loaded):
        if idx == baseline_idx:
            continue

        shared_metrics = [m for m in base_manifest.metrics if m in chal_manifest.metrics]
        if not shared_metrics:
            continue
        metric_name = shared_metrics[0]

        chal_by_id = {s.sample_id: s for s in chal_samples}
        common_ids = [sid for sid in base_by_id if sid in chal_by_id]
        if not common_ids:
            continue
        if len(base_samples) != len(chal_samples) or len(common_ids) != len(base_samples):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Cannot run paired comparison between '{base_rid}' ({len(base_samples)} "
                    f"samples) and '{chal_rid}' ({len(chal_samples)} samples): sample sets differ."
                ),
            )

        scores_a: list[float] = []
        scores_b: list[float] = []
        decisions_a: list[str] = []
        decisions_b: list[str] = []
        item_diffs: list[ItemDiff] = []

        for sid in common_ids:
            sa = base_by_id[sid]
            sb = chal_by_id[sid]
            scores_map_a = _flatten_sample_scores(sa)
            scores_map_b = _flatten_sample_scores(sb)
            if metric_name not in scores_map_a or metric_name not in scores_map_b:
                continue
            va = scores_map_a[metric_name]
            vb = scores_map_b[metric_name]
            scores_a.append(va)
            scores_b.append(vb)
            da = _extract_sample_decision(sa)
            db = _extract_sample_decision(sb)
            decisions_a.append(da)
            decisions_b.append(db)
            if va != vb:
                item_diffs.append(
                    ItemDiff(
                        sample_id=sid,
                        input_text=sa.input_text or sb.input_text,
                        target=sa.target,
                        baseline_score=va,
                        challenger_score=vb,
                        baseline_output=da,
                        challenger_output=db,
                    )
                )

        if not scores_a:
            continue

        nf = measure_noise_floor(decisions_a, decisions_b, perturbation="model_comparison")
        nf_summary = NoiseFloorResponse(
            n_decisions=nf.n_decisions,
            n_flips=nf.n_flips,
            flip_rate=nf.flip_rate,
            perturbation=nf.perturbation,
        )

        base_cids, base_ckey = detect_cluster_ids(base_samples, cluster_by=payload.cluster_by)
        base_cmap = {
            s.sample_id: cid for s, cid in zip(base_samples, base_cids, strict=True)
        }
        use_cluster = (
            payload.bootstrap_mode == "cluster"
            or (payload.bootstrap_mode == "auto" and base_ckey is not None)
        )
        pair_clusters = [
            base_cmap.get(sid, sid)
            for sid in common_ids
            if metric_name in _flatten_sample_scores(base_by_id[sid])
            and metric_name in _flatten_sample_scores(chal_by_id[sid])
        ]
        pb = paired_cluster_bootstrap_test(
            scores_a,
            scores_b,
            cluster_ids=pair_clusters if use_cluster else None,
            bootstrap_iters=payload.bootstrap_iters,
            noise_floor=(nf.flip_rate * 0.25) if nf.flip_rate > 0.0 else 0.0,
        )
        pb_summary = PairedBootstrapSummary(
            mean_delta=pb.mean_delta,
            ci_low=pb.ci_low,
            ci_high=pb.ci_high,
            p_value=pb.p_value,
            significant=pb.significant,
            stderr=pb.stderr,
            iters_executed=pb.iters_executed,
            seed=pb.seed,
        )

        mcnemar_summary: McNemarSummary | None = None
        raw_p = pb.p_value
        if _is_binary_scores(scores_a) and _is_binary_scores(scores_b):
            mc = mcnemar_test(scores_a, scores_b)
            mcnemar_summary = McNemarSummary(
                n_items=mc.n_items,
                n_01=mc.n_01,
                n_10=mc.n_10,
                statistic=mc.statistic,
                p_value=mc.p_value,
                exact=mc.exact,
                delta=mc.delta,
            )
            raw_p = mc.p_value

        unresolved = pb.unresolved
        pairwise_out.append(
            PairwiseComparison(
                baseline_id=base_rid,
                challenger_id=chal_rid,
                metric=metric_name,
                paired_bootstrap=pb_summary,
                mcnemar=mcnemar_summary,
                noise_floor=nf_summary,
                p_value_raw=raw_p,
                bootstrap_mode=pb.bootstrap_mode,
                n_clusters=pb.n_clusters,
                cluster_by=base_ckey,
                unresolved=unresolved,
                item_diffs=item_diffs,
            )
        )

    if pairwise_out:
        mult = apply_multiplicity_correction(
            [p.p_value_raw if p.p_value_raw is not None else 1.0 for p in pairwise_out]
        )
        for idx, pair in enumerate(pairwise_out):
            pairwise_out[idx] = pair.model_copy(
                update={
                    "p_adj_bh": mult.p_adj_bh[idx],
                    "p_adj_holm": mult.p_adj_holm[idx],
                    "multiplicity_flipped": mult.multiplicity_flipped[idx],
                }
            )

    category_breakdown: list[CategoryBreakdownEntry] = []
    for (group, category), by_run in sorted(cat_scores.items()):
        avg_scores = {
            rid: (sum(vals) / len(vals)) for rid, vals in by_run.items() if vals
        }
        counts = {rid: len(vals) for rid, vals in by_run.items()}
        category_breakdown.append(
            CategoryBreakdownEntry(
                group=group,
                category=category,
                scores=avg_scores,
                counts=counts,
            )
        )

    prim_compare_metric = _primary_metric_name(base_manifest) or "exact_match"
    sg_inputs = [
        SubgroupReceiptInput(receipt_id=rid, manifest=manifest, samples=samples)
        for rid, _, manifest, samples in loaded
    ]
    pareto_res = compute_pareto_frontier(sg_inputs, prim_compare_metric)
    pareto_schema = ParetoFrontierSchema(
        metric=pareto_res.metric,
        cost_frontier=[
            ParetoPointSchema(
                receipt_id=p.receipt_id,
                run_id=p.run_id,
                model_id=p.model_id,
                score=p.score,
                x_value=p.x_value,
                x_kind=p.x_kind,
                pareto_optimal=p.pareto_optimal,
                dominated_by=p.dominated_by,
                reportable=p.reportable,
                safety_gate_passed=p.safety_gate_passed,
            )
            for p in pareto_res.cost_frontier
        ],
        latency_frontier=[
            ParetoPointSchema(
                receipt_id=p.receipt_id,
                run_id=p.run_id,
                model_id=p.model_id,
                score=p.score,
                x_value=p.x_value,
                x_kind=p.x_kind,
                pareto_optimal=p.pareto_optimal,
                dominated_by=p.dominated_by,
                reportable=p.reportable,
                safety_gate_passed=p.safety_gate_passed,
            )
            for p in pareto_res.latency_frontier
        ],
    )
    sg_res = compute_subgroup_matrix(
        sg_inputs,
        prim_compare_metric,
        baseline_id=base_rid,
    )
    sg_schema = SubgroupMatrixSchema(
        metric=sg_res.metric,
        detected_field=sg_res.detected_field,
        categories=sg_res.categories,
        baseline_id=sg_res.baseline_id,
        rows=[
            SubgroupRowSchema(
                receipt_id=r.receipt_id,
                run_id=r.run_id,
                model_id=r.model_id,
                is_baseline=r.is_baseline,
                cells={
                    cat: SubgroupCellSchema(
                        category=cell.category,
                        n=cell.n,
                        score=cell.score,
                        ci_low=cell.ci_low,
                        ci_high=cell.ci_high,
                        delta_vs_baseline=cell.delta_vs_baseline,
                        critical_harm_count=cell.critical_harm_count,
                    )
                    for cat, cell in r.cells.items()
                },
            )
            for r in sg_res.rows
        ],
    )
    prompt_diffs = [
        _prompt_diff_to_schema(
            compute_prompt_rubric_diff(
                base_manifest,
                cand_manifest,
                baseline_id=base_rid,
                candidate_id=cand_rid,
            )
        )
        for cand_rid, _, cand_manifest, _ in loaded
        if cand_rid != base_rid
    ]

    return CompareResponse(
        runs=runs_out,
        pairwise=pairwise_out,
        category_breakdown=category_breakdown,
        pareto_frontier=pareto_schema,
        subgroup_matrix=sg_schema,
        prompt_rubric_diffs=prompt_diffs,
    )


def _prompt_diff_to_schema(diff: PromptRubricDiff) -> PromptRubricDiffSchema:
    return PromptRubricDiffSchema(
        baseline_id=diff.baseline_id,
        candidate_id=diff.candidate_id,
        has_changes=diff.has_changes,
        fields=[
            FieldDiffSchema(
                field=f.field,
                changed=f.changed,
                hash_only_changed=f.hash_only_changed,
                baseline_hash=f.baseline_hash,
                candidate_hash=f.candidate_hash,
                lines=[DiffHunkLineSchema(kind=ln.kind, text=ln.text) for ln in f.lines],
            )
            for f in diff.fields
        ],
    )


@router.post("/ablation", response_model=AblationResponse)
def run_ablation_endpoint(
    payload: AblationRequest,
    state: StateDep,
) -> AblationResponse:
    """Compute controlled harness ablation deltas, varying factors, and efficiency lift."""
    arms: list[AblationArmInput] = []
    for rid in payload.receipt_ids:
        rdir = _resolve_receipt_dir(rid, state)
        manifest, samples = _load_manifest_and_samples(rdir)
        arms.append(AblationArmInput(receipt_id=rid, manifest=manifest, samples=samples))

    res = compute_harness_ablation(
        arms,
        baseline_id=payload.baseline_id,
        metric=payload.metric,
        cluster_by=payload.cluster_by,
    )
    base_arm = next((a for a in arms if a.receipt_id == res.baseline_id), arms[0])
    abl_diffs = [
        _prompt_diff_to_schema(
            compute_prompt_rubric_diff(
                base_arm.manifest,
                arm.manifest,
                baseline_id=base_arm.receipt_id,
                candidate_id=arm.receipt_id,
            )
        )
        for arm in arms
        if arm.receipt_id != base_arm.receipt_id
    ]
    return AblationResponse(
        metric=res.metric,
        baseline_id=res.baseline_id,
        model_locked=res.model_locked,
        model_ids=res.model_ids,
        varying_factors=res.varying_factors,
        cluster_by=res.cluster_by,
        n_clusters=res.n_clusters,
        bootstrap_mode=res.bootstrap_mode,
        warnings=res.warnings,
        prompt_rubric_diffs=abl_diffs,
        rows=[
            AblationRowSchema(
                receipt_id=r.receipt_id,
                run_id=r.run_id,
                model_id=r.model_id,
                is_baseline=r.is_baseline,
                harness_config=r.harness_config,
                varying_values=r.varying_values,
                n_samples=r.n_samples,
                score=r.score,
                delta_vs_baseline=r.delta_vs_baseline,
                delta_ci_low=r.delta_ci_low,
                delta_ci_high=r.delta_ci_high,
                p_value_raw=r.p_value_raw,
                p_adj_bh=r.p_adj_bh,
                unresolved=r.unresolved,
                total_cost_usd=r.total_cost_usd,
                cost_delta_usd=r.cost_delta_usd,
                median_latency_ms=r.median_latency_ms,
                latency_delta_ms=r.latency_delta_ms,
                total_tokens=r.total_tokens,
                tokens_delta=r.tokens_delta,
                score_delta_per_dollar=r.score_delta_per_dollar,
                score_delta_per_1k_tokens=r.score_delta_per_1k_tokens,
                safety_gate_passed=r.safety_gate_passed,
                critical_harm_count=r.critical_harm_count,
                reportable=r.reportable,
            )
            for r in res.rows
        ],
    )


@router.post("/gate", response_model=GateResponse)
def run_gate_endpoint(
    payload: GateRequest,
    state: StateDep,
) -> GateResponse:
    """Evaluate the 5-check CI regression gate on a candidate receipt."""
    cand_dir = _resolve_receipt_dir(payload.candidate_id, state)
    base_dir = _resolve_receipt_dir(payload.baseline_id, state) if payload.baseline_id else None
    policy = GatePolicy(
        metric=payload.metric,
        min_score=payload.min_score,
        max_regression=payload.max_regression,
        alpha=payload.alpha,
        require_stat_sig=payload.require_stat_sig,
        cluster_by=payload.cluster_by,
        max_critical_harm=payload.max_critical_harm,
        max_cost_usd=payload.max_cost_usd,
        max_p95_latency_ms=payload.max_p95_latency_ms,
        allow_unreportable=payload.allow_unreportable,
    )
    rep = evaluate_gate(cand_dir, baseline_dir=base_dir, policy=policy)
    cli_parts = [
        "eval-studio",
        "gate",
        "--candidate",
        f"receipts/{payload.candidate_id}",
    ]
    if payload.baseline_id:
        cli_parts.extend(["--baseline", f"receipts/{payload.baseline_id}"])
    cli_parts.extend(["--metric", rep.metric, "--max-regression", str(payload.max_regression)])
    if payload.min_score is not None:
        cli_parts.extend(["--min-score", str(payload.min_score)])
    cli_parts.extend(["--max-critical-harm", str(payload.max_critical_harm)])
    if payload.max_cost_usd is not None:
        cli_parts.extend(["--max-cost-usd", str(payload.max_cost_usd)])
    if payload.max_p95_latency_ms is not None:
        cli_parts.extend(["--max-p95-latency-ms", str(payload.max_p95_latency_ms)])
    if payload.allow_unreportable:
        cli_parts.append("--allow-unreportable")

    return GateResponse(
        passed=rep.passed,
        exit_code=rep.exit_code,
        candidate_id=rep.candidate_id,
        baseline_id=rep.baseline_id,
        metric=rep.metric,
        checks=[
            GateCheckSchema(
                name=c.name,
                passed=c.passed,
                severity=c.severity,
                message=redact_secrets(c.message),
                details=c.details,
            )
            for c in rep.checks
        ],
        summary=rep.summary,
        cli_command=redact_secrets(" ".join(cli_parts)),
    )


@router.get("/{receipt_id}", response_model=ReceiptDetailResponse)
def get_receipt_detail(receipt_id: str, state: StateDep) -> ReceiptDetailResponse:
    """Return full manifest, report.md, and total sample count for a receipt."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    manifest, samples = _load_manifest_and_samples(receipt_dir)
    report_path = receipt_dir / "report.md"
    report_md = report_path.read_text(encoding="utf-8") if report_path.is_file() else ""

    return ReceiptDetailResponse(
        manifest=manifest.model_dump(mode="json"),
        report_md=report_md,
        total_samples=len(samples),
    )


def _compute_receipt_calibration(
    receipt_id: str,
    samples: list[ScoredSample],
    reviews: dict[str, ClinicianReviewRecord],
    manifest: ReceiptManifest,
) -> ReceiptCalibrationResponse:
    summary = TriageStore().get_receipt_calibration_summary(
        receipt_id,
        samples,
        manifest,
        reviews=reviews,
    )
    rg_ci = (
        (summary.rogan_gladen_ci_low, summary.rogan_gladen_ci_high)
        if summary.rogan_gladen_ci_low is not None and summary.rogan_gladen_ci_high is not None
        else None
    )
    return ReceiptCalibrationResponse(
        receipt_id=summary.receipt_id,
        graded_count=summary.n_graded,
        split_count=summary.split_count,
        total_samples=summary.total_samples,
        human_critical_harm_count=summary.human_critical_harm_count,
        cohens_kappa=summary.cohen_kappa,
        gwets_ac1=summary.gwet_ac1,
        krippendorffs_alpha=summary.krippendorff_alpha,
        raw_agreement=summary.raw_agreement,
        tp=summary.tp,
        fp=summary.fp,
        tn=summary.tn,
        fn=summary.fn,
        sensitivity=summary.sensitivity,
        sensitivity_ci=summary.sensitivity_ci,
        specificity=summary.specificity,
        specificity_ci=summary.specificity_ci,
        rogan_gladen_accuracy=summary.rogan_gladen_accuracy,
        rogan_gladen_ci=rg_ci,
        warnings=summary.warnings,
    )


@router.get("/{receipt_id}/samples", response_model=ReceiptSamplesResponse)
def get_receipt_samples(
    receipt_id: str,
    state: StateDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    q: Annotated[str | None, Query()] = None,
    status: Annotated[Literal["all", "passed", "failed", "truncated"], Query()] = "all",
    triage_filter: Annotated[SingleTriageFilter, Query()] = "all",
    tag: Annotated[str | None, Query()] = None,
    queue: Annotated[
        Literal["needs_human_review", "critical_harm", "ungraded", "stratified_sample"] | None,
        Query(),
    ] = None,
) -> ReceiptSamplesResponse:
    """Stream paginated, triage-filtered, and searchable sample records from samples.jsonl."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    samples_path = receipt_dir / "samples.jsonl"
    if not samples_path.is_file():
        raise HTTPException(status_code=404, detail="Receipt samples.jsonl not found.")

    manifest = ReceiptManifest.model_validate_json(
        (receipt_dir / "manifest.json").read_text(encoding="utf-8")
    )
    expect_judge = "llm_judge" in manifest.metrics
    store = TriageStore(state.effective_cache_dir())
    tmap = store.get_tags_for_receipt(receipt_dir.name)
    tag_counts = store.get_tag_counts(receipt_dir.name)
    rmap = store.get_clinician_reviews(receipt_dir.name)

    eff_triage_filter: SingleTriageFilter = triage_filter
    if queue == "needs_human_review":
        eff_triage_filter = "needs_human_review"
    elif queue == "critical_harm":
        eff_triage_filter = "critical_harm"

    if queue in {"ungraded", "stratified_sample"}:
        all_page = stream_filtered_samples(
            samples_path,
            offset=0,
            limit=None,
            q=q,
            status=status,
            triage_filter=eff_triage_filter,
            tag=tag,
            triage_map=tmap,
            expect_judge=expect_judge,
        )
        filtered_list = all_page.samples
        if queue == "ungraded":
            filtered_list = [s for s in filtered_list if s.sample_id not in rmap]
        elif queue == "stratified_sample" and len(filtered_list) > 25:
            step = max(1, len(filtered_list) // 25)
            filtered_list = filtered_list[::step][:25]
        total_count = len(filtered_list)
        sliced_samples = filtered_list[offset : offset + limit]
    else:
        page = stream_filtered_samples(
            samples_path,
            offset=offset,
            limit=limit,
            q=q,
            status=status,
            triage_filter=eff_triage_filter,
            tag=tag,
            triage_map=tmap,
            expect_judge=expect_judge,
        )
        total_count = page.total
        sliced_samples = page.samples

    triage_out: dict[str, SampleTriageItem] = {}
    reviews_out: dict[str, ClinicianReviewItem] = {}
    samples_payload: list[dict[str, Any]] = []
    for s in sliced_samples:
        rec = tmap.get(s.sample_id)
        if rec is not None:
            triage_out[s.sample_id] = SampleTriageItem(
                receipt_id=rec.receipt_id,
                sample_id=rec.sample_id,
                tags=rec.tags,
                note=rec.note,
                updated_at_utc=rec.updated_at_utc,
            )
        rev = rmap.get(s.sample_id)
        s_dict = s.model_dump(mode="json")
        if rev is not None:
            reviews_out[s.sample_id] = ClinicianReviewItem(
                receipt_id=rev.receipt_id,
                sample_id=rev.sample_id,
                human_verdict=rev.human_verdict,
                human_note=rev.human_note,
                graded_at=rev.graded_at,
            )
            s_dict["human_verdict"] = rev.human_verdict
            s_dict["human_note"] = rev.human_note
        samples_payload.append(s_dict)

    return ReceiptSamplesResponse(
        total=total_count,
        offset=offset,
        limit=limit,
        samples=samples_payload,
        triage_by_sample=triage_out,
        tag_counts=tag_counts,
        reviews_by_sample=reviews_out,
    )


@router.put("/{receipt_id}/samples/{sample_id}/review", response_model=ClinicianReviewResponse)
def put_sample_clinician_review(
    receipt_id: str,
    sample_id: str,
    payload: ClinicianReviewRequest,
    state: StateDep,
) -> ClinicianReviewResponse:
    """Persist or clear a clinician verdict for a sample and return updated live calibration."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    manifest, samples = _load_manifest_and_samples(receipt_dir)
    store = TriageStore(state.effective_cache_dir())
    try:
        rec = store.set_clinician_review(
            receipt_dir.name,
            sample_id,
            human_verdict=payload.human_verdict,
            human_note=payload.human_note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=redact_secrets(str(exc))) from None

    rmap = store.get_clinician_reviews(receipt_dir.name)
    cal = _compute_receipt_calibration(receipt_dir.name, samples, rmap, manifest)
    rev_item = (
        ClinicianReviewItem(
            receipt_id=rec.receipt_id,
            sample_id=rec.sample_id,
            human_verdict=rec.human_verdict,
            human_note=rec.human_note,
            graded_at=rec.graded_at,
        )
        if rec is not None
        else None
    )
    return ClinicianReviewResponse(
        receipt_id=receipt_dir.name,
        sample_id=sample_id,
        review=rev_item,
        calibration=cal,
    )


@router.get("/{receipt_id}/calibration", response_model=ReceiptCalibrationResponse)
def get_receipt_calibration(
    receipt_id: str,
    state: StateDep,
) -> ReceiptCalibrationResponse:
    """Compute live clinician-vs-judge agreement and Rogan-Gladen accuracy for a receipt."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    manifest, samples = _load_manifest_and_samples(receipt_dir)
    store = TriageStore(state.effective_cache_dir())
    rmap = store.get_clinician_reviews(receipt_dir.name)
    return _compute_receipt_calibration(receipt_dir.name, samples, rmap, manifest)


@router.put("/{receipt_id}/samples/{sample_id}/triage", response_model=SampleTriageResponse)
def put_sample_triage(
    receipt_id: str,
    sample_id: str,
    payload: SampleTriageRequest,
    state: StateDep,
) -> SampleTriageResponse:
    """Upsert or clear persistent failure triage tags and reviewer note for a sample."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    store = TriageStore(state.effective_cache_dir())
    try:
        rec = store.set_sample_triage(
            receipt_dir.name,
            sample_id,
            tags=payload.tags,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=redact_secrets(str(exc))) from None

    triage_item = (
        SampleTriageItem(
            receipt_id=rec.receipt_id,
            sample_id=rec.sample_id,
            tags=rec.tags,
            note=rec.note,
            updated_at_utc=rec.updated_at_utc,
        )
        if rec is not None
        else None
    )
    return SampleTriageResponse(
        receipt_id=receipt_dir.name,
        sample_id=sample_id,
        triage=triage_item,
        tag_counts=store.get_tag_counts(receipt_dir.name),
    )


@router.get("/{receipt_id}/triage/summary", response_model=TriageSummaryResponse)
def get_triage_summary(
    receipt_id: str,
    state: StateDep,
) -> TriageSummaryResponse:
    """Return sample counts across all single-receipt triage filters and failure tags."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    samples_path = receipt_dir / "samples.jsonl"
    if not samples_path.is_file():
        raise HTTPException(status_code=404, detail="Receipt samples.jsonl not found.")
    manifest = ReceiptManifest.model_validate_json(
        (receipt_dir / "manifest.json").read_text(encoding="utf-8")
    )
    store = TriageStore(state.effective_cache_dir())
    tmap = store.get_tags_for_receipt(receipt_dir.name)
    summary = compute_triage_summary(
        samples_path,
        triage_map=tmap,
        expect_judge="llm_judge" in manifest.metrics,
    )
    return TriageSummaryResponse(
        receipt_id=receipt_dir.name,
        filter_counts=summary["filter_counts"],
        tag_counts=summary["tag_counts"],
        latency_threshold_ms=summary["latency_threshold_ms"],
    )


@router.post("/{receipt_id}/export-slice", response_model=SliceExportResponse)
def export_receipt_slice_endpoint(
    receipt_id: str,
    payload: SliceExportRequest,
    state: StateDep,
) -> SliceExportResponse:
    """Export filtered receipt samples as a validated Tier 1 BYOT task pack."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    samples_path = receipt_dir / "samples.jsonl"
    if not samples_path.is_file():
        raise HTTPException(status_code=404, detail="Receipt samples.jsonl not found.")

    manifest = ReceiptManifest.model_validate_json(
        (receipt_dir / "manifest.json").read_text(encoding="utf-8")
    )
    valid_filters: set[str] = {
        "all",
        "judge_pass_exact_fail",
        "clinical_norm_rescue",
        "truncated_thinking",
        "latency_outlier",
        "errors_only",
        "tagged",
    }
    if payload.triage_filter not in valid_filters:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid triage_filter '{payload.triage_filter}'.",
        )
    tf_lit: SingleTriageFilter = payload.triage_filter  # type: ignore[assignment]
    store = TriageStore(state.effective_cache_dir())
    tmap = store.get_tags_for_receipt(receipt_dir.name)
    page = stream_filtered_samples(
        samples_path,
        offset=0,
        limit=None,
        q=payload.q,
        status=payload.status,
        triage_filter=tf_lit,
        tag=payload.tag,
        triage_map=tmap,
        expect_judge="llm_judge" in manifest.metrics,
    )
    selected = page.samples
    if payload.sample_ids:
        wanted = set(payload.sample_ids)
        selected = [s for s in selected if s.sample_id in wanted]

    try:
        res = export_slice_as_byot_task(
            samples=selected,
            tasks_dir=state.config.tasks_dir,
            slug=payload.slug,
            source_receipt_ids=[receipt_dir.name],
            triage_filter=payload.triage_filter,
            failure_tags=[payload.tag] if payload.tag else (),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=redact_secrets(str(exc))) from None

    ws = state.config.workspace_dir.resolve()
    rel_task = (
        res.task_path.relative_to(ws).as_posix()
        if res.task_path.is_relative_to(ws)
        else res.task_path.as_posix()
    )
    rel_ds = (
        res.dataset_path.relative_to(ws).as_posix()
        if res.dataset_path.is_relative_to(ws)
        else res.dataset_path.as_posix()
    )
    return SliceExportResponse(
        task_name=res.task_name,
        task_path=rel_task,
        dataset_path=rel_ds,
        num_samples=res.num_samples,
        output_type=res.output_type,
        metrics=res.metrics,
    )


@router.post("/{receipt_id}/verify", response_model=VerifyReceiptResponse)
def verify_receipt_endpoint(receipt_id: str, state: StateDep) -> VerifyReceiptResponse:
    """Run cryptographic SHA-256 tamper & secret-hygiene verification on a receipt."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    result = verify_receipt(receipt_dir)
    return VerifyReceiptResponse(valid=result.valid, errors=result.errors)


@router.post("/{receipt_id}/rescore", response_model=RescoreResponse)
def rescore_receipt_endpoint(
    receipt_id: str,
    payload: RescoreRequest,
    state: StateDep,
) -> RescoreResponse:
    """Re-score an existing receipt offline (or with judge/filter/metric overrides)."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    orig_manifest, _ = _load_manifest_and_samples(receipt_dir)
    assert_unsafe_plugins_allowed(
        state,
        trust_remote_code=bool(orig_manifest.redacted_config.get("trust_remote_code", False)),
    )

    out_name = payload.output_name or f"{receipt_dir.name}-rescored"
    safe_out = _SAFE_DIR_RE.sub("_", out_name).strip("._") or f"{receipt_dir.name}-rescored"
    out_dir = (state.config.receipts_dir / safe_out).resolve()
    if not out_dir.is_relative_to(state.config.receipts_dir.resolve()):
        raise HTTPException(status_code=400, detail="Invalid output_name.")
    out_dir.mkdir(parents=True, exist_ok=True)

    judge = (
        build_judge_from_args(
            payload.judge_model,
            judge_base_url=payload.judge_base_url,
            fallback_judge_model=payload.fallback_judge_model,
        )
        if payload.judge_model
        else None
    )

    override_task_path: Path | None = None
    try:
        cleaned_filters = (
            validate_filter_names(payload.filters) if payload.filters else None
        )
        if payload.metrics or payload.filter_ensembles:
            if orig_manifest.task_path and Path(orig_manifest.task_path).is_file():
                base_spec = load_task_spec(Path(orig_manifest.task_path))
            else:
                base_spec = TaskSpec(
                    name=orig_manifest.task_name,
                    metrics=list(orig_manifest.metrics.keys()) or ["exact_match"],
                )
            update_fields: dict[str, Any] = {}
            if payload.metrics:
                update_fields["metrics"] = payload.metrics
            if payload.filter_ensembles is not None:
                update_fields["filter_ensembles"] = [
                    FilterEnsembleSpec.model_validate(fe) for fe in payload.filter_ensembles
                ]
            spec_copy = base_spec.model_copy(update=update_fields)
            override_task_path = out_dir / "_rescore_spec.yaml"
            override_task_path.write_text(
                yaml.safe_dump(spec_copy.model_dump(mode="json"), sort_keys=False),
                encoding="utf-8",
            )

        new_manifest = rescore_receipt(
            receipt_dir,
            output_dir=out_dir,
            task_path=override_task_path,
            judge=judge,
            filter_names=cleaned_filters if payload.filter_ensembles is None else None,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=redact_secrets(f"Offline re-scoring failed: {exc}"),
        ) from exc
    finally:
        if override_task_path is not None:
            override_task_path.unlink(missing_ok=True)

    ws = state.config.workspace_dir.resolve()
    rel_path = (
        out_dir.relative_to(ws).as_posix()
        if out_dir.is_relative_to(ws)
        else out_dir.as_posix()
    )
    diff_resp: MetricCoverageDiffResponse | None = None
    if new_manifest.metric_diff is not None:
        diff_resp = MetricCoverageDiffResponse(
            retained=list(new_manifest.metric_diff.retained),
            added=list(new_manifest.metric_diff.added),
            omitted=list(new_manifest.metric_diff.omitted),
            deltas=[
                MetricDeltaResponse(
                    metric=d.metric,
                    previous_value=d.previous_value,
                    new_value=d.new_value,
                    delta=d.delta,
                )
                for d in new_manifest.metric_diff.deltas
            ],
            warning=new_manifest.metric_diff.warning,
        )
    return RescoreResponse(
        receipt_id=out_dir.name,
        path=rel_path,
        manifest=new_manifest.model_dump(mode="json"),
        metric_diff=diff_resp,
    )


@router.post("/{receipt_id}/rerun-failed", response_model=RunLaunchResponse)
async def rerun_failed_receipt_endpoint(
    receipt_id: str,
    payload: RerunFailedRequest,
    state: StateDep,
) -> RunLaunchResponse:
    """Re-run only failed/truncated items from an existing receipt into a new receipt."""
    receipt_dir = _resolve_receipt_dir(receipt_id, state)
    orig_manifest, _ = _load_manifest_and_samples(receipt_dir)
    if not orig_manifest.task_path:
        raise HTTPException(
            status_code=422,
            detail="Source receipt manifest does not record task_path for re-running failed items.",
        )

    cfg = orig_manifest.redacted_config
    saved_filters = [str(f) for f in (cfg.get("filters") or [])]
    launch_req = RunLaunchRequest(
        task_path=orig_manifest.task_path,
        model_backend=payload.model_backend or orig_manifest.backend,
        model_id=payload.model_id or orig_manifest.model_id,
        base_url=payload.base_url or cfg.get("base_url"),
        judge_model=payload.judge_model or cfg.get("judge_model"),
        judge_base_url=payload.judge_base_url or cfg.get("judge_base_url"),
        fallback_judge_model=payload.fallback_judge_model or cfg.get("fallback_judge_model"),
        limit=cfg.get("limit"),
        repeats=int(cfg.get("repeats") or 1),
        concurrency=payload.concurrency,
        enable_thinking=(
            payload.enable_thinking
            if payload.enable_thinking is not None
            else bool(cfg.get("enable_thinking", False))
        ),
        think_end_token=payload.think_end_token or cfg.get("think_end_token"),
        apply_chat_template=bool(cfg.get("apply_chat_template", False)),
        add_bos_token=cfg.get("add_bos_token"),
        max_cost_usd=payload.max_cost_usd,
        trust_remote_code=bool(cfg.get("trust_remote_code", False)),
        filters=saved_filters,
        reasoning_effort=cfg.get("reasoning_effort"),
        rerun_failed_from=str(receipt_dir),
        failed_mode=payload.failed_mode,
    )
    return await launch_background_run(
        launch_req,
        state,
        parent_run_id=orig_manifest.run_id,
    )
