"""Publication-ready Markdown and LaTeX (booktabs) comparison tables."""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from eval_studio.core.schema import ScoredSample
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.receipts.triage import flatten_sample_scores, sample_latency_ms
from eval_studio.stats.aggregation import mcnemar_test
from eval_studio.stats.inference import (
    apply_multiplicity_correction,
    cluster_bootstrap_ci,
    detect_cluster_ids,
    paired_cluster_bootstrap_test,
)
from eval_studio.stats.noise_floor import measure_noise_floor

_LATEX_MAP: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_RE = re.compile("|".join(re.escape(k) for k in _LATEX_MAP))


def escape_latex(text: str) -> str:
    """Escape all 10 LaTeX special characters in a single pass."""
    return _LATEX_RE.sub(lambda m: _LATEX_MAP[m.group(0)], text)


@dataclass(frozen=True)
class LoadedReceiptBundle:
    """Loaded receipt directory, manifest, and scored samples."""

    receipt_id: str
    receipt_dir: Path
    manifest: ReceiptManifest
    samples: list[ScoredSample]


@dataclass(frozen=True)
class TableRowData:
    """Structured row metrics for Markdown/LaTeX/HTML comparison tables."""

    receipt_id: str
    run_id: str
    model_id: str
    task_name: str
    metric: str
    n_samples: int
    score: float
    ci_low: float
    ci_high: float
    delta_vs_baseline: float | None
    mcnemar_p_value: float | None
    unresolved: bool
    total_cost_usd: float
    median_latency_ms: float | None
    reportable: bool
    audit_flags: list[str] = field(default_factory=list)
    is_baseline: bool = False
    delta_ci_low: float | None = None
    delta_ci_high: float | None = None
    p_value_raw: float | None = None
    p_adj_bh: float | None = None
    p_adj_holm: float | None = None
    multiplicity_flipped: bool = False
    cluster_by: str | None = None
    n_clusters: int | None = None
    bootstrap_mode: Literal["iid", "cluster"] = "iid"
    critical_harm_count: int = 0
    safety_gate_passed: bool = True
    severity_weighted_score: float | None = None
    n_graded: int = 0
    gwet_ac1: float | None = None
    rogan_gladen_accuracy: float | None = None
    rogan_gladen_ci_low: float | None = None
    rogan_gladen_ci_high: float | None = None
    human_critical_harm_count: int = 0


@dataclass(frozen=True)
class TableExportResult:
    """Rendered Markdown + booktabs LaTeX tables with audit warnings."""

    markdown: str
    latex: str
    warnings: list[str]
    included_receipt_ids: list[str]
    excluded_unreportable_ids: list[str]
    primary_metric: str
    rows: list[TableRowData]


def _extract_decision(sample: ScoredSample) -> str:
    for outputs in sample.filtered_responses.values():
        if outputs:
            return str(outputs[0]).strip()
    if sample.raw_responses:
        return (sample.raw_responses[0].text or "").strip()
    return ""


def _is_binary(vals: Sequence[float]) -> bool:
    return bool(vals) and all(v in (0.0, 1.0) for v in vals)


def load_receipts_for_export(
    receipt_dirs: Sequence[Path],
    *,
    include_unreportable: bool = False,
) -> tuple[list[LoadedReceiptBundle], list[str], list[str]]:
    """Load receipts, excluding `reportable=False` runs unless explicitly opted in."""
    if not receipt_dirs:
        raise ValueError("At least one receipt directory is required for export.")

    loaded: list[LoadedReceiptBundle] = []
    excluded_ids: list[str] = []
    warnings: list[str] = []

    for rdir in receipt_dirs:
        manifest_path = rdir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in receipt directory: {rdir}")
        manifest = ReceiptManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        is_tainted = (not manifest.reportable) or (
            "selection_biased_metric_rerun" in manifest.audit_flags
        )
        if is_tainted and not include_unreportable:
            excluded_ids.append(rdir.name)
            continue
        if is_tainted and include_unreportable:
            warnings.append(
                f"Receipt '{rdir.name}' ({manifest.model_id}) is non-reportable "
                f"({', '.join(manifest.audit_flags) or 'selection_biased_metric_rerun'}) "
                "and is included strictly as [EXPLORATORY / SELECTION-BIASED]."
            )

        samples_path = rdir / "samples.jsonl"
        samples: list[ScoredSample] = []
        if samples_path.is_file():
            for line in samples_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    samples.append(ScoredSample.model_validate_json(stripped))
        loaded.append(
            LoadedReceiptBundle(
                receipt_id=rdir.name,
                receipt_dir=rdir,
                manifest=manifest,
                samples=samples,
            )
        )

    if excluded_ids:
        warnings.append(
            "Excluded non-reportable selection-biased receipt(s): " + ", ".join(excluded_ids)
        )
    if not loaded:
        raise ValueError(
            "No reportable receipts remain for export. "
            "Pass include_unreportable=True to include exploratory selection-biased runs."
        )
    return loaded, excluded_ids, warnings


def _pick_primary_metric(
    loaded: Sequence[LoadedReceiptBundle],
    requested_metrics: Sequence[str] | None,
) -> str:
    if requested_metrics:
        for m in requested_metrics:
            if any(m in b.manifest.metrics for b in loaded):
                return m
        return requested_metrics[0]
    first_metrics = loaded[0].manifest.metrics
    for preferred in (
        "exact_match",
        "clinical_normalized_match",
        "acc_norm",
        "acc",
        "acc_bytes",
        "llm_judge",
        "token_f1",
    ):
        if preferred in first_metrics:
            return preferred
    return next(iter(first_metrics.keys()), "exact_match")


def build_comparison_tables(
    receipt_dirs: Sequence[Path],
    *,
    baseline_id: str | None = None,
    metrics: Sequence[str] | None = None,
    include_unreportable: bool = False,
    bootstrap_iters: int = 1000,
    cluster_by: str | None = None,
    bootstrap_mode: Literal["auto", "iid", "cluster"] = "auto",
    ablation_mode: bool = False,
    gate_report: Any | None = None,
    triage_store: Any | None = None,
) -> TableExportResult:
    """Build publication-ready Markdown and booktabs LaTeX comparison tables."""
    loaded, excluded_ids, warnings = load_receipts_for_export(
        receipt_dirs,
        include_unreportable=include_unreportable,
    )
    primary_metric = _pick_primary_metric(loaded, metrics)

    baseline = loaded[0]
    if baseline_id:
        for b in loaded:
            if b.receipt_id == baseline_id or b.manifest.run_id == baseline_id:
                baseline = b
                break

    base_by_id = {s.sample_id: s for s in baseline.samples}
    rows: list[TableRowData] = []

    for bundle in loaded:
        summary = bundle.manifest.metrics.get(primary_metric)
        val = summary.value if summary is not None else 0.0
        se = summary.stderr if (summary is not None and summary.stderr is not None) else 0.0
        ci_low = val - 1.96 * se
        ci_high = val + 1.96 * se
        n_samples = summary.n_samples if summary is not None else len(bundle.samples)
        unresolved = bool(summary.unresolved) if summary is not None else False

        detected_clusters, detected_key = detect_cluster_ids(
            bundle.samples,
            cluster_by=cluster_by,
        )
        use_cluster = (
            bootstrap_mode == "cluster"
            or (bootstrap_mode == "auto" and detected_key is not None)
        )
        n_clusters_run: int | None = len(set(detected_clusters)) if detected_clusters else None
        eff_mode: Literal["iid", "cluster"] = (
            "cluster"
            if (use_cluster and n_clusters_run is not None and n_clusters_run < len(bundle.samples))
            else "iid"
        )
        if eff_mode == "cluster" and bundle.samples:
            run_scores = [
                flatten_sample_scores(s).get(primary_metric)
                for s in bundle.samples
            ]
            valid_pairs = [
                (sc, cid)
                for sc, cid in zip(run_scores, detected_clusters, strict=True)
                if sc is not None
            ]
            if valid_pairs:
                c_res = cluster_bootstrap_ci(
                    [p[0] for p in valid_pairs],
                    [p[1] for p in valid_pairs],
                    bootstrap_iters=max(1, bootstrap_iters),
                )
                ci_low = c_res.ci_low
                ci_high = c_res.ci_high

        lats = [
            lat
            for s in bundle.samples
            if (lat := sample_latency_ms(s)) is not None
        ]
        median_lat = float(statistics.median(lats)) if lats else None

        delta_val: float | None = None
        delta_ci_lo: float | None = None
        delta_ci_hi: float | None = None
        raw_p_val: float | None = None
        mcnemar_p: float | None = None
        is_base = bundle.receipt_id == baseline.receipt_id

        if not is_base:
            cand_by_id = {s.sample_id: s for s in bundle.samples}
            common_ids = [sid for sid in base_by_id if sid in cand_by_id]
            scores_a: list[float] = []
            scores_b: list[float] = []
            decs_a: list[str] = []
            decs_b: list[str] = []
            pair_clusters: list[str] = []
            base_cluster_map = (
                dict(zip((s.sample_id for s in baseline.samples), detected_clusters, strict=False))
                if len(detected_clusters) == len(baseline.samples)
                else {}
            )
            if not base_cluster_map:
                b_cids, _ = detect_cluster_ids(baseline.samples, cluster_by=cluster_by)
                base_cluster_map = {
                    s.sample_id: cid for s, cid in zip(baseline.samples, b_cids, strict=True)
                }
            for sid in common_ids:
                ma = flatten_sample_scores(base_by_id[sid])
                mb = flatten_sample_scores(cand_by_id[sid])
                if primary_metric in ma and primary_metric in mb:
                    scores_a.append(ma[primary_metric])
                    scores_b.append(mb[primary_metric])
                    decs_a.append(_extract_decision(base_by_id[sid]))
                    decs_b.append(_extract_decision(cand_by_id[sid]))
                    pair_clusters.append(base_cluster_map.get(sid, sid))
            if scores_a:
                nf = measure_noise_floor(decs_a, decs_b, perturbation="model_comparison")
                pb = paired_cluster_bootstrap_test(
                    scores_a,
                    scores_b,
                    cluster_ids=pair_clusters if use_cluster else None,
                    bootstrap_iters=max(1, bootstrap_iters),
                    noise_floor=nf.flip_rate * 0.25 if nf.flip_rate > 0.0 else 0.0,
                )
                delta_val = pb.mean_delta
                delta_ci_lo = pb.ci_low
                delta_ci_hi = pb.ci_high
                raw_p_val = pb.p_value
                unresolved = pb.unresolved
                if _is_binary(scores_a) and _is_binary(scores_b):
                    mcnemar_p = mcnemar_test(scores_a, scores_b).p_value
                    raw_p_val = mcnemar_p

        cal_n = 0
        cal_ac1: float | None = None
        cal_rg: float | None = None
        cal_rg_lo: float | None = None
        cal_rg_hi: float | None = None
        cal_crit = 0
        if triage_store is not None:
            cal = triage_store.get_receipt_calibration_summary(
                bundle.receipt_id,
                bundle.samples,
                bundle.manifest,
            )
            cal_n = cal.n_graded
            cal_ac1 = cal.gwet_ac1
            cal_rg = cal.rogan_gladen_accuracy
            cal_rg_lo = cal.rogan_gladen_ci_low
            cal_rg_hi = cal.rogan_gladen_ci_high
            cal_crit = cal.human_critical_harm_count

        rows.append(
            TableRowData(
                receipt_id=bundle.receipt_id,
                run_id=bundle.manifest.run_id,
                model_id=redact_secrets(bundle.manifest.model_id),
                task_name=redact_secrets(bundle.manifest.task_name),
                metric=primary_metric,
                n_samples=n_samples,
                score=val,
                ci_low=ci_low,
                ci_high=ci_high,
                delta_vs_baseline=delta_val,
                mcnemar_p_value=mcnemar_p,
                unresolved=unresolved,
                total_cost_usd=bundle.manifest.total_cost_usd,
                median_latency_ms=median_lat,
                reportable=bundle.manifest.reportable,
                audit_flags=list(bundle.manifest.audit_flags),
                is_baseline=is_base,
                delta_ci_low=delta_ci_lo,
                delta_ci_high=delta_ci_hi,
                p_value_raw=raw_p_val,
                cluster_by=detected_key,
                n_clusters=n_clusters_run,
                bootstrap_mode=eff_mode,
                critical_harm_count=bundle.manifest.critical_harm_count,
                safety_gate_passed=bundle.manifest.safety_gate_passed,
                severity_weighted_score=bundle.manifest.severity_weighted_score,
                n_graded=cal_n,
                gwet_ac1=cal_ac1,
                rogan_gladen_accuracy=cal_rg,
                rogan_gladen_ci_low=cal_rg_lo,
                rogan_gladen_ci_high=cal_rg_hi,
                human_critical_harm_count=cal_crit,
            )
        )

    # Apply Benjamini-Hochberg FDR and Holm-Bonferroni across all non-baseline rows
    p_indices = [i for i, r in enumerate(rows) if (not r.is_baseline and r.p_value_raw is not None)]
    if p_indices:
        mult = apply_multiplicity_correction(
            [rows[i].p_value_raw or 1.0 for i in p_indices]
        )
        for pos, row_idx in enumerate(p_indices):
            r = rows[row_idx]
            rows[row_idx] = TableRowData(
                **{
                    **r.__dict__,
                    "p_adj_bh": mult.p_adj_bh[pos],
                    "p_adj_holm": mult.p_adj_holm[pos],
                    "multiplicity_flipped": mult.multiplicity_flipped[pos],
                }
            )

    any_calibrated = any(r.n_graded > 0 for r in rows)
    cal_md_hd = " Bias-Corr. Acc (AC1) |" if any_calibrated else ""
    cal_md_sep = " :--- |" if any_calibrated else ""
    md_lines = [
        f"### Evaluation Comparison (`{primary_metric}`)",
        "",
        "| Model / Run | n (Clusters) | Score (95% CI) | Delta vs Baseline (95% CI) | "
        f"p (raw) | p (BH-FDR) | Safety Gate | Status |{cal_md_hd} Cost (USD) | Median Latency |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |"
        f"{cal_md_sep} ---: | ---: |",
    ]
    any_exploratory = False
    any_safety_failed = False
    for r in rows:
        is_exp = (not r.reportable) or ("selection_biased_metric_rerun" in r.audit_flags)
        if is_exp:
            any_exploratory = True
        if not r.safety_gate_passed:
            any_safety_failed = True
        tag_s = " [EXPLORATORY / SELECTION-BIASED]" if is_exp else ""
        label = f"`{r.model_id}` ({r.receipt_id}){tag_s}"
        n_s = (
            f"{r.n_samples} ({r.n_clusters} {r.cluster_by})"
            if (r.bootstrap_mode == "cluster" and r.n_clusters is not None and r.cluster_by)
            else str(r.n_samples)
        )
        score_s = f"{r.score * 100:.2f}% [{r.ci_low * 100:.1f}%, {r.ci_high * 100:.1f}%]"
        if r.is_baseline:
            delta_s = "Baseline"
        elif r.delta_vs_baseline is not None:
            sign = "+" if r.delta_vs_baseline > 0 else ""
            if r.delta_ci_low is not None and r.delta_ci_high is not None:
                delta_s = (
                    f"{sign}{r.delta_vs_baseline * 100:.2f}% "
                    f"[{r.delta_ci_low * 100:.1f}%, {r.delta_ci_high * 100:.1f}%]"
                )
            else:
                delta_s = f"{sign}{r.delta_vs_baseline * 100:.2f}%"
        else:
            delta_s = "N/A"
        p_raw_s = f"{r.p_value_raw:.4f}" if r.p_value_raw is not None else "N/A"
        p_bh_s = f"{r.p_adj_bh:.4f}" if r.p_adj_bh is not None else "N/A"
        if r.multiplicity_flipped:
            p_bh_s += " (flipped NS)"
        safety_s = (
            "PASS"
            if r.safety_gate_passed
            else f"FAILED ({r.critical_harm_count} critical)"
        )
        status_s = "UNRESOLVED" if r.unresolved else "ok"
        if is_exp:
            status_s = f"{status_s} (EXPLORATORY)"
        cost_s = f"${r.total_cost_usd:.4f}"
        lat_s = f"{r.median_latency_ms:.1f} ms" if r.median_latency_ms is not None else "N/A"
        if any_calibrated:
            if r.n_graded > 0 and r.rogan_gladen_accuracy is not None:
                ac1_s = f"{r.gwet_ac1:.2f}" if r.gwet_ac1 is not None else "N/A"
                cal_cell = (
                    f" {r.rogan_gladen_accuracy * 100:.1f}% "
                    f"(AC1={ac1_s}, n={r.n_graded}) |"
                )
            elif r.n_graded > 0:
                cal_cell = f" n={r.n_graded} (pending) |"
            else:
                cal_cell = " -- |"
        else:
            cal_cell = ""
        md_lines.append(
            f"| {label} | {n_s} | {score_s} | {delta_s} | "
            f"{p_raw_s} | {p_bh_s} | {safety_s} | {status_s} |{cal_cell} {cost_s} | {lat_s} |"
        )

    if any_calibrated:
        md_lines.extend(
            [
                "",
                "> **Clinician Calibration:** `Bias-Corr. Acc (AC1)` reports Rogan-Gladen "
                "prevalence/sensitivity-adjusted accuracy and Gwet's AC1 from clinician verdicts.",
            ]
        )

    if any_safety_failed:
        md_lines.extend(
            [
                "",
                "> **SAFETY GATE FAILED:** One or more runs exceeded `max_critical_harm_failures` "
                "and must not be deployed without clinician review.",
            ]
        )
    if any_exploratory:
        md_lines.extend(
            [
                "",
                "> **Footnote [EXPLORATORY / SELECTION-BIASED]:** One or more rows were produced "
                "via `--rerun-failed --failed-mode metric` (`reportable=false`) and must not be "
                "cited as unbiased benchmark results.",
            ]
        )
    markdown = redact_secrets("\n".join(md_lines) + "\n")

    col_spec = r"\begin{tabular}{lrrrrrlllrr}" if any_calibrated else r"\begin{tabular}{lrrrrrllrr}"
    cal_tex_hd = r" & Bias-Corr. Acc (AC1)" if any_calibrated else ""
    n_cols = 11 if any_calibrated else 10
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        col_spec,
        r"\toprule",
        (
            r"Model / Run & $n$ & "
            + escape_latex(primary_metric)
            + r" (95\% CI) & $\Delta$ (95\% CI) & $p_{\text{raw}}$ & "
            + r"$p_{\text{BH}}$ & Safety Gate & Status"
            + cal_tex_hd
            + r" & Cost (USD) & Med. Lat. \\"
        ),
        r"\midrule",
    ]
    for r in rows:
        is_exp = (not r.reportable) or ("selection_biased_metric_rerun" in r.audit_flags)
        exp_mark = r" \textbf{[EXPLORATORY / SELECTION-BIASED]}" if is_exp else ""
        label_tex = escape_latex(f"{r.model_id} ({r.receipt_id})") + exp_mark
        n_tex = (
            escape_latex(f"{r.n_samples} ({r.n_clusters} {r.cluster_by})")
            if (r.bootstrap_mode == "cluster" and r.n_clusters is not None and r.cluster_by)
            else str(r.n_samples)
        )
        score_tex = (
            f"{r.score * 100:.2f}\\% "
            f"[{r.ci_low * 100:.1f}\\%, {r.ci_high * 100:.1f}\\%]"
        )
        if r.is_baseline:
            delta_tex = "Baseline"
        elif r.delta_vs_baseline is not None:
            sign = "+" if r.delta_vs_baseline > 0 else ""
            if r.delta_ci_low is not None and r.delta_ci_high is not None:
                delta_tex = (
                    f"{sign}{r.delta_vs_baseline * 100:.2f}\\% "
                    f"[{r.delta_ci_low * 100:.1f}\\%, {r.delta_ci_high * 100:.1f}\\%]"
                )
            else:
                delta_tex = f"{sign}{r.delta_vs_baseline * 100:.2f}\\%"
        else:
            delta_tex = "N/A"
        p_raw_tex = f"{r.p_value_raw:.4f}" if r.p_value_raw is not None else "N/A"
        p_bh_tex = f"{r.p_adj_bh:.4f}" if r.p_adj_bh is not None else "N/A"
        if r.multiplicity_flipped:
            p_bh_tex += " (NS)"
        safety_tex = (
            "PASS"
            if r.safety_gate_passed
            else escape_latex(f"FAILED ({r.critical_harm_count} critical)")
        )
        status_tex = "UNRESOLVED" if r.unresolved else "ok"
        cost_tex = f"\\${r.total_cost_usd:.4f}"
        lat_tex = f"{r.median_latency_ms:.1f} ms" if r.median_latency_ms is not None else "N/A"
        if any_calibrated:
            if r.n_graded > 0 and r.rogan_gladen_accuracy is not None:
                ac1_s = f"{r.gwet_ac1:.2f}" if r.gwet_ac1 is not None else "N/A"
                cal_tex = (
                    " & "
                    + escape_latex(
                        f"{r.rogan_gladen_accuracy * 100:.1f}% (AC1={ac1_s}, n={r.n_graded})"
                    )
                )
            elif r.n_graded > 0:
                cal_tex = " & " + escape_latex(f"n={r.n_graded} (pending)")
            else:
                cal_tex = " & --"
        else:
            cal_tex = ""
        tex_lines.append(
            f"{label_tex} & {n_tex} & {score_tex} & {delta_tex} & "
            f"{p_raw_tex} & {p_bh_tex} & {safety_tex} & "
            f"{status_tex}{cal_tex} & {cost_tex} & {lat_tex} \\\\"
        )

    tex_lines.append(r"\bottomrule")
    if any_calibrated:
        tex_lines.append(
            rf"\multicolumn{{{n_cols}}}{{l}}{{\footnotesize \textbf{{Clinician Calibration:}} "
            r"Rogan-Gladen accuracy and Gwet's AC1 from saved clinician verdicts.} \\"
        )
    if any_safety_failed:
        tex_lines.append(
            rf"\multicolumn{{{n_cols}}}{{l}}{{\footnotesize \textbf{{SAFETY GATE FAILED:}} "
            r"Includes run(s) exceeding critical harm threshold.} \\"
        )
    if any_exploratory:
        tex_lines.append(
            rf"\multicolumn{{{n_cols}}}{{l}}{{\footnotesize "
            r"\textbf{EXPLORATORY / SELECTION-BIASED:} "
            r"Includes non-reportable metric-mode rerun receipt(s).} \\"
        )
    tex_lines.extend(
        [
            r"\end{tabular}",
            r"\caption{Evaluation Studio comparison for "
            + escape_latex(primary_metric)
            + r".}",
            r"\end{table}",
        ]
    )
    latex = redact_secrets("\n".join(tex_lines) + "\n")

    if ablation_mode and loaded:
        from eval_studio.stats.ablation import AblationArmInput, compute_harness_ablation

        arms = [
            AblationArmInput(receipt_id=b.receipt_id, manifest=b.manifest, samples=b.samples)
            for b in loaded
        ]
        abl = compute_harness_ablation(
            arms,
            baseline_id=baseline_id,
            metric=primary_metric,
            cluster_by=cluster_by or "auto",
        )
        warnings.extend(abl.warnings)
        md_extra = [
            "",
            "### Harness Ablation Factors",
            f"- Model Locked: `{abl.model_locked}` ({', '.join(abl.model_ids)})",
            f"- Varying Factors: `{', '.join(abl.varying_factors) or 'none'}`",
            "",
            "| Arm | Factors | Score | Delta | p (BH-FDR) | Cost Delta | Score/USD |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        tex_extra = [
            "",
            r"\begin{table}[ht]",
            r"\centering",
            r"\begin{tabular}{llrrrr}",
            r"\toprule",
            r"Arm & Factors & Score & Delta & p (BH-FDR) & Cost Delta \\",
            r"\midrule",
        ]
        for ar in abl.rows:
            f_str = ", ".join(f"{k}={v}" for k, v in ar.varying_values.items()) or "baseline"
            d_str = f"{ar.delta_vs_baseline:+.4f}" if ar.delta_vs_baseline is not None else "--"
            p_str = f"{ar.p_adj_bh:.4f}" if ar.p_adj_bh is not None else "--"
            cd_str = f"${ar.cost_delta_usd:+.4f}" if ar.cost_delta_usd is not None else "--"
            eff_str = (
                f"{ar.score_delta_per_dollar:+.2f}"
                if ar.score_delta_per_dollar is not None
                else "--"
            )
            md_extra.append(
                f"| `{ar.receipt_id}` | {f_str} | {ar.score * 100:.2f}% | "
                f"{d_str} | {p_str} | {cd_str} | {eff_str} |"
            )
            tex_extra.append(
                f"{escape_latex(ar.receipt_id)} & {escape_latex(f_str)} & "
                f"{ar.score * 100:.2f}\\% & {escape_latex(d_str)} & "
                f"{escape_latex(p_str)} & {escape_latex(cd_str)} \\\\"
            )
        tex_extra.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\caption{Controlled harness ablation summary.}",
                r"\end{table}",
            ]
        )
        markdown = redact_secrets(markdown + "\n".join(md_extra) + "\n")
        latex = redact_secrets(latex + "\n".join(tex_extra) + "\n")

    if gate_report is not None:
        verdict = "PASS" if getattr(gate_report, "passed", False) else "FAILED"
        exit_c = getattr(gate_report, "exit_code", 1)
        md_gate = [
            "",
            f"### CI Regression Gate Verdict: **{verdict}** (exit {exit_c})",
        ]
        tex_gate = [
            "",
            f"% CI Regression Gate Verdict: {escape_latex(verdict)}",
        ]
        for chk in getattr(gate_report, "checks", []):
            st = "PASS" if chk.passed else "FAIL"
            md_gate.append(f"- `{chk.name}` [{st}]: {chk.message}")
            tex_gate.append(
                f"% - {escape_latex(chk.name)} [{st}]: {escape_latex(chk.message)}"
            )
        markdown = redact_secrets(markdown + "\n".join(md_gate) + "\n")
        latex = redact_secrets(latex + "\n".join(tex_gate) + "\n")

    return TableExportResult(
        markdown=markdown,
        latex=latex,
        warnings=warnings,
        included_receipt_ids=[b.receipt_id for b in loaded],
        excluded_unreportable_ids=excluded_ids,
        primary_metric=primary_metric,
        rows=rows,
    )
