"""Harness factor provenance extraction and controlled ablation analysis."""

from __future__ import annotations

import difflib
import hashlib
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Literal

from eval_studio.core.schema import ScoredSample
from eval_studio.gateway.secrets import redact_object, redact_secrets
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.receipts.triage import flatten_sample_scores, sample_latency_ms
from eval_studio.stats.aggregation import mcnemar_test
from eval_studio.stats.inference import (
    apply_multiplicity_correction,
    detect_cluster_ids,
    paired_cluster_bootstrap_test,
)
from eval_studio.stats.noise_floor import measure_noise_floor

_ABLATABLE_FACTORS: tuple[str, ...] = (
    "enable_thinking",
    "reasoning_effort",
    "few_shot_k",
    "prompt_template_hash",
    "filter_preset",
    "temperature",
    "max_tokens",
    "system_prompt_hash",
)


def _sha256_str(value: str | None) -> str | None:
    if not value:
        return None
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _snapshot_text(value: str | None, *, max_chars: int = 4000) -> str | None:
    if not value:
        return None
    cleaned = redact_secrets(value)
    if len(cleaned) > max_chars:
        return cleaned[:max_chars] + "\n...[truncated]"
    return cleaned


def build_harness_config(
    *,
    model_id: str,
    base_url: str | None = None,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    few_shot_k: int = 0,
    prompt_template: str | None = None,
    filter_preset: str | Sequence[str] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    system_prompt: str | None = None,
    judge_rubric: str | None = None,
) -> dict[str, Any]:
    """Build a normalized, secret-redacted harness configuration dictionary."""
    if isinstance(filter_preset, str):
        norm_filter = filter_preset or "none"
    elif filter_preset:
        norm_filter = ",".join(str(f) for f in filter_preset if f) or "none"
    else:
        norm_filter = "none"

    raw_cfg: dict[str, Any] = {
        "model_id": model_id,
        "base_url": redact_secrets(base_url) if base_url else None,
        "enable_thinking": bool(enable_thinking),
        "reasoning_effort": reasoning_effort,
        "few_shot_k": int(few_shot_k),
        "prompt_template_hash": _sha256_str(prompt_template),
        "prompt_template": _snapshot_text(prompt_template),
        "filter_preset": norm_filter,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "system_prompt_hash": _sha256_str(system_prompt),
        "system_prompt": _snapshot_text(system_prompt),
        "judge_rubric_hash": _sha256_str(judge_rubric),
        "judge_rubric": _snapshot_text(judge_rubric),
    }
    redacted = redact_object(raw_cfg)
    return dict(redacted) if isinstance(redacted, dict) else raw_cfg


def extract_harness_config(manifest: ReceiptManifest) -> dict[str, Any]:
    """Extract normalized harness_config from a manifest with legacy fallback."""
    if manifest.harness_config is not None:
        return dict(manifest.harness_config)

    rc = manifest.redacted_config or {}
    gen_kwargs = rc.get("generation_kwargs")
    if not isinstance(gen_kwargs, dict):
        gen_kwargs = {}
    task_limits = rc.get("task_limits")
    if not isinstance(task_limits, dict):
        task_limits = {}
    filters_raw = rc.get("filters") or rc.get("filter_preset")
    if isinstance(filters_raw, list):
        filter_str = ",".join(str(x) for x in filters_raw if x) or "none"
    elif isinstance(filters_raw, str) and filters_raw:
        filter_str = filters_raw
    else:
        filter_str = "none"

    return {
        "model_id": manifest.model_id,
        "base_url": redact_secrets(str(rc.get("base_url"))) if rc.get("base_url") else None,
        "enable_thinking": bool(rc.get("enable_thinking", False)),
        "reasoning_effort": rc.get("reasoning_effort") or gen_kwargs.get("reasoning_effort"),
        "few_shot_k": int(rc.get("few_shot_k", rc.get("num_fewshot", 0)) or 0),
        "prompt_template_hash": rc.get("prompt_template_hash"),
        "filter_preset": filter_str,
        "temperature": gen_kwargs.get("temperature", rc.get("temperature")),
        "max_tokens": (
            gen_kwargs.get("max_tokens")
            or gen_kwargs.get("max_gen_toks")
            or task_limits.get("max_tokens")
        ),
        "system_prompt_hash": rc.get("system_prompt_hash"),
    }


@dataclass(frozen=True)
class AblationArmInput:
    """Single receipt arm supplied to harness ablation analysis."""

    receipt_id: str
    manifest: ReceiptManifest
    samples: list[ScoredSample]


@dataclass(frozen=True)
class AblationRow:
    """Computed paired delta and efficiency lift for a single ablation arm."""

    receipt_id: str
    run_id: str
    model_id: str
    is_baseline: bool
    harness_config: dict[str, Any]
    varying_values: dict[str, Any]
    n_samples: int
    score: float
    delta_vs_baseline: float | None
    delta_ci_low: float | None
    delta_ci_high: float | None
    p_value_raw: float | None
    p_adj_bh: float | None
    unresolved: bool
    total_cost_usd: float
    cost_delta_usd: float | None
    median_latency_ms: float | None
    latency_delta_ms: float | None
    total_tokens: int
    tokens_delta: int | None
    score_delta_per_dollar: float | None
    score_delta_per_1k_tokens: float | None
    safety_gate_passed: bool
    critical_harm_count: int
    reportable: bool


@dataclass(frozen=True)
class AblationResult:
    """Full harness ablation comparison across two or more receipts."""

    metric: str
    baseline_id: str
    model_locked: bool
    model_ids: list[str]
    varying_factors: list[str]
    cluster_by: str | None
    n_clusters: int | None
    bootstrap_mode: Literal["iid", "cluster"]
    warnings: list[str] = dataclass_field(default_factory=list)
    rows: list[AblationRow] = dataclass_field(default_factory=list)


def _mean_metric(samples: Sequence[ScoredSample], metric: str) -> float:
    vals = [
        float(flatten_sample_scores(s)[metric])
        for s in samples
        if metric in flatten_sample_scores(s)
    ]
    return sum(vals) / len(vals) if vals else 0.0


def _median_latency(samples: Sequence[ScoredSample]) -> float | None:
    lats = [lat for s in samples if (lat := sample_latency_ms(s)) is not None]
    return float(statistics.median(lats)) if lats else None


def compute_harness_ablation(
    arms: Sequence[AblationArmInput],
    *,
    baseline_id: str | None = None,
    metric: str | None = None,
    cluster_by: str | None = "auto",
    seed: int = 42,
) -> AblationResult:
    """Compute controlled harness ablation deltas, BH-FDR p-values, and efficiency lift."""
    if not arms:
        raise ValueError("At least one receipt arm is required for ablation analysis.")

    # Determine primary metric
    resolved_metric = metric
    if not resolved_metric:
        for arm in arms:
            if arm.manifest.metrics:
                resolved_metric = next(iter(arm.manifest.metrics.keys()))
                break
        if not resolved_metric and arms[0].samples:
            scores0 = flatten_sample_scores(arms[0].samples[0])
            if scores0:
                resolved_metric = next(iter(scores0.keys()))
    if not resolved_metric:
        resolved_metric = "exact_match"

    # Baseline selection
    eff_baseline_id = baseline_id or arms[0].receipt_id
    baseline_arm = next((a for a in arms if a.receipt_id == eff_baseline_id), arms[0])
    eff_baseline_id = baseline_arm.receipt_id

    configs = {a.receipt_id: extract_harness_config(a.manifest) for a in arms}
    model_ids = sorted(
        {
            str(configs[a.receipt_id].get("model_id") or a.manifest.model_id)
            for a in arms
        }
    )
    model_locked = len(model_ids) == 1

    warnings: list[str] = []
    if not model_locked:
        warnings.append(
            "mixed_model_confounder: selected receipts span multiple models "
            f"({', '.join(model_ids)}); harness factor attribution is confounded."
        )

    # Detect varying harness factors
    varying_factors: list[str] = []
    for factor in _ABLATABLE_FACTORS:
        distinct = {repr(configs[a.receipt_id].get(factor)) for a in arms}
        if len(distinct) > 1:
            varying_factors.append(factor)

    # Cluster detection on baseline
    eff_cluster_by: str | None = None
    eff_n_clusters: int | None = None
    bootstrap_mode: Literal["iid", "cluster"] = "iid"
    if cluster_by and cluster_by != "none":
        explicit_field = None if cluster_by == "auto" else cluster_by
        cids, detected_key = detect_cluster_ids(baseline_arm.samples, cluster_by=explicit_field)
        if detected_key is not None and len(set(cids)) < len(baseline_arm.samples):
            eff_cluster_by = detected_key
            eff_n_clusters = len(set(cids))
            bootstrap_mode = "cluster"

    base_score_map = {
        s.sample_id: float(flatten_sample_scores(s)[resolved_metric])
        for s in baseline_arm.samples
        if resolved_metric in flatten_sample_scores(s)
    }
    base_summary = baseline_arm.manifest.metrics.get(resolved_metric)
    base_score = (
        base_summary.value
        if base_summary is not None
        else _mean_metric(baseline_arm.samples, resolved_metric)
    )
    base_cost = float(baseline_arm.manifest.total_cost_usd)
    base_lat = _median_latency(baseline_arm.samples)
    base_tokens = int(
        baseline_arm.manifest.total_prompt_tokens + baseline_arm.manifest.total_completion_tokens
    )

    raw_p_indices: list[int] = []
    raw_p_values: list[float] = []
    interim_rows: list[dict[str, Any]] = []

    for arm in arms:
        cfg = configs[arm.receipt_id]
        is_base = arm.receipt_id == eff_baseline_id
        summary = arm.manifest.metrics.get(resolved_metric)
        score = (
            summary.value
            if summary is not None
            else _mean_metric(arm.samples, resolved_metric)
        )
        cost = float(arm.manifest.total_cost_usd)
        lat = _median_latency(arm.samples)
        tokens = int(arm.manifest.total_prompt_tokens + arm.manifest.total_completion_tokens)

        delta: float | None = None
        ci_low: float | None = None
        ci_high: float | None = None
        p_raw: float | None = None
        unresolved = False
        cost_delta: float | None = None
        lat_delta: float | None = None
        tok_delta: int | None = None
        delta_per_dollar: float | None = None
        delta_per_1k_tok: float | None = None

        if not is_base:
            cand_map = {
                s.sample_id: float(flatten_sample_scores(s)[resolved_metric])
                for s in arm.samples
                if resolved_metric in flatten_sample_scores(s)
            }
            shared_ids = sorted(set(base_score_map) & set(cand_map))
            if shared_ids:
                b_vals = [base_score_map[sid] for sid in shared_ids]
                c_vals = [cand_map[sid] for sid in shared_ids]
                paired_clusters: list[str] | None = None
                if bootstrap_mode == "cluster" and eff_cluster_by is not None:
                    sample_lookup = {s.sample_id: s for s in baseline_arm.samples}
                    paired_clusters = [
                        str(sample_lookup[sid].metadata.get(eff_cluster_by) or sid)
                        for sid in shared_ids
                    ]
                nf = measure_noise_floor(
                    ["1" if v >= 0.5 else "0" for v in b_vals],
                    ["1" if v >= 0.5 else "0" for v in c_vals],
                )
                nf_val = nf.flip_rate * 0.25 if nf.flip_rate > 0.0 else 0.0
                paired = paired_cluster_bootstrap_test(
                    b_vals,
                    c_vals,
                    cluster_ids=paired_clusters,
                    bootstrap_iters=1000,
                    seed=seed,
                    noise_floor=nf_val,
                )
                delta = paired.mean_delta
                ci_low = paired.ci_low
                ci_high = paired.ci_high
                is_binary = all(v in (0.0, 1.0) for v in b_vals + c_vals)
                p_raw = mcnemar_test(b_vals, c_vals).p_value if is_binary else paired.p_value
                unresolved = paired.unresolved or (abs(delta) < nf_val)
                raw_p_indices.append(len(interim_rows))
                raw_p_values.append(p_raw)
            else:
                delta = score - base_score

            cost_delta = cost - base_cost
            if lat is not None and base_lat is not None:
                lat_delta = lat - base_lat
            tok_delta = tokens - base_tokens
            if delta is not None and cost_delta is not None and abs(cost_delta) > 1e-9:
                delta_per_dollar = delta / cost_delta
            if delta is not None and tok_delta is not None and tok_delta != 0:
                delta_per_1k_tok = delta / (tok_delta / 1000.0)

        interim_rows.append(
            {
                "receipt_id": arm.receipt_id,
                "run_id": arm.manifest.run_id,
                "model_id": str(cfg.get("model_id") or arm.manifest.model_id),
                "is_baseline": is_base,
                "harness_config": cfg,
                "varying_values": {f: cfg.get(f) for f in varying_factors},
                "n_samples": len(arm.samples),
                "score": score,
                "delta_vs_baseline": delta,
                "delta_ci_low": ci_low,
                "delta_ci_high": ci_high,
                "p_value_raw": p_raw,
                "unresolved": unresolved,
                "total_cost_usd": cost,
                "cost_delta_usd": cost_delta,
                "median_latency_ms": lat,
                "latency_delta_ms": lat_delta,
                "total_tokens": tokens,
                "tokens_delta": tok_delta,
                "score_delta_per_dollar": delta_per_dollar,
                "score_delta_per_1k_tokens": delta_per_1k_tok,
                "safety_gate_passed": arm.manifest.safety_gate_passed,
                "critical_harm_count": arm.manifest.critical_harm_count,
                "reportable": arm.manifest.reportable,
            }
        )

    bh_map: dict[int, float] = {}
    if raw_p_values:
        mult = apply_multiplicity_correction(raw_p_values)
        for row_idx, adj in zip(raw_p_indices, mult.p_adj_bh, strict=False):
            bh_map[row_idx] = adj

    rows = [
        AblationRow(
            receipt_id=r["receipt_id"],
            run_id=r["run_id"],
            model_id=r["model_id"],
            is_baseline=r["is_baseline"],
            harness_config=r["harness_config"],
            varying_values=r["varying_values"],
            n_samples=r["n_samples"],
            score=r["score"],
            delta_vs_baseline=r["delta_vs_baseline"],
            delta_ci_low=r["delta_ci_low"],
            delta_ci_high=r["delta_ci_high"],
            p_value_raw=r["p_value_raw"],
            p_adj_bh=bh_map.get(idx),
            unresolved=r["unresolved"],
            total_cost_usd=r["total_cost_usd"],
            cost_delta_usd=r["cost_delta_usd"],
            median_latency_ms=r["median_latency_ms"],
            latency_delta_ms=r["latency_delta_ms"],
            total_tokens=r["total_tokens"],
            tokens_delta=r["tokens_delta"],
            score_delta_per_dollar=r["score_delta_per_dollar"],
            score_delta_per_1k_tokens=r["score_delta_per_1k_tokens"],
            safety_gate_passed=r["safety_gate_passed"],
            critical_harm_count=r["critical_harm_count"],
            reportable=r["reportable"],
        )
        for idx, r in enumerate(interim_rows)
    ]

    return AblationResult(
        metric=resolved_metric,
        baseline_id=eff_baseline_id,
        model_locked=model_locked,
        model_ids=model_ids,
        varying_factors=varying_factors,
        cluster_by=eff_cluster_by,
        n_clusters=eff_n_clusters,
        bootstrap_mode=bootstrap_mode,
        warnings=warnings,
        rows=rows,
    )


@dataclass(frozen=True)
class DiffHunkLine:
    """Single line inside a unified prompt/rubric diff."""

    kind: Literal["context", "added", "removed"]
    text: str


@dataclass(frozen=True)
class FieldDiff:
    """Unified diff or hash-only change indicator for one prompt/rubric field."""

    field: str
    changed: bool
    hash_only_changed: bool
    baseline_hash: str | None
    candidate_hash: str | None
    lines: list[DiffHunkLine] = dataclass_field(default_factory=list)


@dataclass(frozen=True)
class PromptRubricDiff:
    """Prompt, system prompt, and judge rubric diffs between baseline and candidate."""

    baseline_id: str
    candidate_id: str
    has_changes: bool
    fields: list[FieldDiff] = dataclass_field(default_factory=list)


def compute_prompt_rubric_diff(
    baseline_manifest: ReceiptManifest,
    candidate_manifest: ReceiptManifest,
    *,
    baseline_id: str = "",
    candidate_id: str = "",
) -> PromptRubricDiff:
    """Compute secret-redacted line diffs for system_prompt, prompt_template, and judge_rubric."""
    cfg_a = extract_harness_config(baseline_manifest)
    cfg_b = extract_harness_config(candidate_manifest)
    fields_out: list[FieldDiff] = []
    any_changed = False

    for fname in ("system_prompt", "prompt_template", "judge_rubric"):
        hash_key = f"{fname}_hash"
        h_a_raw = cfg_a.get(hash_key)
        h_b_raw = cfg_b.get(hash_key)
        h_a = str(h_a_raw) if h_a_raw else None
        h_b = str(h_b_raw) if h_b_raw else None
        snap_a_raw = cfg_a.get(fname)
        snap_b_raw = cfg_b.get(fname)
        snap_a = redact_secrets(str(snap_a_raw)) if snap_a_raw is not None else None
        snap_b = redact_secrets(str(snap_b_raw)) if snap_b_raw is not None else None

        if snap_a is not None or snap_b is not None:
            if (snap_a is None or snap_b is None) and h_a != h_b and (snap_a != snap_b):
                # One receipt has a snapshot and the other is legacy hash-only
                if snap_a is None and h_a is not None:
                    fields_out.append(
                        FieldDiff(
                            field=fname,
                            changed=True,
                            hash_only_changed=True,
                            baseline_hash=h_a,
                            candidate_hash=h_b,
                            lines=[],
                        )
                    )
                    any_changed = True
                    continue
                if snap_b is None and h_b is not None:
                    fields_out.append(
                        FieldDiff(
                            field=fname,
                            changed=True,
                            hash_only_changed=True,
                            baseline_hash=h_a,
                            candidate_hash=h_b,
                            lines=[],
                        )
                    )
                    any_changed = True
                    continue

            a_lines = (snap_a or "").splitlines()
            b_lines = (snap_b or "").splitlines()
            changed = a_lines != b_lines
            hunk_lines: list[DiffHunkLine] = []
            if changed:
                any_changed = True
                for raw_line in difflib.unified_diff(
                    a_lines,
                    b_lines,
                    fromfile="baseline",
                    tofile="candidate",
                    n=2,
                    lineterm="",
                ):
                    if raw_line.startswith(("---", "+++", "@@")):
                        continue
                    safe_line = redact_secrets(raw_line)
                    if safe_line.startswith("+"):
                        hunk_lines.append(DiffHunkLine(kind="added", text=safe_line[1:]))
                    elif safe_line.startswith("-"):
                        hunk_lines.append(DiffHunkLine(kind="removed", text=safe_line[1:]))
                    else:
                        text_body = safe_line[1:] if safe_line.startswith(" ") else safe_line
                        hunk_lines.append(DiffHunkLine(kind="context", text=text_body))
            fields_out.append(
                FieldDiff(
                    field=fname,
                    changed=changed,
                    hash_only_changed=False,
                    baseline_hash=h_a,
                    candidate_hash=h_b,
                    lines=hunk_lines,
                )
            )
        else:
            changed = h_a != h_b
            if changed:
                any_changed = True
            fields_out.append(
                FieldDiff(
                    field=fname,
                    changed=changed,
                    hash_only_changed=changed,
                    baseline_hash=h_a,
                    candidate_hash=h_b,
                    lines=[],
                )
            )

    return PromptRubricDiff(
        baseline_id=baseline_id or baseline_manifest.run_id,
        candidate_id=candidate_id or candidate_manifest.run_id,
        has_changes=any_changed,
        fields=fields_out,
    )
