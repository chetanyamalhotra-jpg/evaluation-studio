"""Subgroup breakdown matrix (Model x Category) and Pareto frontier analytics."""

from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from eval_studio.core.schema import ScoredSample
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.receipts.triage import flatten_sample_scores, sample_latency_ms

_SUBGROUP_KEYS: tuple[str, ...] = (
    "category",
    "mode_b_category",
    "specialty",
    "domain",
    "section",
)


class ReceiptBundleLike(Protocol):
    """Structural protocol satisfied by LoadedReceiptBundle and SubgroupReceiptInput."""

    @property
    def receipt_id(self) -> str: ...

    @property
    def manifest(self) -> ReceiptManifest: ...

    @property
    def samples(self) -> list[ScoredSample]: ...


@dataclass(frozen=True)
class SubgroupReceiptInput:
    """Lightweight input wrapper for subgroup & Pareto computation."""

    receipt_id: str
    manifest: ReceiptManifest
    samples: list[ScoredSample]


@dataclass(frozen=True)
class SubgroupCell:
    """Single (receipt, category) cell with deterministic bootstrap 95% CI."""

    category: str
    n: int
    score: float
    ci_low: float
    ci_high: float
    delta_vs_baseline: float | None
    critical_harm_count: int


@dataclass(frozen=True)
class SubgroupRow:
    """Per-receipt row across all detected subgroup categories."""

    receipt_id: str
    run_id: str
    model_id: str
    is_baseline: bool
    cells: dict[str, SubgroupCell] = field(default_factory=dict)


@dataclass(frozen=True)
class SubgroupMatrixResult:
    """Model x Category subgroup breakdown matrix."""

    metric: str
    detected_field: str | None
    categories: list[str]
    baseline_id: str | None
    rows: list[SubgroupRow]


@dataclass(frozen=True)
class ParetoPoint:
    """Single receipt plotted on a cost or latency Pareto frontier."""

    receipt_id: str
    run_id: str
    model_id: str
    score: float
    x_value: float
    x_kind: Literal["cost_usd", "median_latency_ms"]
    pareto_optimal: bool
    dominated_by: list[str] = field(default_factory=list)
    reportable: bool = True
    safety_gate_passed: bool = True


@dataclass(frozen=True)
class ParetoFrontierResult:
    """Cost and latency Pareto frontiers for compared receipts."""

    metric: str
    cost_frontier: list[ParetoPoint]
    latency_frontier: list[ParetoPoint]


def _bootstrap_ci(
    values: Sequence[float],
    *,
    seed: int = 42,
    bootstrap_iters: int = 500,
) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        v = float(values[0])
        return v, v
    rng = random.Random(seed)
    means: list[float] = []
    iters = max(1, bootstrap_iters)
    for _ in range(iters):
        draw = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(draw) / n)
    means.sort()
    lo_idx = max(0, min(iters - 1, int(0.025 * (iters - 1))))
    hi_idx = max(0, min(iters - 1, int(0.975 * (iters - 1))))
    return float(means[lo_idx]), float(means[hi_idx])


def _load_task_item_metadata_map(manifest: ReceiptManifest) -> dict[str, dict[str, Any]]:
    """Fallback lookup of sample metadata from task dataset JSONL if absent on ScoredSample."""
    if not manifest.task_path:
        return {}
    task_path = Path(manifest.task_path)
    if not task_path.is_file():
        return {}
    try:
        import yaml

        raw = yaml.safe_load(task_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {}
        ds_rel = raw.get("dataset_path")
        if not isinstance(ds_rel, str) or not ds_rel.strip():
            return {}
        ds_path = (task_path.parent / ds_rel).resolve()
        if not ds_path.is_file() or ds_path.suffix.lower() != ".jsonl":
            return {}
        out: dict[str, dict[str, Any]] = {}
        for line in ds_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if isinstance(item, dict) and item.get("sample_id") is not None:
                out[str(item["sample_id"])] = item
        return out
    except Exception:
        return {}


def _detect_subgroup_field(
    bundles: Sequence[ReceiptBundleLike],
    task_meta_by_receipt: dict[str, dict[str, dict[str, Any]]],
) -> str | None:
    for key in _SUBGROUP_KEYS:
        for b in bundles:
            tmap = task_meta_by_receipt.get(b.receipt_id, {})
            for s in b.samples:
                val = s.metadata.get(key)
                if val is None and s.sample_id in tmap:
                    item_meta = tmap[s.sample_id].get("metadata")
                    if isinstance(item_meta, dict):
                        val = item_meta.get(key)
                    if val is None:
                        val = tmap[s.sample_id].get(key)
                if isinstance(val, str) and val.strip():
                    return key
    return None


def compute_subgroup_matrix(
    bundles: Sequence[ReceiptBundleLike],
    metric: str,
    *,
    baseline_id: str | None = None,
    seed: int = 42,
    bootstrap_iters: int = 500,
) -> SubgroupMatrixResult:
    """Compute a Model x Category matrix with deterministic bootstrap CIs and baseline deltas."""
    if not bundles:
        return SubgroupMatrixResult(
            metric=metric,
            detected_field=None,
            categories=[],
            baseline_id=baseline_id,
            rows=[],
        )

    task_meta_by_receipt = {
        b.receipt_id: _load_task_item_metadata_map(b.manifest) for b in bundles
    }
    detected_field = _detect_subgroup_field(bundles, task_meta_by_receipt)
    if detected_field is None:
        return SubgroupMatrixResult(
            metric=metric,
            detected_field=None,
            categories=[],
            baseline_id=baseline_id,
            rows=[],
        )

    eff_baseline_id = baseline_id or bundles[0].receipt_id
    baseline_bundle = next(
        (
            b
            for b in bundles
            if b.receipt_id == eff_baseline_id or b.manifest.run_id == eff_baseline_id
        ),
        bundles[0],
    )
    eff_baseline_id = baseline_bundle.receipt_id

    all_categories: set[str] = set()
    per_bundle_scores: dict[str, dict[str, list[float]]] = {}
    per_bundle_harms: dict[str, dict[str, int]] = {}

    for b in bundles:
        tmap = task_meta_by_receipt.get(b.receipt_id, {})
        cat_scores: dict[str, list[float]] = defaultdict(list)
        cat_harms: dict[str, int] = defaultdict(int)
        for s in b.samples:
            raw_cat = s.metadata.get(detected_field)
            if (not isinstance(raw_cat, str) or not raw_cat.strip()) and s.sample_id in tmap:
                item_meta = tmap[s.sample_id].get("metadata")
                if isinstance(item_meta, dict):
                    raw_cat = item_meta.get(detected_field)
                if not isinstance(raw_cat, str) or not raw_cat.strip():
                    raw_cat = tmap[s.sample_id].get(detected_field)
            if not isinstance(raw_cat, str) or not raw_cat.strip():
                continue
            cat = raw_cat.strip()
            scores = flatten_sample_scores(s)
            if metric not in scores:
                continue
            all_categories.add(cat)
            cat_scores[cat].append(float(scores[metric]))
            if bool(s.metadata.get("critical_harm")):
                cat_harms[cat] += 1
        per_bundle_scores[b.receipt_id] = cat_scores
        per_bundle_harms[b.receipt_id] = cat_harms

    sorted_cats = sorted(all_categories)
    if not sorted_cats:
        return SubgroupMatrixResult(
            metric=metric,
            detected_field=None,
            categories=[],
            baseline_id=eff_baseline_id,
            rows=[],
        )

    base_scores_by_cat = per_bundle_scores.get(eff_baseline_id, {})
    base_means: dict[str, float] = {
        cat: (sum(vals) / len(vals))
        for cat, vals in base_scores_by_cat.items()
        if vals
    }

    rows: list[SubgroupRow] = []
    for r_idx, b in enumerate(bundles):
        is_base = b.receipt_id == eff_baseline_id
        cells: dict[str, SubgroupCell] = {}
        b_scores = per_bundle_scores.get(b.receipt_id, {})
        b_harms = per_bundle_harms.get(b.receipt_id, {})
        for c_idx, cat in enumerate(sorted_cats):
            vals = b_scores.get(cat)
            if not vals:
                continue
            mean_val = sum(vals) / len(vals)
            ci_lo, ci_hi = _bootstrap_ci(
                vals,
                seed=seed + r_idx * 97 + c_idx * 13,
                bootstrap_iters=bootstrap_iters,
            )
            delta = (
                None
                if is_base or cat not in base_means
                else (mean_val - base_means[cat])
            )
            cells[cat] = SubgroupCell(
                category=cat,
                n=len(vals),
                score=mean_val,
                ci_low=ci_lo,
                ci_high=ci_hi,
                delta_vs_baseline=delta,
                critical_harm_count=b_harms.get(cat, 0),
            )
        rows.append(
            SubgroupRow(
                receipt_id=b.receipt_id,
                run_id=b.manifest.run_id,
                model_id=b.manifest.model_id,
                is_baseline=is_base,
                cells=cells,
            )
        )

    return SubgroupMatrixResult(
        metric=metric,
        detected_field=detected_field,
        categories=sorted_cats,
        baseline_id=eff_baseline_id,
        rows=rows,
    )


def _compute_frontier_points(
    raw_points: Sequence[tuple[ReceiptBundleLike, float, float]],
    x_kind: Literal["cost_usd", "median_latency_ms"],
) -> list[ParetoPoint]:
    out: list[ParetoPoint] = []
    for idx_a, (ba, score_a, x_a) in enumerate(raw_points):
        rep_a = bool(ba.manifest.reportable) and (
            "selection_biased_metric_rerun" not in ba.manifest.audit_flags
        )
        dominated_by: list[str] = []
        for idx_b, (bb, score_b, x_b) in enumerate(raw_points):
            if idx_a == idx_b:
                continue
            rep_b = bool(bb.manifest.reportable) and (
                "selection_biased_metric_rerun" not in bb.manifest.audit_flags
            )
            # Selection-bias integrity: non-reportable receipts must never dominate reportable ones.
            if rep_a and not rep_b:
                continue
            if score_b >= score_a and x_b <= x_a and (score_b > score_a or x_b < x_a):
                dominated_by.append(bb.receipt_id)
        out.append(
            ParetoPoint(
                receipt_id=ba.receipt_id,
                run_id=ba.manifest.run_id,
                model_id=ba.manifest.model_id,
                score=score_a,
                x_value=x_a,
                x_kind=x_kind,
                pareto_optimal=(len(dominated_by) == 0),
                dominated_by=dominated_by,
                reportable=rep_a,
                safety_gate_passed=bool(ba.manifest.safety_gate_passed),
            )
        )
    return out


def compute_pareto_frontier(
    bundles: Sequence[ReceiptBundleLike],
    metric: str,
) -> ParetoFrontierResult:
    """Compute cost and median-latency Pareto frontiers across compared receipts."""
    cost_inputs: list[tuple[ReceiptBundleLike, float, float]] = []
    latency_inputs: list[tuple[ReceiptBundleLike, float, float]] = []

    for b in bundles:
        m_sum = b.manifest.metrics.get(metric)
        if m_sum is not None:
            score = float(m_sum.value)
        else:
            vals = [
                float(scores[metric])
                for s in b.samples
                if metric in (scores := flatten_sample_scores(s))
            ]
            score = (sum(vals) / len(vals)) if vals else 0.0

        cost_inputs.append((b, score, float(b.manifest.total_cost_usd)))
        lats = [lat for s in b.samples if (lat := sample_latency_ms(s)) is not None]
        if lats:
            latency_inputs.append((b, score, float(statistics.median(lats))))

    return ParetoFrontierResult(
        metric=metric,
        cost_frontier=_compute_frontier_points(cost_inputs, "cost_usd"),
        latency_frontier=_compute_frontier_points(latency_inputs, "median_latency_ms"),
    )
