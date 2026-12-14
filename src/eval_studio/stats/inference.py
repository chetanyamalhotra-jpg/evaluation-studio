"""Reviewer-grade paired inference, BH-FDR/Holm multiplicity, cluster bootstrap & variance."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from eval_studio.core.schema import ScoredSample

DEFAULT_CLUSTER_KEYS: tuple[str, ...] = ("cluster_id", "paper_id", "case_id", "vignette_id")


@dataclass(frozen=True)
class MultiplicityResult:
    """Multiplicity-adjusted p-values across a family of pairwise hypothesis tests."""

    p_raw: list[float]
    p_adj_bh: list[float]
    p_adj_holm: list[float]
    raw_significant: list[bool]
    bh_significant: list[bool]
    holm_significant: list[bool]
    multiplicity_flipped: list[bool]
    alpha: float


@dataclass(frozen=True)
class ClusterBootstrapResult:
    """Single-run cluster bootstrap mean and confidence interval."""

    mean: float
    stderr: float
    ci_low: float
    ci_high: float
    n_samples: int
    n_clusters: int
    clustered: bool
    bootstrap_iters: int
    seed: int
    warning: str | None = None


@dataclass(frozen=True)
class PairedDeltaResult:
    """Paired delta inference with i.i.d. or cluster bootstrap CI and noise-floor check."""

    mean_delta: float
    stderr: float
    ci_low: float
    ci_high: float
    p_value: float
    n_samples: int
    n_clusters: int
    bootstrap_mode: Literal["iid", "cluster"]
    iters_executed: int
    seed: int
    significant: bool
    unresolved: bool


@dataclass(frozen=True)
class VarianceDecompositionResult:
    """Within-item (stochastic repeat) vs. between-item variance decomposition."""

    within_item_variance: float
    between_item_variance: float
    total_variance: float
    icc: float
    n_items: int
    mean_repeats: float


def _validate_p_values(p_values: Sequence[float]) -> list[float]:
    cleaned: list[float] = []
    for p in p_values:
        fp = float(p)
        if not np.isfinite(fp) or fp < 0.0 or fp > 1.0:
            raise ValueError(f"p-value must lie in [0.0, 1.0], got {p!r}.")
        cleaned.append(fp)
    return cleaned


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR adjusted p-values preserving input order."""
    vals = _validate_p_values(p_values)
    m = len(vals)
    if m == 0:
        return []
    if m == 1:
        return [min(1.0, max(0.0, vals[0]))]

    order = sorted(range(m), key=lambda i: vals[i])
    adjusted_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        raw_p = vals[order[rank_idx]]
        bh_val = min(1.0, (raw_p * m) / rank)
        running_min = min(running_min, bh_val)
        adjusted_sorted[rank_idx] = running_min

    out = [0.0] * m
    for rank_idx, orig_idx in enumerate(order):
        out[orig_idx] = max(0.0, min(1.0, adjusted_sorted[rank_idx]))
    return out


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Compute Holm-Bonferroni step-down adjusted p-values preserving input order."""
    vals = _validate_p_values(p_values)
    m = len(vals)
    if m == 0:
        return []
    if m == 1:
        return [min(1.0, max(0.0, vals[0]))]

    order = sorted(range(m), key=lambda i: vals[i])
    adjusted_sorted = [0.0] * m
    running_max = 0.0
    for rank_idx in range(m):
        raw_p = vals[order[rank_idx]]
        holm_val = min(1.0, raw_p * (m - rank_idx))
        running_max = max(running_max, holm_val)
        adjusted_sorted[rank_idx] = running_max

    out = [0.0] * m
    for rank_idx, orig_idx in enumerate(order):
        out[orig_idx] = max(0.0, min(1.0, adjusted_sorted[rank_idx]))
    return out


def apply_multiplicity_correction(
    p_values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> MultiplicityResult:
    """Compute BH-FDR and Holm-Bonferroni adjustments and flag flipped significance."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly between 0 and 1.")
    p_raw = _validate_p_values(p_values)
    p_bh = benjamini_hochberg(p_raw)
    p_holm = holm_bonferroni(p_raw)
    raw_sig = [p < alpha for p in p_raw]
    bh_sig = [p < alpha for p in p_bh]
    holm_sig = [p < alpha for p in p_holm]
    flipped = [r and not b for r, b in zip(raw_sig, bh_sig, strict=True)]
    return MultiplicityResult(
        p_raw=p_raw,
        p_adj_bh=p_bh,
        p_adj_holm=p_holm,
        raw_significant=raw_sig,
        bh_significant=bh_sig,
        holm_significant=holm_sig,
        multiplicity_flipped=flipped,
        alpha=alpha,
    )


def _extract_sample_meta_cluster(sample: ScoredSample, key: str) -> str | None:
    val = sample.metadata.get(key)
    if val is not None and str(val).strip():
        return str(val).strip()
    if sample.raw_responses:
        r_meta = sample.raw_responses[0].metadata
        if isinstance(r_meta, dict):
            r_val = r_meta.get(key)
            if r_val is not None and str(r_val).strip():
                return str(r_val).strip()
    return None


def detect_cluster_ids(
    samples: Sequence[ScoredSample],
    *,
    cluster_by: str | None = None,
) -> tuple[list[str], str | None]:
    """Detect cluster IDs from sample metadata, falling back to `sample_id`."""
    if not samples:
        return [], None

    candidate_keys = (cluster_by,) if cluster_by else DEFAULT_CLUSTER_KEYS
    for key in candidate_keys:
        if not key:
            continue
        found = [_extract_sample_meta_cluster(s, key) for s in samples]
        if any(v is not None for v in found):
            resolved = [
                v if v is not None else s.sample_id
                for v, s in zip(found, samples, strict=True)
            ]
            return resolved, key

    return [s.sample_id for s in samples], None


def _build_cluster_groups(
    cluster_ids: Sequence[str],
    n_items: int,
) -> list[np.ndarray[tuple[int], np.dtype[np.intp]]]:
    if len(cluster_ids) != n_items:
        raise ValueError("cluster_ids must have the same length as values.")
    groups: dict[str, list[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        groups.setdefault(str(cid), []).append(idx)
    return [np.asarray(idxs, dtype=np.intp) for idxs in groups.values()]


def cluster_bootstrap_ci(
    values: Sequence[float] | np.ndarray[Any, Any],
    cluster_ids: Sequence[str],
    *,
    bootstrap_iters: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 1234,
) -> ClusterBootstrapResult:
    """Compute cluster-resampled bootstrap mean, stderr, and confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("values must be non-empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values must contain only finite numbers.")
    if bootstrap_iters <= 0:
        raise ValueError("bootstrap_iters must be > 0.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    groups = _build_cluster_groups(cluster_ids, n)
    n_clusters = len(groups)
    mean_val = float(np.mean(arr))
    clustered = n_clusters < n
    warning = (
        f"Clustered data detected ({n_clusters} clusters across {n} items); "
        "using cluster bootstrap."
        if clustered
        else None
    )

    if n_clusters < 2:
        return ClusterBootstrapResult(
            mean=mean_val,
            stderr=0.0,
            ci_low=mean_val,
            ci_high=mean_val,
            n_samples=n,
            n_clusters=n_clusters,
            clustered=clustered,
            bootstrap_iters=bootstrap_iters,
            seed=seed,
            warning=warning or "Fewer than 2 clusters; CI collapses to point estimate.",
        )

    rng = np.random.default_rng(seed)
    boot_means = np.empty(bootstrap_iters, dtype=np.float64)
    for i in range(bootstrap_iters):
        picked_clusters = rng.integers(0, n_clusters, size=n_clusters)
        picked_idx = np.concatenate([groups[c] for c in picked_clusters])
        boot_means[i] = float(np.mean(arr[picked_idx]))

    stderr = float(np.std(boot_means, ddof=1)) if bootstrap_iters > 1 else 0.0
    alpha = 1.0 - confidence_level
    q_low, q_high = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return ClusterBootstrapResult(
        mean=mean_val,
        stderr=stderr,
        ci_low=float(q_low),
        ci_high=float(q_high),
        n_samples=n,
        n_clusters=n_clusters,
        clustered=clustered,
        bootstrap_iters=bootstrap_iters,
        seed=seed,
        warning=warning,
    )


def paired_cluster_bootstrap_test(
    scores_a: Sequence[float] | np.ndarray[Any, Any],
    scores_b: Sequence[float] | np.ndarray[Any, Any],
    *,
    cluster_ids: Sequence[str] | None = None,
    bootstrap_iters: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 1234,
    noise_floor: float = 0.0,
) -> PairedDeltaResult:
    """Run paired delta bootstrap (i.i.d. or cluster-resampled) for `scores_b - scores_a`."""
    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    if len(arr_a) != len(arr_b) or len(arr_a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty and equal length.")
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("scores_a and scores_b must contain only finite values.")
    if bootstrap_iters <= 0:
        raise ValueError("bootstrap_iters must be > 0.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    diffs = arr_b - arr_a
    n = len(diffs)
    mean_delta = float(np.mean(diffs))

    eff_clusters = list(cluster_ids) if cluster_ids is not None else [str(i) for i in range(n)]
    groups = _build_cluster_groups(eff_clusters, n)
    n_clusters = len(groups)
    mode: Literal["iid", "cluster"] = (
        "cluster" if (cluster_ids is not None and n_clusters < n) else "iid"
    )

    if n_clusters < 2:
        return PairedDeltaResult(
            mean_delta=mean_delta,
            stderr=0.0,
            ci_low=mean_delta,
            ci_high=mean_delta,
            p_value=1.0,
            n_samples=n,
            n_clusters=n_clusters,
            bootstrap_mode=mode,
            iters_executed=bootstrap_iters,
            seed=seed,
            significant=False,
            unresolved=True,
        )

    rng = np.random.default_rng(seed)
    boot_deltas = np.empty(bootstrap_iters, dtype=np.float64)
    if mode == "cluster":
        for i in range(bootstrap_iters):
            picked = rng.integers(0, n_clusters, size=n_clusters)
            picked_idx = np.concatenate([groups[c] for c in picked])
            boot_deltas[i] = float(np.mean(diffs[picked_idx]))
    else:
        for i in range(bootstrap_iters):
            idx = rng.integers(0, n, size=n)
            boot_deltas[i] = float(np.mean(diffs[idx]))

    stderr = float(np.std(boot_deltas, ddof=1)) if bootstrap_iters > 1 else 0.0
    alpha = 1.0 - confidence_level
    q_low, q_high = np.quantile(boot_deltas, [alpha / 2.0, 1.0 - alpha / 2.0])
    ci_low = float(q_low)
    ci_high = float(q_high)

    if mean_delta == 0.0:
        p_value = 1.0
    else:
        null_deltas = boot_deltas - mean_delta
        extreme = int(np.sum(np.abs(null_deltas) >= abs(mean_delta)))
        p_value = float((extreme + 1) / (bootstrap_iters + 1))

    ci_excludes_zero = bool(ci_low > 0.0 or ci_high < 0.0)
    above_noise = abs(mean_delta) >= max(0.0, float(noise_floor))
    significant = ci_excludes_zero
    unresolved = (not ci_excludes_zero) or (not above_noise)
    return PairedDeltaResult(
        mean_delta=mean_delta,
        stderr=stderr,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value=p_value,
        n_samples=n,
        n_clusters=n_clusters,
        bootstrap_mode=mode,
        iters_executed=bootstrap_iters,
        seed=seed,
        significant=significant,
        unresolved=unresolved,
    )


def decompose_repeat_variance(
    per_sample_repeat_scores: Sequence[Sequence[float]],
) -> VarianceDecompositionResult:
    """Decompose total variance into within-item (repeat) vs. between-item components."""
    valid_items = [
        np.asarray(scores, dtype=np.float64)
        for scores in per_sample_repeat_scores
        if len(scores) > 0
    ]
    if not valid_items:
        return VarianceDecompositionResult(
            within_item_variance=0.0,
            between_item_variance=0.0,
            total_variance=0.0,
            icc=0.0,
            n_items=0,
            mean_repeats=0.0,
        )

    item_means = np.asarray([float(np.mean(arr)) for arr in valid_items], dtype=np.float64)
    between_var = float(np.var(item_means, ddof=1)) if len(item_means) > 1 else 0.0

    within_vars = [float(np.var(arr, ddof=1)) for arr in valid_items if len(arr) > 1]
    within_var = float(np.mean(within_vars)) if within_vars else 0.0
    total_var = within_var + between_var
    icc = (between_var / total_var) if total_var > 0.0 else 1.0
    mean_repeats = float(np.mean([len(arr) for arr in valid_items]))
    return VarianceDecompositionResult(
        within_item_variance=within_var,
        between_item_variance=between_var,
        total_variance=total_var,
        icc=icc,
        n_items=len(valid_items),
        mean_repeats=mean_repeats,
    )


def compute_repeat_variance_from_samples(
    samples: Sequence[ScoredSample],
    metric_name: str | None = None,
) -> VarianceDecompositionResult | None:
    """Extract `repeat_scores` from ScoredSample metadata and decompose variance."""
    per_item: list[list[float]] = []
    for s in samples:
        raw_rep = s.metadata.get("repeat_scores")
        if isinstance(raw_rep, dict):
            target_key = metric_name if (metric_name and metric_name in raw_rep) else None
            if target_key is None and raw_rep:
                target_key = next(iter(raw_rep))
            vals = raw_rep.get(target_key) if target_key else None
            if isinstance(vals, list) and len(vals) > 1:
                per_item.append([float(v) for v in vals])
        elif isinstance(raw_rep, list) and len(raw_rep) > 1:
            per_item.append([float(v) for v in raw_rep])

    if not per_item:
        return None
    return decompose_repeat_variance(per_item)
