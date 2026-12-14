"""Streaming single-receipt and pairwise failure triage filter engine."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from eval_studio.cache.triage_store import SampleTriageRecord
from eval_studio.core.schema import ScoredSample

SingleTriageFilter = Literal[
    "all",
    "judge_pass_exact_fail",
    "clinical_norm_rescue",
    "truncated_thinking",
    "latency_outlier",
    "errors_only",
    "critical_harm",
    "needs_human_review",
    "tagged",
]

PairwiseTriageFilter = Literal[
    "all",
    "model_a_won",
    "model_b_won",
    "both_failed",
    "disagreements",
]


def flatten_sample_scores(sample: ScoredSample) -> dict[str, float]:
    """Flatten `ScoredSample.metrics` (`filter -> metric -> score`) into a flat map."""
    flat: dict[str, float] = {}
    for filter_name, m_map in sample.metrics.items():
        for m_name, val in m_map.items():
            fval = float(val)
            flat[f"{filter_name}:{m_name}"] = fval
            if m_name not in flat:
                flat[m_name] = fval
    return flat


def sample_latency_ms(sample: ScoredSample) -> float | None:
    """Return max positive latency_ms across raw responses for a sample."""
    vals = [
        float(r.latency_ms)
        for r in sample.raw_responses
        if r.latency_ms is not None and r.latency_ms >= 0.0
    ]
    return max(vals) if vals else None


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def compute_latency_threshold_ms(samples_path: Path) -> float | None:
    """Stream `samples.jsonl` to compute P90 / 2x-median outlier threshold without full load."""
    if not samples_path.is_file():
        return None
    latencies: list[float] = []
    with samples_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj: Any = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            raw_resps = obj.get("raw_responses") if isinstance(obj, dict) else None
            if not isinstance(raw_resps, list):
                continue
            item_lats = [
                float(r["latency_ms"])
                for r in raw_resps
                if isinstance(r, dict)
                and isinstance(r.get("latency_ms"), (int, float))
                and float(r["latency_ms"]) >= 0.0
            ]
            if item_lats:
                latencies.append(max(item_lats))

    if len(latencies) < 2:
        return None
    latencies.sort()
    median_lat = _percentile(latencies, 0.5)
    p90_lat = _percentile(latencies, 0.9)
    # Require strictly higher than median when all latencies are identical
    threshold = max(p90_lat, median_lat * 2.0) if len(latencies) < 5 else p90_lat
    if threshold <= median_lat and latencies[-1] > median_lat:
        threshold = max(p90_lat, median_lat * 2.0)
    return threshold


def matches_sample_status(
    sample: ScoredSample,
    status: Literal["all", "passed", "failed", "truncated"],
) -> bool:
    """Check whether a sample satisfies a status filter."""
    if status == "all":
        return True
    has_err = any(bool((r.metadata or {}).get("error")) for r in sample.raw_responses)
    is_trunc = any(r.thinking_truncated for r in sample.raw_responses)
    flat_scores = flatten_sample_scores(sample)
    first_score = next(iter(flat_scores.values()), None)
    if status == "truncated":
        return is_trunc
    if status == "failed":
        return has_err or is_trunc or (first_score is not None and first_score < 1.0)
    return not (has_err or is_trunc or (first_score is not None and first_score < 1.0))


def matches_single_triage(
    sample: ScoredSample,
    *,
    triage_filter: SingleTriageFilter = "all",
    tag: str | None = None,
    triage_record: SampleTriageRecord | None = None,
    latency_threshold_ms: float | None = None,
    expect_judge: bool = False,
) -> bool:
    """Evaluate whether a single sample matches the requested triage filter."""
    if triage_filter == "all":
        return True

    scores = flatten_sample_scores(sample)
    if triage_filter == "judge_pass_exact_fail":
        judge_score = scores.get("llm_judge")
        em_score = scores.get("exact_match")
        return (
            judge_score is not None
            and judge_score >= 0.5
            and em_score is not None
            and em_score == 0.0
        )

    if triage_filter == "clinical_norm_rescue":
        cnm_score = scores.get("clinical_normalized_match")
        em_score = scores.get("exact_match")
        return (
            cnm_score is not None
            and cnm_score == 1.0
            and em_score is not None
            and em_score == 0.0
        )

    if triage_filter == "truncated_thinking":
        return any(r.thinking_truncated for r in sample.raw_responses)

    if triage_filter == "latency_outlier":
        if latency_threshold_ms is None:
            return False
        lat = sample_latency_ms(sample)
        return lat is not None and lat > 0.0 and lat >= latency_threshold_ms

    if triage_filter == "errors_only":
        has_err = any(bool((r.metadata or {}).get("error")) for r in sample.raw_responses)
        missing_judge = expect_judge and "llm_judge" not in scores
        return has_err or missing_judge or not sample.raw_responses

    if triage_filter == "critical_harm":
        return bool(sample.metadata.get("critical_harm", False)) or (
            str(sample.metadata.get("harm_severity", "")).lower() == "critical"
        )

    if triage_filter == "needs_human_review":
        return bool(sample.metadata.get("needs_human_review", False)) or bool(
            sample.metadata.get("judge_disagreement", False)
        )

    # triage_filter == "tagged"
    rec_tags = triage_record.tags if triage_record is not None else []
    cleaned_tag = (tag or "").strip().lower()
    if not cleaned_tag or cleaned_tag == "any_tag":
        return len(rec_tags) > 0
    if cleaned_tag == "untagged":
        return len(rec_tags) == 0
    return cleaned_tag in rec_tags


def matches_search_query(sample: ScoredSample, needle: str | None) -> bool:
    """Case-insensitive substring search across prompt, target, outputs, and traces."""
    if needle is None:
        return True
    haystack = " ".join(
        [
            sample.sample_id,
            sample.input_text,
            str(sample.target),
            " ".join(r.text or "" for r in sample.raw_responses),
            " ".join(r.reasoning_trace or "" for r in sample.raw_responses),
            json.dumps(sample.filtered_responses, ensure_ascii=False),
        ]
    ).casefold()
    return needle in haystack


@dataclass(frozen=True)
class FilteredSamplesPage:
    """Result of streaming triage-filtered pagination over `samples.jsonl`."""

    total: int
    samples: list[ScoredSample]
    latency_threshold_ms: float | None


def stream_filtered_samples(
    samples_path: Path,
    *,
    offset: int = 0,
    limit: int | None = 50,
    q: str | None = None,
    status: Literal["all", "passed", "failed", "truncated"] = "all",
    triage_filter: SingleTriageFilter = "all",
    tag: str | None = None,
    triage_map: Mapping[str, SampleTriageRecord] | None = None,
    latency_threshold_ms: float | None = None,
    expect_judge: bool = False,
) -> FilteredSamplesPage:
    """Stream `samples.jsonl` line-by-line applying status, search, and triage filters."""
    if not samples_path.is_file():
        return FilteredSamplesPage(total=0, samples=[], latency_threshold_ms=latency_threshold_ms)

    eff_threshold = latency_threshold_ms
    if eff_threshold is None and triage_filter == "latency_outlier":
        eff_threshold = compute_latency_threshold_ms(samples_path)

    needle = q.strip().casefold() if (q and q.strip()) else None
    tmap = triage_map or {}
    matched_count = 0
    page: list[ScoredSample] = []

    with samples_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                sample = ScoredSample.model_validate_json(stripped)
            except Exception:
                continue

            if not matches_sample_status(sample, status):
                continue
            if not matches_single_triage(
                sample,
                triage_filter=triage_filter,
                tag=tag,
                triage_record=tmap.get(sample.sample_id),
                latency_threshold_ms=eff_threshold,
                expect_judge=expect_judge,
            ):
                continue
            if not matches_search_query(sample, needle):
                continue

            if limit is None:
                if matched_count >= offset:
                    page.append(sample)
            elif offset <= matched_count < offset + limit:
                page.append(sample)
            matched_count += 1

    return FilteredSamplesPage(
        total=matched_count,
        samples=page,
        latency_threshold_ms=eff_threshold,
    )


def compute_triage_summary(
    samples_path: Path,
    *,
    triage_map: Mapping[str, SampleTriageRecord] | None = None,
    expect_judge: bool = False,
) -> dict[str, Any]:
    """Compute counts across every single-receipt triage filter and tag in a single pass."""
    tmap = triage_map or {}
    threshold = compute_latency_threshold_ms(samples_path)
    counts: dict[str, int] = {
        "all": 0,
        "judge_pass_exact_fail": 0,
        "clinical_norm_rescue": 0,
        "truncated_thinking": 0,
        "latency_outlier": 0,
        "errors_only": 0,
        "critical_harm": 0,
        "needs_human_review": 0,
        "tagged": 0,
    }
    tag_counts: dict[str, int] = {}

    if samples_path.is_file():
        with samples_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    sample = ScoredSample.model_validate_json(stripped)
                except Exception:
                    continue
                counts["all"] += 1
                rec = tmap.get(sample.sample_id)
                filter_keys: tuple[SingleTriageFilter, ...] = (
                    "judge_pass_exact_fail",
                    "clinical_norm_rescue",
                    "truncated_thinking",
                    "latency_outlier",
                    "errors_only",
                    "critical_harm",
                    "needs_human_review",
                    "tagged",
                )
                for filter_key in filter_keys:
                    if matches_single_triage(
                        sample,
                        triage_filter=filter_key,
                        triage_record=rec,
                        latency_threshold_ms=threshold,
                        expect_judge=expect_judge,
                    ):
                        counts[filter_key] += 1
                if rec is not None:
                    for tg in rec.tags:
                        tag_counts[tg] = tag_counts.get(tg, 0) + 1

    return {
        "filter_counts": counts,
        "tag_counts": dict(sorted(tag_counts.items())),
        "latency_threshold_ms": threshold,
    }


def filter_pairwise_samples(
    samples_a: Sequence[ScoredSample],
    samples_b: Sequence[ScoredSample],
    *,
    metric: str,
    pairwise_filter: PairwiseTriageFilter = "all",
    tag: str | None = None,
    triage_map_a: Mapping[str, SampleTriageRecord] | None = None,
    triage_map_b: Mapping[str, SampleTriageRecord] | None = None,
) -> list[ScoredSample]:
    """Filter baseline samples aligned with candidate samples by pairwise disagreement."""
    map_b = {s.sample_id: s for s in samples_b}
    tmap_a = triage_map_a or {}
    tmap_b = triage_map_b or {}
    cleaned_tag = (tag or "").strip().lower()
    selected: list[ScoredSample] = []

    for sa in samples_a:
        sb = map_b.get(sa.sample_id)
        if sb is None:
            continue
        sa_scores = flatten_sample_scores(sa)
        sb_scores = flatten_sample_scores(sb)
        if metric not in sa_scores or metric not in sb_scores:
            continue
        va = sa_scores[metric]
        vb = sb_scores[metric]

        if pairwise_filter == "model_a_won" and not (va > vb):
            continue
        if pairwise_filter == "model_b_won" and not (vb > va):
            continue
        if pairwise_filter == "both_failed" and not (va < 1.0 and vb < 1.0):
            continue
        if pairwise_filter == "disagreements" and va == vb:
            continue

        if cleaned_tag:
            tags_a = tmap_a[sa.sample_id].tags if sa.sample_id in tmap_a else []
            tags_b = tmap_b[sa.sample_id].tags if sa.sample_id in tmap_b else []
            combined_tags = set(tags_a) | set(tags_b)
            if cleaned_tag == "any_tag":
                if not combined_tags:
                    continue
            elif cleaned_tag not in combined_tags:
                continue

        selected.append(sa)
    return selected
