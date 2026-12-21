"""Permanent adversarial clinical, calibration, Pareto, and export integrity tests."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eval_studio.cache.triage_store import TriageStore
from eval_studio.core.schema import EvalResponse, Sample, ScoredSample
from eval_studio.exports.html_report import build_standalone_html_report
from eval_studio.receipts.manifest import MetricSummary, ReceiptManifest, compute_manifest_digest
from eval_studio.scoring.calibrate import compute_calibration_report
from eval_studio.scoring.metrics import clinical_normalized_match, exact_match
from eval_studio.stats.subgroups import compute_pareto_frontier
from eval_studio.tasks.health import analyze_samples_health


@dataclass
class _Bundle:
    receipt_id: str
    manifest: ReceiptManifest
    samples: list[ScoredSample]


def test_clinical_si_unit_and_lethal_dosage_traps() -> None:
    """Equivalent SI units rescue while 1000x lethal dose errors and incompatible units stay 0."""
    assert clinical_normalized_match("500 mg", "0.5 g") == 1.0
    assert exact_match("500 mg", "0.5 g") == 0.0
    assert clinical_normalized_match("1500 mL", "1.5 L") == 1.0
    assert clinical_normalized_match("10 mcg", "10 mg") == 0.0
    assert clinical_normalized_match("5.5 mg/dL", "5.5 mmol/L") == 0.0
    assert clinical_normalized_match("anemia", "iron deficiency anemia") == 0.0


def test_calibration_edge_cases_paradox_degenerate_and_small_n() -> None:
    """Stress-test 100% agreement paradox, degenerate judge, and small-n Wilson bounds."""
    # 1. High-prevalence 100% agreement paradox
    rep_paradox = compute_calibration_report([1] * 6, [1] * 6, observed_pass_rate=1.0)
    assert rep_paradox.gwets_ac1 == 1.0
    assert rep_paradox.raw_agreement == 1.0

    # 2. Degenerate judge (sens + spec <= 1.0)
    rep_degen = compute_calibration_report(
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 1, 1],
        observed_pass_rate=0.5,
    )
    assert rep_degen.rogan_gladen_accuracy is None
    assert rep_degen.warnings
    for val in (
        rep_degen.gwets_ac1,
        rep_degen.cohens_kappa,
        rep_degen.sensitivity,
        rep_degen.specificity,
    ):
        if val is not None:
            assert math.isfinite(val)

    # 3. Small-sample boundary (n = 3)
    rep_small = compute_calibration_report([1, 1, 0], [1, 0, 0], observed_pass_rate=2 / 3)
    assert rep_small.warnings
    for ci in (rep_small.sensitivity_ci, rep_small.specificity_ci, rep_small.rogan_gladen_ci):
        if ci is not None:
            assert 0.0 <= ci[0] <= ci[1] <= 1.0


def test_pareto_non_dominance_of_selection_biased_receipts() -> None:
    """A reportable=False selection-biased receipt must never dominate reportable runs."""
    def _mk(rid: str, score: float, cost: float, reportable: bool, flags: list[str]) -> _Bundle:
        s = ScoredSample(
            sample_id="s1",
            task_name="t1",
            input_text="q",
            target="a",
            raw_responses=[EvalResponse(request_id=rid, sample_id="s1", text="a", latency_ms=20.0)],
            filtered_responses={"default": ["a"]},
            metrics={"default": {"exact_match": score}},
        )
        m = ReceiptManifest(
            run_id=rid,
            created_at_utc="2026-12-20T00:00:00+00:00",
            backend="mock",
            model_id=rid,
            task_name="t1",
            task_sha256="a" * 64,
            samples_sha256="b" * 64,
            total_cost_usd=cost,
            metrics={"exact_match": MetricSummary(value=score, n_samples=1)},
            reportable=reportable,
            audit_flags=flags,
        )
        return _Bundle(receipt_id=rid, manifest=m, samples=[s])

    bundles: list[Any] = [
        _mk("clean_good", 0.9, 0.05, True, []),
        _mk("tainted_cheap", 0.95, 0.001, False, ["selection_biased_metric_rerun"]),
    ]
    res = compute_pareto_frontier(bundles, "exact_match")
    clean_pt = next(p for p in res.cost_frontier if p.receipt_id == "clean_good")
    assert clean_pt.pareto_optimal is True
    assert "tainted_cheap" not in clean_pt.dominated_by


def test_html_report_escapes_xss_and_has_zero_external_urls(tmp_path: Path) -> None:
    """Standalone HTML report must neutralize XSS payloads and contain zero http(s):// links."""
    rdir = tmp_path / "r_xss"
    rdir.mkdir(parents=True, exist_ok=True)
    sample = ScoredSample(
        sample_id="s-xss",
        task_name="xss_test",
        input_text="<script>alert(1)</script> Prompt",
        target="500 mg",
        raw_responses=[EvalResponse(request_id="req-1", sample_id="s-xss", text="500 mg")],
        filtered_responses={"default": ["500 mg"]},
        metrics={"default": {"exact_match": 1.0}},
    )
    s_bytes = (sample.model_dump_json() + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(s_bytes)
    manifest = ReceiptManifest(
        run_id="r_xss",
        created_at_utc="2026-12-20T00:00:00+00:00",
        backend="mock",
        model_id="mock-det",
        task_name="xss_test",
        task_sha256="a" * 64,
        samples_sha256=hashlib.sha256(s_bytes).hexdigest(),
        metrics={"exact_match": MetricSummary(value=1.0, n_samples=1)},
    )
    manifest.manifest_sha256 = compute_manifest_digest(manifest)
    (rdir / "manifest.json").write_text(json.dumps(manifest.model_dump()), encoding="utf-8")

    html_out = build_standalone_html_report([rdir])
    assert "<script>alert(1)</script>" not in html_out
    assert "http://" not in html_out and "https://" not in html_out


def test_targeted_split_calibration_caution_and_balanced_negative(tmp_path: Path) -> None:
    """Emit targeted-split Rogan-Gladen caution when graded items are skewed toward splits."""
    rdir = tmp_path / "r_split_bias"
    rdir.mkdir(parents=True, exist_ok=True)
    # 20 total samples; 5 are judge splits (25% overall split rate)
    samples = []
    for i in range(20):
        is_split = i < 5
        samples.append(
            ScoredSample(
                sample_id=f"s-{i}",
                task_name="t_bias",
                input_text=f"Q{i}",
                target="A",
                raw_responses=[EvalResponse(request_id=f"r-{i}", sample_id=f"s-{i}", text="A")],
                filtered_responses={"default": ["A"]},
                metrics={"default": {"exact_match": 1.0, "llm_judge": 1.0 if i % 2 == 0 else 0.0}},
                metadata={"needs_human_review": is_split},
            )
        )
    s_bytes = ("\n".join(s.model_dump_json() for s in samples) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(s_bytes)
    manifest = ReceiptManifest(
        run_id="r_split_bias",
        created_at_utc="2026-12-20T00:00:00+00:00",
        backend="mock",
        model_id="mock-det",
        task_name="t_bias",
        task_sha256="a" * 64,
        samples_sha256=hashlib.sha256(s_bytes).hexdigest(),
        metrics={"exact_match": MetricSummary(value=1.0, n_samples=20)},
    )
    manifest.manifest_sha256 = compute_manifest_digest(manifest)
    (rdir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")

    # 1. Skewed grading: grade all 5 splits + 1 non-split (83.3% split rate vs 25% overall)
    store = TriageStore(tmp_path / "cache_skew")
    for i in range(6):
        store.set_clinician_review(
            "r_split_bias",
            f"s-{i}",
            human_verdict="pass" if i % 2 == 0 else "fail",
        )
    skew_summary = store.get_receipt_calibration_summary("r_split_bias", samples, manifest)
    assert any("Targeted-split calibration bias" in w for w in skew_summary.warnings)
    assert any("stratified_sample" in w for w in skew_summary.warnings)

    # 2. Balanced grading: grade 1 split + 5 non-splits (16.7% vs 25% overall) -> no bias warning
    store_bal = TriageStore(tmp_path / "cache_bal")
    for i in (0, 10, 11, 12, 13, 14):
        store_bal.set_clinician_review(
            "r_split_bias",
            f"s-{i}",
            human_verdict="pass" if i % 2 == 0 else "fail",
        )
    bal_summary = store_bal.get_receipt_calibration_summary("r_split_bias", samples, manifest)
    assert not any("Targeted-split calibration bias" in w for w in bal_summary.warnings)


def test_health_max_tokens_single_outlier_warning_and_short_negative() -> None:
    """Emit outlier warning when max_tokens > 3000 even if P95 <= 3000."""
    short_samples = [
        Sample(sample_id=f"s-{i}", input_text="Short clinical question?", target="500 mg")
        for i in range(30)
    ]
    clean_rep = analyze_samples_health(short_samples)
    assert clean_rep.context_limit_warning is False
    assert not any("outlier prompt(s)" in w for w in clean_rep.warnings)

    long_prompt = " ".join(["Patient presents with acute dyspnea."] * 450)  # > 3000 est. tokens
    mixed_samples = [Sample(sample_id="s-0", input_text=long_prompt, target="500 mg")] + [
        Sample(sample_id=f"s-{i}", input_text="Short clinical question?", target="500 mg")
        for i in range(1, 30)
    ]
    outlier_rep = analyze_samples_health(mixed_samples)
    assert outlier_rep.context_limit_warning is False
    assert outlier_rep.prompt_length_stats.p95_tokens <= 3000
    assert outlier_rep.prompt_length_stats.max_tokens > 3000
    assert any("1 outlier prompt(s) exceed 3000 est. tokens" in w for w in outlier_rep.warnings)
