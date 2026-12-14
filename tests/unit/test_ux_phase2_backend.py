"""Unit tests for UX Phase 2 Stage 1: secrets, subgroups/Pareto, diffs, and exports."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

from eval_studio.cache.triage_store import TriageStore
from eval_studio.core.schema import EvalResponse, ScoredSample
from eval_studio.exports.bundle import build_reproducibility_bundle
from eval_studio.exports.html_report import build_standalone_html_report
from eval_studio.exports.tables import build_comparison_tables
from eval_studio.gateway.secrets import contains_secret
from eval_studio.receipts.manifest import (
    MetricSummary,
    ReceiptManifest,
    compute_manifest_digest,
)
from eval_studio.stats.ablation import build_harness_config, compute_prompt_rubric_diff
from eval_studio.stats.subgroups import (
    SubgroupReceiptInput,
    compute_pareto_frontier,
    compute_subgroup_matrix,
)


def _make_sample(
    sample_id: str,
    *,
    score: float,
    category: str | None = None,
    latency_ms: float = 40.0,
    critical_harm: bool = False,
    judge_score: float | None = None,
) -> ScoredSample:
    meta: dict[str, object] = {}
    if category is not None:
        meta["category"] = category
    if critical_harm:
        meta["critical_harm"] = True
    scores: dict[str, float] = {"exact_match": score}
    if judge_score is not None:
        scores["llm_judge"] = judge_score
    return ScoredSample(
        sample_id=sample_id,
        task_name="clin_subgroups",
        input_text=f"Question for {sample_id}",
        target="ans",
        raw_responses=[
            EvalResponse(
                request_id=f"r-{sample_id}",
                sample_id=sample_id,
                text="ans",
                latency_ms=latency_ms,
            )
        ],
        filtered_responses={"default": ["ans"]},
        metrics={"default": scores},
        metadata=meta,
    )


def _write_receipt(
    rdir: Path,
    *,
    run_id: str,
    model_id: str,
    samples: list[ScoredSample],
    cost_usd: float,
    reportable: bool = True,
    harness_config: dict[str, object] | None = None,
) -> ReceiptManifest:
    rdir.mkdir(parents=True, exist_ok=True)
    lines = [s.model_dump_json() for s in samples]
    samples_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(samples_bytes)
    samples_sha = hashlib.sha256(samples_bytes).hexdigest()

    mean_em = sum(s.metrics["default"]["exact_match"] for s in samples) / max(1, len(samples))
    crit_count = sum(1 for s in samples if s.metadata.get("critical_harm"))
    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc="2026-12-14T10:00:00+00:00",
        backend="mock",
        model_id=model_id,
        task_name="clin_subgroups",
        task_sha256="a" * 64,
        samples_sha256=samples_sha,
        total_cost_usd=cost_usd,
        metrics={
            "exact_match": MetricSummary(
                value=mean_em,
                stderr=0.05,
                n_samples=len(samples),
                bootstrap_iters=100,
                unresolved=False,
            )
        },
        reportable=reportable,
        audit_flags=[] if reportable else ["selection_biased_metric_rerun"],
        critical_harm_count=crit_count,
        safety_gate_passed=(crit_count == 0),
        harness_config=harness_config,
    )
    digest = compute_manifest_digest(manifest)
    manifest = manifest.model_copy(update={"manifest_sha256": digest})
    (rdir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (rdir / "report.md").write_text("# Report\n", encoding="utf-8")
    return manifest


def test_secrets_sk_word_boundary_no_false_positive() -> None:
    assert contains_secret("def test_task_health_and_inspect_columns():") is False
    assert contains_secret("test_task_health_and_clinician_calibration") is False
    assert contains_secret("sk_" + "live_abc1234567890xyz") is True
    assert contains_secret("sk-" + "proj-abc1234567890xyz") is True
    assert contains_secret("Authorization: Bearer " + "sk-" + "live-abc123456789") is True


def test_subgroup_matrix_and_pareto_frontier_integrity(tmp_path: Path) -> None:
    s_base = [
        _make_sample("s1", score=1.0, category="cardiology", latency_ms=50.0),
        _make_sample("s2", score=0.0, category="cardiology", latency_ms=50.0, critical_harm=True),
        _make_sample("s3", score=0.0, category="pharmacology", latency_ms=50.0),
    ]
    s_cand = [
        _make_sample("s1", score=1.0, category="cardiology", latency_ms=30.0),
        _make_sample("s2", score=1.0, category="cardiology", latency_ms=30.0),
        _make_sample("s3", score=1.0, category="pharmacology", latency_ms=30.0),
    ]
    s_tainted = [
        _make_sample("s1", score=1.0, category="cardiology", latency_ms=10.0),
        _make_sample("s2", score=1.0, category="cardiology", latency_ms=10.0),
        _make_sample("s3", score=1.0, category="pharmacology", latency_ms=10.0),
    ]

    m_base = _write_receipt(
        tmp_path / "r_base", run_id="r_base", model_id="m-base", samples=s_base, cost_usd=0.05
    )
    m_cand = _write_receipt(
        tmp_path / "r_cand", run_id="r_cand", model_id="m-cand", samples=s_cand, cost_usd=0.02
    )
    m_taint = _write_receipt(
        tmp_path / "r_taint",
        run_id="r_taint",
        model_id="m-taint",
        samples=s_tainted,
        cost_usd=0.001,
        reportable=False,
    )

    bundles = [
        SubgroupReceiptInput("r_base", m_base, s_base),
        SubgroupReceiptInput("r_cand", m_cand, s_cand),
        SubgroupReceiptInput("r_taint", m_taint, s_tainted),
    ]

    sg = compute_subgroup_matrix(bundles, "exact_match", baseline_id="r_base", seed=42)
    assert sg.detected_field == "category"
    assert sg.categories == ["cardiology", "pharmacology"]
    assert sg.rows[0].cells["cardiology"].critical_harm_count == 1
    assert sg.rows[1].cells["cardiology"].delta_vs_baseline == 0.5
    assert sg.rows[1].cells["pharmacology"].score == 1.0

    # Graceful empty fallback when samples have no category metadata
    no_cat = [SubgroupReceiptInput("r_none", m_base, [_make_sample("x1", score=1.0)])]
    sg_empty = compute_subgroup_matrix(no_cat, "exact_match")
    assert sg_empty.detected_field is None
    assert sg_empty.categories == []

    # m_cand (score 1.0, cost 0.02, lat 30) strictly dominates m_base (0.33, 0.05, 50)
    # m_taint is non-reportable and must NEVER dominate m_cand (reportable=True)
    pf = compute_pareto_frontier(bundles, "exact_match")
    cost_by_id = {p.receipt_id: p for p in pf.cost_frontier}
    assert cost_by_id["r_cand"].pareto_optimal is True
    assert cost_by_id["r_base"].pareto_optimal is False
    assert "r_cand" in cost_by_id["r_base"].dominated_by
    assert "r_taint" not in cost_by_id["r_cand"].dominated_by


def test_prompt_rubric_diff_snapshot_and_legacy_fallback(tmp_path: Path) -> None:
    cfg_a = build_harness_config(
        model_id="m1",
        system_prompt="Line 1\nLine 2",
        prompt_template="Question: {{input_text}}",
        judge_rubric="Grade strictly.",
    )
    fake_secret = "sk-" + "secretkey1234567890"
    cfg_b = build_harness_config(
        model_id="m1",
        system_prompt=f"Line 1\nLine 2\nCheck Bearer {fake_secret}",
        prompt_template="Clinical Q: {{input_text}}",
        judge_rubric="Grade strictly.",
    )
    m_a = _write_receipt(
        tmp_path / "a",
        run_id="a",
        model_id="m1",
        samples=[_make_sample("1", score=1.0)],
        cost_usd=0.0,
        harness_config=cfg_a,
    )
    m_b = _write_receipt(
        tmp_path / "b",
        run_id="b",
        model_id="m1",
        samples=[_make_sample("1", score=1.0)],
        cost_usd=0.0,
        harness_config=cfg_b,
    )

    diff = compute_prompt_rubric_diff(m_a, m_b, baseline_id="a", candidate_id="b")
    assert diff.has_changes is True
    sys_field = next(f for f in diff.fields if f.field == "system_prompt")
    assert sys_field.changed is True
    assert any(
        line.kind == "added" and "[REDACTED_SECRET]" in line.text
        for line in sys_field.lines
    )
    assert not any(fake_secret in line.text for line in sys_field.lines)

    # Legacy hash-only fallback
    m_leg_a = _write_receipt(
        tmp_path / "la",
        run_id="la",
        model_id="m1",
        samples=[_make_sample("1", score=1.0)],
        cost_usd=0.0,
        harness_config={"model_id": "m1", "system_prompt_hash": "1111"},
    )
    m_leg_b = _write_receipt(
        tmp_path / "lb",
        run_id="lb",
        model_id="m1",
        samples=[_make_sample("1", score=1.0)],
        cost_usd=0.0,
        harness_config={"model_id": "m1", "system_prompt_hash": "2222"},
    )
    leg_diff = compute_prompt_rubric_diff(m_leg_a, m_leg_b)
    leg_sys = next(f for f in leg_diff.fields if f.field == "system_prompt")
    assert leg_sys.changed is True
    assert leg_sys.hash_only_changed is True
    assert leg_sys.lines == []


def test_rogan_gladen_calibration_propagates_to_exports(tmp_path: Path) -> None:
    samples = [
        _make_sample("s1", score=1.0, category="cardiology", judge_score=1.0),
        _make_sample("s2", score=1.0, category="cardiology", judge_score=1.0),
        _make_sample("s3", score=0.0, category="pharmacology", judge_score=0.0),
        _make_sample("s4", score=0.0, category="pharmacology", judge_score=0.0),
    ]
    rdir = tmp_path / "r_cal"
    _write_receipt(rdir, run_id="r_cal", model_id="m_cal", samples=samples, cost_usd=0.01)

    store = TriageStore(tmp_path / "cache")
    store.set_clinician_review("r_cal", "s1", human_verdict="pass")
    store.set_clinician_review("r_cal", "s2", human_verdict="pass")
    store.set_clinician_review("r_cal", "s3", human_verdict="fail")
    store.set_clinician_review(
        "r_cal",
        "s4",
        human_verdict="critical_harm",
        human_note="<script>alert(1)</script>",
    )

    tbl = build_comparison_tables([rdir], triage_store=store)
    assert "Bias-Corr. Acc (AC1)" in tbl.markdown
    assert r"Bias-Corr. Acc (AC1)" in tbl.latex
    assert r"\multicolumn{11}" in tbl.latex

    html_out = build_standalone_html_report([rdir], triage_store=store)
    assert "Clinician Calibration" in html_out
    assert "Subgroup Breakdown Heatmap" in html_out
    assert "http://" not in html_out and "https://" not in html_out

    zip_bytes = build_reproducibility_bundle([rdir], triage_store=store)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = set(zf.namelist())
        assert "triage/clinician_reviews.json" in names
        assert "triage/calibration_summary.json" in names
        assert "BUNDLE_SHA256SUMS.txt" in names
        cal_data = json.loads(zf.read("triage/calibration_summary.json").decode("utf-8"))
        assert cal_data[0]["n_graded"] == 4
        assert cal_data[0]["human_critical_harm_count"] == 1
