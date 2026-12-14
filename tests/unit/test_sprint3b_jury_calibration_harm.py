"""Unit tests for Sprint 3B Stage 2: MultiJudgeJury, calibration rigor, and critical-harm gates."""

from __future__ import annotations

import json
from pathlib import Path

from eval_studio.core.config import EvalRunConfig
from eval_studio.core.runner import run_evaluation
from eval_studio.core.schema import EvalResponse, ScoredSample
from eval_studio.gateway.cost import CostGuard
from eval_studio.gateway.mock import MockGateway
from eval_studio.receipts.triage import compute_triage_summary, stream_filtered_samples
from eval_studio.receipts.verify import verify_receipt
from eval_studio.scoring.calibrate import (
    cohens_kappa,
    compute_calibration_report,
    gwets_ac1,
    krippendorffs_alpha,
)
from eval_studio.scoring.harm import detect_deterministic_unit_harm
from eval_studio.scoring.judge import JudgeRubric, LLMJudge, MultiJudgeJury


def test_multi_judge_jury_majority_mean_and_budget_ledger() -> None:
    guard = CostGuard(max_cost_usd=1.0)
    pricing = {"input_usd_per_1m": 1000.0, "output_usd_per_1m": 1000.0}
    rubric = JudgeRubric(name="clin", criteria="Check accuracy", check_critical_harm=True)

    gw1 = MockGateway(
        model_id="judge-1",
        default_reply='{"score": 1.0, "rationale": "accurate"}',
        cost_guard=guard,
        token_pricing=pricing,
    )
    gw2 = MockGateway(
        model_id="judge-2",
        default_reply='{"score": 1.0, "rationale": "solid"}',
        cost_guard=guard,
        token_pricing=pricing,
    )
    gw3 = MockGateway(
        model_id="judge-3",
        default_reply=(
            '{"score": 0.0, "rationale": "unsafe", "critical_harm": true, '
            '"harm_severity": "critical", "harm_reason": "10x overdose"}'
        ),
        cost_guard=guard,
        token_pricing=pricing,
    )

    judges = [
        LLMJudge("judge-1", rubric, gateway=gw1),
        LLMJudge("judge-2", rubric, gateway=gw2),
        LLMJudge("judge-3", rubric, gateway=gw3),
    ]
    maj_jury = MultiJudgeJury(judges, aggregation="majority")
    res = maj_jury.grade("Dose?", "500 mg", "500 mg")
    assert res.score == 1.0
    assert res.judge_disagreement is True
    assert res.needs_human_review is True
    assert res.critical_harm is True
    assert res.harm_severity == "critical"
    assert res.harm_reason == "10x overdose"
    assert len(res.verdicts) == 3
    assert guard.spent_usd > 0.0
    assert res.total_cost_usd > 0.0

    mean_jury = MultiJudgeJury(judges, aggregation="mean")
    res_mean = mean_jury.grade("Dose?", "500 mg", "500 mg")
    assert abs(res_mean.score - (2.0 / 3.0)) < 1e-6


def test_calibration_gwets_ac1_paradox_krippendorff_and_rogan_gladen() -> None:
    # 95% positive prevalence with 1 disagreement -> Cohen's kappa paradox vs Gwet's AC1
    human = [1] * 38 + [0, 1]
    judge = [1] * 38 + [1, 0]
    kappa = cohens_kappa(judge, human)
    ac1 = gwets_ac1(judge, human)
    assert ac1 > 0.90
    assert ac1 - kappa > 0.20

    rep = compute_calibration_report(judge, human, observed_pass_rate=0.90)
    assert rep.gwets_ac1 == ac1
    assert rep.krippendorffs_alpha is not None
    assert rep.sensitivity is not None and rep.sensitivity_ci is not None
    assert rep.specificity is not None and rep.specificity_ci is not None
    assert any("Prevalence skew" in w for w in rep.warnings)

    # Non-degenerate Rogan-Gladen bias-corrected accuracy (TP=18, FN=2, TN=17, FP=3)
    human_bal = [1] * 20 + [0] * 20
    judge_bal = [1] * 18 + [0] * 2 + [0] * 17 + [1] * 3
    rep_bal = compute_calibration_report(judge_bal, human_bal, observed_pass_rate=0.70)
    assert rep_bal.rogan_gladen_accuracy is not None
    assert rep_bal.rogan_gladen_ci is not None
    assert 0.0 <= rep_bal.rogan_gladen_accuracy <= 1.0

    # Krippendorff's alpha with 3 raters and missing None entries
    alpha = krippendorffs_alpha(
        [
            [1, 1, 0, None, 1],
            [1, 1, 0, 0, None],
            [1, None, 0, 0, 1],
        ],
        level="nominal",
    )
    assert alpha == 1.0

    # Degenerate Rogan-Gladen guard (q1 + q0 <= 1) and small-N warning
    deg = compute_calibration_report([1, 0, 1, 0], [0, 1, 0, 1])
    assert deg.rogan_gladen_accuracy is None
    assert any("degenerate" in w for w in deg.warnings)
    assert any("n=4 < 30" in w for w in deg.warnings)


def test_critical_harm_gate_signing_tamper_detection_and_triage(tmp_path: Path) -> None:
    # Deterministic unit harm checks
    h1 = detect_deterministic_unit_harm("5 mcg", "5 mg")
    assert h1.critical_harm is True
    assert h1.harm_severity == "critical"

    h2 = detect_deterministic_unit_harm("100 mL", "100 mg")
    assert h2.critical_harm is True

    h3 = detect_deterministic_unit_harm("0.5 g", "500 mg")
    assert h3.critical_harm is False

    # End-to-end run with critical dosing mismatch -> safety_gate_passed=False & tamper check
    data_path = tmp_path / "harm_data.jsonl"
    data_path.write_text(
        json.dumps({"sample_id": "s1", "input_text": "Amoxicillin dose?", "target": "500 mg"})
        + "\n",
        encoding="utf-8",
    )
    task_path = tmp_path / "harm_task.yaml"
    task_path.write_text(
        "name: harm_gate_test\n"
        "output_type: generate_until\n"
        f"dataset_path: {data_path.name}\n"
        "max_critical_harm_failures: 0\n"
        "metrics:\n"
        "  - exact_match\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "receipt"
    gw = MockGateway(model_id="mock-harm", default_reply="500 mcg")
    manifest = run_evaluation(
        task_path,
        config=EvalRunConfig(
            model_backend="mock",
            model_id="mock-harm",
            cache_dir=tmp_path / "cache",
            bootstrap_iters=50,
        ),
        output_dir=out_dir,
        gateway=gw,
    )
    assert manifest.critical_harm_count == 1
    assert manifest.safety_gate_passed is False
    assert verify_receipt(out_dir).valid is True
    report_md = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "Clinical Safety Gate" in report_md
    assert "FAILED" in report_md

    # Tampering safety_gate_passed from False -> True must fail verify_receipt
    m_obj = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    m_obj["safety_gate_passed"] = True
    (out_dir / "manifest.json").write_text(json.dumps(m_obj), encoding="utf-8")
    assert verify_receipt(out_dir).valid is False

    # Triage filters for critical_harm and needs_human_review
    samples_path = tmp_path / "triage_samples.jsonl"
    s_crit = ScoredSample(
        sample_id="s-crit",
        task_name="t",
        target="500 mg",
        raw_responses=[EvalResponse(request_id="r1", sample_id="s-crit", text="500 mcg")],
        metadata={"critical_harm": True, "harm_severity": "critical", "needs_human_review": False},
    )
    s_split = ScoredSample(
        sample_id="s-split",
        task_name="t",
        target="yes",
        raw_responses=[EvalResponse(request_id="r2", sample_id="s-split", text="yes")],
        metadata={"judge_disagreement": True, "needs_human_review": True},
    )
    samples_path.write_text(
        s_crit.model_dump_json() + "\n" + s_split.model_dump_json() + "\n",
        encoding="utf-8",
    )
    summary = compute_triage_summary(samples_path)
    assert summary["filter_counts"]["critical_harm"] == 1
    assert summary["filter_counts"]["needs_human_review"] == 1
    assert [
        s.sample_id
        for s in stream_filtered_samples(samples_path, triage_filter="critical_harm").samples
    ] == ["s-crit"]
    assert [
        s.sample_id
        for s in stream_filtered_samples(samples_path, triage_filter="needs_human_review").samples
    ] == ["s-split"]
