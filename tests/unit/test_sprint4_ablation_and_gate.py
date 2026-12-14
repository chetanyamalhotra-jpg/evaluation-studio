"""Tests for Sprint 4 Stage 2: harness ablation engine, CLI ablate/gate, and exports."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from eval_studio.cli.app import app
from eval_studio.core.gate import GatePolicy, evaluate_gate
from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.exports.html_report import build_standalone_html_report
from eval_studio.exports.tables import build_comparison_tables
from eval_studio.receipts.manifest import MetricSummary, ReceiptManifest, compute_manifest_digest
from eval_studio.stats.ablation import (
    AblationArmInput,
    build_harness_config,
    compute_harness_ablation,
)


def _write_receipt(
    receipt_dir: Path,
    *,
    run_id: str,
    model_id: str = "mock-model",
    scores: list[float],
    cost_usd: float = 0.10,
    latency_ms: float = 120.0,
    enable_thinking: bool = False,
    filter_preset: str = "none",
    reportable: bool = True,
    audit_flags: list[str] | None = None,
    critical_harm_count: int = 0,
    safety_gate_passed: bool = True,
) -> Path:
    receipt_dir.mkdir(parents=True, exist_ok=True)
    samples: list[ScoredSample] = []
    for idx, val in enumerate(scores, start=1):
        resp = EvalResponse(
            request_id=f"{run_id}-req-{idx}",
            sample_id=f"s{idx}",
            text="A" if val >= 0.5 else "B",
            usage=TokenUsage(
                prompt_tokens=20,
                completion_tokens=10,
                cost_usd=cost_usd / len(scores),
            ),
            latency_ms=latency_ms,
        )
        samples.append(
            ScoredSample(
                sample_id=f"s{idx}",
                task_name="clinical_test",
                doc_hash=f"dh-{idx}",
                prompt_hash=f"ph-{idx}",
                target_hash=f"th-{idx}",
                input_text=f"Question {idx}",
                target="A",
                raw_responses=[resp],
                filtered_responses={"default": [resp.text]},
                metrics={"default": {"exact_match": val}},
            )
        )
    samples_jsonl = "\n".join(s.model_dump_json() for s in samples) + "\n"
    samples_bytes = samples_jsonl.encode("utf-8")
    (receipt_dir / "samples.jsonl").write_bytes(samples_bytes)
    samples_sha = hashlib.sha256(samples_bytes).hexdigest()

    mean_score = sum(scores) / len(scores)
    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc="2026-12-14T00:00:00+00:00",
        backend="mock",
        model_id=model_id,
        task_name="clinical_test",
        task_sha256="a" * 64,
        samples_sha256=samples_sha,
        total_prompt_tokens=20 * len(scores),
        total_completion_tokens=10 * len(scores),
        total_cost_usd=cost_usd,
        metrics={
            "exact_match": MetricSummary(
                value=mean_score,
                stderr=0.05,
                n_samples=len(scores),
                bootstrap_iters=100,
                unresolved=False,
            )
        },
        reportable=reportable,
        audit_flags=list(audit_flags or []),
        critical_harm_count=critical_harm_count,
        safety_gate_passed=safety_gate_passed,
        harness_config=build_harness_config(
            model_id=model_id,
            enable_thinking=enable_thinking,
            filter_preset=filter_preset,
        ),
    )
    digest = compute_manifest_digest(manifest)
    signed = manifest.model_copy(update={"manifest_sha256": digest})
    manifest_text = signed.model_dump_json(indent=2)
    (receipt_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    (receipt_dir / "receipt.json").write_text(manifest_text, encoding="utf-8")
    return receipt_dir


def _load_arm(receipt_dir: Path) -> AblationArmInput:
    manifest = ReceiptManifest.model_validate_json(
        (receipt_dir / "manifest.json").read_text(encoding="utf-8")
    )
    samples = [
        ScoredSample.model_validate_json(line)
        for line in (receipt_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return AblationArmInput(receipt_id=receipt_dir.name, manifest=manifest, samples=samples)


def test_compute_harness_ablation_locked_and_mixed_model(tmp_path: Path) -> None:
    base_dir = _write_receipt(
        tmp_path / "arm_base",
        run_id="r-base",
        model_id="deepseek-flash",
        scores=[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        cost_usd=0.20,
        enable_thinking=False,
        filter_preset="none",
    )
    cand_dir = _write_receipt(
        tmp_path / "arm_think",
        run_id="r-think",
        model_id="deepseek-flash",
        scores=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        cost_usd=0.40,
        enable_thinking=True,
        filter_preset="clinical_normalize",
    )
    res = compute_harness_ablation([_load_arm(base_dir), _load_arm(cand_dir)])
    assert res.model_locked is True
    assert res.warnings == []
    assert set(res.varying_factors) == {"enable_thinking", "filter_preset"}
    cand_row = res.rows[1]
    assert cand_row.delta_vs_baseline is not None and cand_row.delta_vs_baseline > 0.4
    assert cand_row.cost_delta_usd is not None and abs(cand_row.cost_delta_usd - 0.20) < 1e-6
    assert cand_row.score_delta_per_dollar is not None and cand_row.score_delta_per_dollar > 0

    other_dir = _write_receipt(
        tmp_path / "arm_other_model",
        run_id="r-other",
        model_id="glm5.3-flash",
        scores=[1.0] * 8,
        enable_thinking=True,
    )
    mixed = compute_harness_ablation([_load_arm(base_dir), _load_arm(other_dir)])
    assert mixed.model_locked is False
    assert any("mixed_model_confounder" in w for w in mixed.warnings)


def test_cli_ablate_with_mock_gateway(tmp_path: Path) -> None:
    task_file = tmp_path / "ablate_task.yaml"
    data_file = tmp_path / "ablate_data.jsonl"
    rows = [
        {"sample_id": f"q{i}", "input_text": f"Q{i}", "target": "mock-response"}
        for i in range(4)
    ]
    data_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    task_file.write_text(
        f"name: ablate_smoke\n"
        f"dataset_path: {data_file.name}\n"
        f"output_type: generate_until\n"
        f"metrics: [exact_match]\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "ablation_out"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "ablate",
            "--task",
            str(task_file),
            "--output",
            str(out_dir),
            "--model",
            "mock",
            "--filters",
            "none,clinical_normalize",
            "--max-cost-usd",
            "2.0",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "arm_01" / "manifest.json").is_file()
    assert (out_dir / "arm_02" / "manifest.json").is_file()


def test_evaluate_gate_all_five_checks_and_cli_outputs(tmp_path: Path) -> None:
    base_dir = _write_receipt(
        tmp_path / "baseline",
        run_id="base",
        scores=[1.0] * 10,
        cost_usd=0.50,
        latency_ms=100.0,
    )
    good_cand = _write_receipt(
        tmp_path / "cand_good",
        run_id="good",
        scores=[1.0] * 10,
        cost_usd=0.50,
        latency_ms=100.0,
    )
    ok_rep = evaluate_gate(good_cand, baseline_dir=base_dir)
    assert ok_rep.passed is True
    assert ok_rep.exit_code == 0

    # Missing dir -> exit 2
    missing_rep = evaluate_gate(tmp_path / "does_not_exist")
    assert missing_rep.exit_code == 2

    # Tampered manifest -> exit 1
    tampered = _write_receipt(tmp_path / "tampered", run_id="tamp", scores=[1.0] * 10)
    raw_m = json.loads((tampered / "manifest.json").read_text(encoding="utf-8"))
    raw_m["total_cost_usd"] = 999.0
    (tampered / "manifest.json").write_text(json.dumps(raw_m), encoding="utf-8")
    tamp_rep = evaluate_gate(tampered)
    assert tamp_rep.exit_code == 1
    assert any(c.name == "cryptographic_integrity" and not c.passed for c in tamp_rep.checks)

    # Selection-biased metric rerun -> exit 1 unless allow_unreportable=True
    biased = _write_receipt(
        tmp_path / "biased",
        run_id="bias",
        scores=[1.0] * 10,
        reportable=False,
        audit_flags=["selection_biased_metric_rerun"],
    )
    assert evaluate_gate(biased).exit_code == 1
    assert evaluate_gate(biased, policy=GatePolicy(allow_unreportable=True)).exit_code == 0

    # Critical harm -> exit 1
    harm = _write_receipt(
        tmp_path / "harm",
        run_id="harm",
        scores=[1.0] * 10,
        critical_harm_count=1,
        safety_gate_passed=False,
    )
    assert evaluate_gate(harm).exit_code == 1

    # Cost / latency breach -> exit 1
    slow_exp = _write_receipt(
        tmp_path / "slow",
        run_id="slow",
        scores=[1.0] * 10,
        cost_usd=5.0,
        latency_ms=1200.0,
    )
    assert evaluate_gate(slow_exp, policy=GatePolicy(max_cost_usd=1.0)).exit_code == 1
    assert evaluate_gate(slow_exp, policy=GatePolicy(max_p95_latency_ms=500.0)).exit_code == 1

    # Statistically significant regression -> exit 1
    bad_cand = _write_receipt(
        tmp_path / "bad_cand",
        run_id="bad",
        scores=[0.0] * 10,
    )
    reg_rep = evaluate_gate(bad_cand, baseline_dir=base_dir)
    assert reg_rep.exit_code == 1
    assert any(c.name == "score_and_regression" and not c.passed for c in reg_rep.checks)

    # Noise-floor fluctuation (10/10 vs 9/10) -> exit 0 when stat-sig required
    tiny_cand = _write_receipt(
        tmp_path / "tiny_cand",
        run_id="tiny",
        scores=[1.0] * 9 + [0.0],
    )
    tiny_rep = evaluate_gate(tiny_cand, baseline_dir=base_dir)
    assert tiny_rep.exit_code == 0

    # CLI --json and --junit-xml
    junit_path = tmp_path / "gate.xml"
    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "gate",
            "--candidate",
            str(good_cand),
            "--baseline",
            str(base_dir),
            "--json",
            "--junit-xml",
            str(junit_path),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    parsed_json: dict[str, Any] = json.loads(cli_res.stdout)
    assert parsed_json["passed"] is True
    assert junit_path.is_file()
    ET.fromstring(junit_path.read_text(encoding="utf-8"))

    # Exports integration
    tbl = build_comparison_tables(
        [base_dir, good_cand],
        ablation_mode=True,
        gate_report=ok_rep,
    )
    assert "Harness Ablation Factors" in tbl.markdown
    assert "CI Regression Gate Verdict" in tbl.markdown
    html = build_standalone_html_report(
        [base_dir, good_cand],
        ablation_mode=True,
        gate_report=ok_rep,
    )
    assert "Harness Ablation Matrix" in html
    assert "CI Regression Gate Verdict" in html
