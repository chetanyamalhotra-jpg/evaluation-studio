"""Unit tests for full reproduce_command provenance and offline score metric_diff."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_studio.cli.app import app
from eval_studio.core.config import EvalRunConfig, RuntimeLimits
from eval_studio.core.runner import rescore_receipt, run_evaluation
from eval_studio.core.schema import EvalRequest, EvalResponse, TokenUsage
from eval_studio.gateway.base import InferenceGateway
from eval_studio.receipts.manifest import build_reproduce_command
from eval_studio.receipts.verify import verify_receipt
from eval_studio.scoring.judge import JudgeRubric, LLMJudge


class _FixedResponseGateway(InferenceGateway):
    """Deterministic gateway returning fixed text keyed by sample_id."""

    backend_name = "mock"

    def __init__(self, model_id: str, responses: dict[str, str]) -> None:
        self.model_id = model_id
        self._responses = responses

    def generate_until(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return [
            EvalResponse(
                request_id=req.request_id,
                sample_id=req.sample_id,
                model_id=self.model_id,
                backend=self.backend_name,
                text=self._responses.get(req.sample_id, "unknown"),
                usage=TokenUsage(input_tokens=10, output_tokens=5, estimated_cost_usd=0.0),
            )
            for req in requests
        ]

    def loglikelihood(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def loglikelihood_rolling(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def chat(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return self.generate_until(requests)


class _FakeJudgeGateway(InferenceGateway):
    backend_name = "mock"
    model_id = "judge-test-model"
    base_url = "https://judge.example.invalid/v1"

    def generate_until(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return [
            EvalResponse(
                request_id=req.request_id,
                sample_id=req.sample_id,
                model_id=self.model_id,
                backend=self.backend_name,
                text='{"score": 1.0, "rationale": "Clinical match"}',
                usage=TokenUsage(input_tokens=10, output_tokens=5, estimated_cost_usd=0.0),
            )
            for req in requests
        ]

    def loglikelihood(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def loglikelihood_rolling(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def chat(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return self.generate_until(requests)


def _write_clinical_task(tmp_path: Path, *, include_judge: bool = True) -> Path:
    data_path = tmp_path / "clinical.jsonl"
    rows = [
        {"id": "c1", "question": "Cause of scurvy?", "answer": "Vitamin C"},
        {"id": "c2", "question": "Normal resting heart rate?", "answer": "60-100 bpm"},
    ]
    data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    metrics = ["exact_match", "llm_judge"] if include_judge else ["exact_match"]
    task_path = tmp_path / "clinical_task.yaml"
    task_path.write_text(
        "\n".join(
            [
                "name: clinical_repro_test",
                f"dataset_path: {data_path.as_posix()}",
                "output_type: generate_until",
                'doc_to_text: "{{ question }}"',
                'doc_to_target: "{{ answer }}"',
                "metrics:",
                *[f"  - {m}" for m in metrics],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return task_path


def test_build_reproduce_command_includes_all_flags_and_redacts_secrets() -> None:
    cmd = build_reproduce_command(
        task_path="tasks/med.yaml",
        model_backend="http-byok",
        output_dir="receipts/r1",
        trust_remote_code=True,
        plugins=["my_plugin"],
        max_cost_usd=2.5,
        model_id="deepseek-flash",
        base_url="https://api.deepseek.com?api-subscription-key=supersecrettoken123",
        judge_model="gpt-judge",
        judge_base_url="https://judge.example/v1",
        fallback_judge_model="fallback-judge",
        concurrency=4,
        repeats=3,
        reasoning_effort="high",
        enable_thinking=True,
        think_end_token="</think>",
        filters=["clinical_normalize"],
    )
    for expected in [
        "--task tasks/med.yaml",
        "--model http-byok",
        "--model-id deepseek-flash",
        "--judge-model gpt-judge",
        "--judge-base-url https://judge.example/v1",
        "--fallback-judge-model fallback-judge",
        "--concurrency 4",
        "--max-cost-usd 2.5",
        "--repeats 3",
        "--reasoning-effort high",
        "--enable-thinking",
        "--think-end-token",
        "--filter clinical_normalize",
        "--trust-remote-code",
        "--plugins my_plugin",
    ]:
        assert expected in cmd
    assert "supersecrettoken123" not in cmd

    cmd_with_sk = build_reproduce_command(
        task_path="tasks/med.yaml",
        model_backend="http-byok",
        output_dir="receipts/r1",
        model_id="sk-1234567890abcdefghijklmnop",
    )
    assert "sk-1234567890abcdefghijklmnop" not in cmd_with_sk


def test_run_evaluation_records_reproduce_command_and_offline_score_metric_diff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    task_path = _write_clinical_task(tmp_path, include_judge=True)

    target_gw = _FixedResponseGateway(
        "deepseek-flash",
        {
            "c1": "<think>thinking</think>Vitamin C.",
            "c2": "<think>thinking</think>60–100 bpm",
        },
    )
    fallback = _FakeJudgeGateway()
    fallback.model_id = "fallback-judge-1"
    judge = LLMJudge(
        gateway=_FakeJudgeGateway(),
        rubric=JudgeRubric(
            name="clinical_accuracy",
            criteria="Score 1.0 if clinically accurate else 0.0",
        ),
        judge_model_id="judge-test-model",
        fallback_judge=fallback,
    )
    cfg = EvalRunConfig(
        model_backend="mock",
        model_id="deepseek-flash",
        tasks=[str(task_path)],
        concurrency=2,
        repeats=2,
        reasoning_effort="medium",
        enable_thinking=True,
        think_end_token="</think>",
        limits=RuntimeLimits(max_cost_usd=5.0),
    )
    src_dir = tmp_path / "src_receipt"
    manifest = run_evaluation(
        task_path,
        config=cfg,
        output_dir=src_dir,
        base_url="https://api.deepseek.com",
        gateway=target_gw,
        judge=judge,
    )

    assert "--model-id deepseek-flash" in manifest.reproduce_command
    assert "--base-url https://api.deepseek.com" in manifest.reproduce_command
    assert "--judge-model judge-test-model" in manifest.reproduce_command
    assert "--judge-base-url https://judge.example.invalid/v1" in manifest.reproduce_command
    assert "--fallback-judge-model fallback-judge-1" in manifest.reproduce_command
    assert "--concurrency 2" in manifest.reproduce_command
    assert "--repeats 2" in manifest.reproduce_command
    assert "--reasoning-effort medium" in manifest.reproduce_command
    assert "--enable-thinking" in manifest.reproduce_command
    assert "llm_judge" in manifest.metrics
    assert manifest.metrics["exact_match"].value == pytest.approx(0.0)
    report_md = (src_dir / "report.md").read_text(encoding="utf-8")
    assert manifest.reproduce_command in report_md

    # Offline re-score WITHOUT judge and WITH clinical_normalize filter.
    rescored_dir = tmp_path / "rescored_receipt"
    rescored = rescore_receipt(
        src_dir,
        output_dir=rescored_dir,
        task_path=task_path,
        judge=None,
        filter_names=["clinical_normalize"],
    )
    assert rescored.metric_diff is not None
    assert "llm_judge" in rescored.metric_diff.omitted
    assert "exact_match" in rescored.metric_diff.retained
    assert "clinical_normalized_match" in rescored.metric_diff.added
    assert rescored.metrics["exact_match"].value == pytest.approx(0.0)
    assert rescored.metrics["clinical_normalized_match"].value == pytest.approx(1.0)

    # Verify raw_responses were NOT mutated in samples.jsonl.
    raw_lines = [
        json.loads(line)
        for line in (rescored_dir / "samples.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_texts = {row["sample_id"]: row["raw_responses"][0]["text"] for row in raw_lines}
    assert raw_texts["c1"] == "Vitamin C."
    assert raw_texts["c2"] == "60–100 bpm"

    rescored_md = (rescored_dir / "report.md").read_text(encoding="utf-8")
    assert "Metric Coverage Diff" in rescored_md
    assert "llm_judge" in rescored_md
    assert verify_receipt(rescored_dir, task_path=task_path).valid

    # CLI `eval-studio score` emits omitted metric warning and applies --filter clinical_normalize.
    cli_rescored_dir = tmp_path / "cli_rescored"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "score",
            "--receipt",
            str(src_dir),
            "--task",
            str(task_path),
            "--output",
            str(cli_rescored_dir),
            "--filter",
            "clinical_normalize",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Omitted metrics" in res.output
    assert "llm_judge" in res.output
    assert verify_receipt(cli_rescored_dir, task_path=task_path).valid
