"""Unit tests for SQLite checkpointing, --resume, and --rerun-failed."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_studio.cache.run_state import RunStateStore
from eval_studio.cli.app import app
from eval_studio.core.config import EvalRunConfig
from eval_studio.core.runner import run_evaluation
from eval_studio.core.schema import (
    EvalRequest,
    EvalResponse,
    ScoredSample,
    TokenUsage,
)
from eval_studio.gateway.base import InferenceGateway
from eval_studio.receipts.verify import verify_receipt


def _write_simple_qa_task(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    data_path = tmp_path / "qa.jsonl"
    data_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )
    task_path = tmp_path / "task.yaml"
    task_path.write_text(
        "\n".join(
            [
                "name: resume_qa_test",
                f"dataset_path: {data_path.as_posix()}",
                "output_type: generate_until",
                'doc_to_text: "{{ question }}"',
                'doc_to_target: "{{ answer }}"',
                "metrics:",
                "  - exact_match",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return task_path


class _CountingGateway(InferenceGateway):
    """Deterministic gateway that records every dispatched sample_id."""

    backend_name = "mock"
    model_id = "mock-deterministic"

    def __init__(
        self,
        responses_by_sample: dict[str, str],
        *,
        fail_samples: set[str] | None = None,
        truncated_samples: set[str] | None = None,
    ) -> None:
        self._responses = responses_by_sample
        self._fail_samples = fail_samples or set()
        self._truncated_samples = truncated_samples or set()
        self.called_sample_ids: list[str] = []

    def generate_until(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        out: list[EvalResponse] = []
        for req in requests:
            self.called_sample_ids.append(req.sample_id)
            if req.sample_id in self._fail_samples:
                raise RuntimeError(f"Simulated transient failure on {req.sample_id}")
            is_trunc = req.sample_id in self._truncated_samples
            text = "" if is_trunc else self._responses.get(req.sample_id, "unknown")
            out.append(
                EvalResponse(
                    request_id=req.request_id,
                    sample_id=req.sample_id,
                    model_id="mock-deterministic",
                    backend="mock",
                    text=text,
                    reasoning_trace="partial reasoning" if is_trunc else None,
                    thinking_truncated=is_trunc,
                    usage=TokenUsage(input_tokens=10, output_tokens=5, estimated_cost_usd=0.001),
                )
            )
        return out

    def loglikelihood(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def loglikelihood_rolling(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def chat(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return self.generate_until(requests)


def test_resume_reloads_completed_samples_without_re_calling_gateway(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    rows = [
        {"id": "s1", "question": "Q1", "answer": "Alpha"},
        {"id": "s2", "question": "Q2", "answer": "Beta"},
        {"id": "s3", "question": "Q3", "answer": "Gamma"},
    ]
    task_path = _write_simple_qa_task(tmp_path, rows)
    answers = {"s1": "Alpha", "s2": "Beta", "s3": "Gamma"}

    first_gw = _CountingGateway(answers)
    first_dir = tmp_path / "run1"
    partial_cfg = EvalRunConfig(
        model_backend="mock",
        model_id="mock-deterministic",
        tasks=[str(task_path)],
        limit=2,
        concurrency=1,
        use_cache=False,
    )
    run_evaluation(task_path, config=partial_cfg, output_dir=first_dir, gateway=first_gw)

    assert first_gw.called_sample_ids == ["s1", "s2"]
    assert (first_dir / "samples.jsonl").is_file()

    # Resume full 3-sample task using the partial receipt directory.
    full_cfg = EvalRunConfig(
        model_backend="mock",
        model_id="mock-deterministic",
        tasks=[str(task_path)],
        concurrency=1,
        use_cache=False,
    )
    second_gw = _CountingGateway(answers)
    resumed_dir = tmp_path / "run_resumed"
    manifest = run_evaluation(
        task_path,
        config=full_cfg,
        output_dir=resumed_dir,
        gateway=second_gw,
        resume_from=first_dir,
    )

    assert second_gw.called_sample_ids == ["s3"]
    assert manifest.metrics["exact_match"].n_samples == 3
    assert manifest.metrics["exact_match"].value == pytest.approx(1.0)
    verification = verify_receipt(resumed_dir, task_path=task_path)
    assert verification.valid, verification.errors


def test_cli_resume_by_run_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    rows = [
        {"id": "s1", "question": "Q1", "answer": "Alpha"},
        {"id": "s2", "question": "Q2", "answer": "Beta"},
    ]
    task_path = _write_simple_qa_task(tmp_path, rows)

    # Seed a partial RunStateStore entry as if s1 completed and s2 was pending.
    store = RunStateStore()
    run_dir = tmp_path / "partial_cli_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = "run_partial_cli_001"
    store.upsert_run(
        run_id=run_id,
        task_path=str(task_path),
        output_dir=str(run_dir),
        status="interrupted",
        total_samples=2,
        completed_samples=1,
    )
    s1 = ScoredSample(
        sample_id="s1",
        task_name="resume_qa_test",
        doc_hash="h1",
        prompt_hash="p1",
        target_hash="t1",
        input_text="Q1",
        target="Alpha",
        raw_responses=[
            EvalResponse(
                request_id="req-1",
                sample_id="s1",
                model_id="mock-deterministic",
                backend="mock",
                text="Alpha",
            )
        ],
        filtered_responses={"none": ["Alpha"]},
        metrics={"exact_match": {"none": 1.0}},
    )
    store.save_sample_checkpoint(run_id, "s1", 0, s1)

    runner = CliRunner()
    resumed_out = tmp_path / "cli_resumed_out"
    result = runner.invoke(
        app,
        [
            "run",
            "--task",
            str(task_path),
            "--model",
            "mock",
            "--output",
            str(resumed_out),
            "--resume",
            run_id,
        ],
    )
    assert result.exit_code == 0, result.output
    assert verify_receipt(resumed_out, task_path=task_path).valid


@pytest.mark.asyncio
async def test_concurrent_sqlite_checkpoints_no_database_locked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    store = RunStateStore()
    run_id = "run_concurrent_checkpoints"
    store.upsert_run(
        run_id=run_id,
        task_path="task.yaml",
        output_dir=str(tmp_path / "out"),
        status="running",
        total_samples=24,
        completed_samples=0,
    )
    lock = asyncio.Lock()

    async def _write_one(idx: int) -> None:
        sample = ScoredSample(
            sample_id=f"s-{idx}",
            task_name="concurrent_test",
            doc_hash=f"dh-{idx}",
            prompt_hash=f"ph-{idx}",
            target_hash=f"th-{idx}",
            input_text=f"Q{idx}",
            target="ok",
            raw_responses=[
                EvalResponse(
                    request_id=f"req-{idx}",
                    sample_id=f"s-{idx}",
                    model_id="mock-deterministic",
                    backend="mock",
                    text="ok",
                )
            ],
            filtered_responses={"none": ["ok"]},
            metrics={"exact_match": {"none": 1.0}},
        )
        async with lock:
            store.save_sample_checkpoint(run_id, f"s-{idx}", idx, sample)

    await asyncio.gather(*(_write_one(i) for i in range(24)))
    loaded = store.load_completed_samples(run_id)
    assert len(loaded) == 24


def test_rerun_failed_errors_and_metric_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    rows = [
        {"id": "s1", "question": "Q1", "answer": "Alpha"},
        {"id": "s2", "question": "Q2", "answer": "Beta"},
        {"id": "s3", "question": "Q3", "answer": "Gamma"},
    ]
    task_path = _write_simple_qa_task(tmp_path, rows)

    # Initial run: s1 passes, s2 is truncated thinking (error), s3 gives wrong answer (metric fail).
    gw1 = _CountingGateway(
        {"s1": "Alpha", "s2": "Beta", "s3": "WrongAnswer"},
        truncated_samples={"s2"},
    )
    parent_dir = tmp_path / "parent_run"
    cfg = EvalRunConfig(
        model_backend="mock",
        model_id="mock-deterministic",
        tasks=[str(task_path)],
        concurrency=1,
        use_cache=True,
    )
    parent_manifest = run_evaluation(task_path, config=cfg, output_dir=parent_dir, gateway=gw1)
    assert parent_manifest.metrics["exact_match"].n_samples == 3
    assert parent_manifest.metrics["exact_match"].value == pytest.approx(1 / 3)

    # Rerun failed in errors mode -> only s2 should be re-executed.
    gw2 = _CountingGateway({"s1": "Alpha", "s2": "Beta", "s3": "Gamma"})
    rerun_err_dir = tmp_path / "rerun_errors"
    err_manifest = run_evaluation(
        task_path,
        config=cfg,
        output_dir=rerun_err_dir,
        gateway=gw2,
        rerun_failed_from=parent_dir,
        failed_mode="errors",
    )
    assert gw2.called_sample_ids == ["s2"]
    assert err_manifest.parent_run_id == parent_manifest.run_id
    assert err_manifest.metrics["exact_match"].value == pytest.approx(2 / 3)
    assert verify_receipt(rerun_err_dir, task_path=task_path).valid

    # Rerun failed in metric mode -> s3 (wrong answer) is also re-executed and fixed.
    gw3 = _CountingGateway({"s1": "Alpha", "s2": "Beta", "s3": "Gamma"})
    rerun_metric_dir = tmp_path / "rerun_metric"
    metric_manifest = run_evaluation(
        task_path,
        config=cfg,
        output_dir=rerun_metric_dir,
        gateway=gw3,
        rerun_failed_from=rerun_err_dir,
        failed_mode="metric",
    )
    assert gw3.called_sample_ids == ["s3"]
    assert metric_manifest.parent_run_id == err_manifest.run_id
    assert metric_manifest.metrics["exact_match"].value == pytest.approx(1.0)
    assert verify_receipt(rerun_metric_dir, task_path=task_path).valid


def test_cli_rerun_failed_invocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    rows = [{"id": "s1", "question": "Q1", "answer": "Alpha"}]
    task_path = _write_simple_qa_task(tmp_path, rows)
    runner = CliRunner()

    parent_dir = tmp_path / "cli_parent"
    res1 = runner.invoke(
        app,
        ["run", "--task", str(task_path), "--model", "mock", "--output", str(parent_dir)],
    )
    assert res1.exit_code == 0, res1.output

    rerun_dir = tmp_path / "cli_rerun"
    res2 = runner.invoke(
        app,
        [
            "run",
            "--task",
            str(task_path),
            "--model",
            "mock",
            "--output",
            str(rerun_dir),
            "--rerun-failed",
            str(parent_dir),
            "--failed-mode",
            "metric",
        ],
    )
    assert res2.exit_code == 0, res2.output
    manifest_data = json.loads((rerun_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["parent_run_id"] is not None
    assert verify_receipt(rerun_dir, task_path=task_path).valid
