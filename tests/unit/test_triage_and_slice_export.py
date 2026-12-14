"""Unit tests for SQLite TriageStore, triage filters, and BYOT slice export."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from eval_studio.cache.triage_store import (
    BUILTIN_TRIAGE_TAGS,
    TRIAGE_SCHEMA_VERSION,
    TriageStore,
)
from eval_studio.core.config import EvalRunConfig
from eval_studio.core.runner import run_evaluation
from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.receipts.triage import (
    compute_latency_threshold_ms,
    compute_triage_summary,
    filter_pairwise_samples,
    stream_filtered_samples,
)
from eval_studio.tasks.slice_export import export_slice_as_byot_task


def _make_sample(
    sample_id: str,
    *,
    prompt: str = "Question?",
    target: str = "Answer",
    text: str = "Answer",
    latency_ms: float = 20.0,
    thinking_truncated: bool = False,
    error: str | None = None,
    metrics: dict[str, dict[str, float]] | None = None,
    choices: list[str] | None = None,
) -> ScoredSample:
    meta = {"error": error} if error else {}
    return ScoredSample(
        sample_id=sample_id,
        task_name="triage_test",
        input_text=prompt,
        target=target,
        choices=choices or [],
        raw_responses=[
            EvalResponse(
                request_id=f"req-{sample_id}",
                sample_id=sample_id,
                model_id="mock-deterministic",
                backend="mock",
                text=text,
                latency_ms=latency_ms,
                thinking_truncated=thinking_truncated,
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                metadata=meta,
            )
        ],
        filtered_responses={"default": [text]},
        metrics=metrics or {"default": {"exact_match": 1.0}},
        doc_hash=f"dh-{sample_id}",
    )


@pytest.mark.asyncio
async def test_triage_store_schema_concurrency_tags_and_exports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    store = TriageStore()
    conn = sqlite3.connect(store.db_path)
    try:
        assert conn.execute("PRAGMA user_version;").fetchone()[0] == TRIAGE_SCHEMA_VERSION
    finally:
        conn.close()

    with pytest.raises(ValueError, match="Invalid triage tag"):
        store.set_sample_triage("r1", "s1", tags=["bad tag with spaces!"])

    # Secret in note is redacted on write
    rec = store.set_sample_triage(
        "r1",
        "s1",
        tags=[BUILTIN_TRIAGE_TAGS[0], "Custom_Tag-1", "hallucination"],
        note="Failed with sk-secret-1234567890abcdef",
    )
    assert rec is not None
    assert rec.tags == ["hallucination", "custom_tag-1"]
    assert "sk-secret-1234567890abcdef" not in rec.note

    # Concurrent writes do not raise database is locked
    lock = asyncio.Lock()

    async def _write(i: int) -> None:
        async with lock:
            store.set_sample_triage("r1", f"bulk-{i}", tags=["formatting"], note=f"note {i}")

    await asyncio.gather(*(_write(i) for i in range(16)))
    counts = store.get_tag_counts("r1")
    assert counts["formatting"] == 16
    assert counts["hallucination"] == 1

    # Clearing tags & note removes the row
    cleared = store.set_sample_triage("r1", "s1", tags=[], note="  ")
    assert cleared is None
    assert store.get_sample_triage("r1", "s1") is None

    csv_out = store.export_triage_csv(["r1"])
    json_out = store.export_triage_json(["r1"])
    assert "bulk-0" in csv_out
    assert "bulk-0" in json_out


def test_single_and_pairwise_triage_filters_and_streaming_pagination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    samples_path = tmp_path / "samples.jsonl"
    samples = [
        _make_sample(
            "s1",
            metrics={"default": {"exact_match": 0.0, "llm_judge": 0.9}},
            latency_ms=10.0,
        ),
        _make_sample(
            "s2",
            metrics={"clinical_normalize": {"exact_match": 0.0, "clinical_normalized_match": 1.0}},
            latency_ms=12.0,
        ),
        _make_sample("s3", thinking_truncated=True, text="", latency_ms=15.0),
        _make_sample("s4", latency_ms=500.0, metrics={"default": {"exact_match": 1.0}}),
        _make_sample("s5", error="timeout", latency_ms=11.0, metrics={"default": {}}),
    ]
    samples_path.write_text(
        "\n".join(s.model_dump_json() for s in samples) + "\n",
        encoding="utf-8",
    )

    store = TriageStore()
    store.set_sample_triage("rec-1", "s1", tags=["formatting"], note="Trailing period")
    tmap = store.get_tags_for_receipt("rec-1")

    threshold = compute_latency_threshold_ms(samples_path)
    assert threshold is not None and threshold <= 500.0

    assert [
        s.sample_id
        for s in stream_filtered_samples(
            samples_path, triage_filter="judge_pass_exact_fail", triage_map=tmap
        ).samples
    ] == ["s1"]
    assert [
        s.sample_id
        for s in stream_filtered_samples(
            samples_path, triage_filter="clinical_norm_rescue", triage_map=tmap
        ).samples
    ] == ["s2"]
    assert [
        s.sample_id
        for s in stream_filtered_samples(
            samples_path, triage_filter="truncated_thinking", triage_map=tmap
        ).samples
    ] == ["s3"]
    assert [
        s.sample_id
        for s in stream_filtered_samples(
            samples_path, triage_filter="latency_outlier", triage_map=tmap
        ).samples
    ] == ["s4"]
    assert [
        s.sample_id
        for s in stream_filtered_samples(
            samples_path, triage_filter="errors_only", triage_map=tmap
        ).samples
    ] == ["s5"]
    assert [
        s.sample_id
        for s in stream_filtered_samples(
            samples_path, triage_filter="tagged", tag="formatting", triage_map=tmap
        ).samples
    ] == ["s1"]
    assert len(
        stream_filtered_samples(
            samples_path, triage_filter="tagged", tag="untagged", triage_map=tmap
        ).samples
    ) == 4

    summary = compute_triage_summary(samples_path, triage_map=tmap)
    assert summary["filter_counts"]["all"] == 5
    assert summary["filter_counts"]["judge_pass_exact_fail"] == 1
    assert summary["tag_counts"] == {"formatting": 1}

    # Pairwise filters
    a_samples = [
        _make_sample("p1", metrics={"default": {"exact_match": 1.0}}),
        _make_sample("p2", metrics={"default": {"exact_match": 0.0}}),
        _make_sample("p3", metrics={"default": {"exact_match": 0.0}}),
    ]
    b_samples = [
        _make_sample("p1", metrics={"default": {"exact_match": 0.0}}),
        _make_sample("p2", metrics={"default": {"exact_match": 1.0}}),
        _make_sample("p3", metrics={"default": {"exact_match": 0.0}}),
    ]
    assert [
        s.sample_id
        for s in filter_pairwise_samples(
            a_samples, b_samples, metric="exact_match", pairwise_filter="model_a_won"
        )
    ] == ["p1"]
    assert [
        s.sample_id
        for s in filter_pairwise_samples(
            a_samples, b_samples, metric="exact_match", pairwise_filter="model_b_won"
        )
    ] == ["p2"]
    assert [
        s.sample_id
        for s in filter_pairwise_samples(
            a_samples, b_samples, metric="exact_match", pairwise_filter="both_failed"
        )
    ] == ["p3"]
    assert [
        s.sample_id
        for s in filter_pairwise_samples(
            a_samples, b_samples, metric="exact_match", pairwise_filter="disagreements"
        )
    ] == ["p1", "p2"]


def test_export_slice_as_byot_task_confines_paths_and_runs_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    tasks_dir = tmp_path / "tasks"
    samples = [
        _make_sample("e1", prompt="Cause of scurvy?", target="Vitamin C"),
        _make_sample("e2", prompt="Normal resting HR?", target="60-100 bpm"),
    ]

    with pytest.raises(ValueError, match="Invalid slice slug"):
        export_slice_as_byot_task(
            samples=samples,
            tasks_dir=tasks_dir,
            slug="../escape",
            source_receipt_ids=["r1"],
            triage_filter="errors_only",
        )

    res = export_slice_as_byot_task(
        samples=samples,
        tasks_dir=tasks_dir,
        slug="clinical_regression_slice",
        source_receipt_ids=["r1"],
        triage_filter="judge_pass_exact_fail",
        failure_tags=["formatting"],
    )
    assert res.task_path.is_file()
    assert res.dataset_path.is_file()
    assert res.num_samples == 2

    cfg = EvalRunConfig(
        model_backend="mock",
        model_id="mock-deterministic",
        tasks=[str(res.task_path)],
    )
    manifest = run_evaluation(res.task_path, config=cfg, output_dir=tmp_path / "run_out")
    assert json.loads(manifest.model_dump_json())["task_name"] == "clinical_regression_slice"
