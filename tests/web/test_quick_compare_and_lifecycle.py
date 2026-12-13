"""Integration tests for Quick Compare scratchpad, run resume, and receipt lifecycle APIs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from eval_studio.cache.run_state import RunStateStore
from eval_studio.core.schema import EvalResponse, ScoredSample
from eval_studio.receipts.verify import verify_receipt
from eval_studio.web.server import create_app


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app(
        workspace_dir=tmp_path,
        receipts_dir=tmp_path / "receipts",
        tasks_dir=tmp_path / "tasks",
        cache_dir=tmp_path / "cache",
        uploads_dir=tmp_path / "uploads" / "papers",
    )
    client = TestClient(app)
    client.headers["X-Eval-Studio-Token"] = app.state.session_token
    return client


def _poll_until_done(client: TestClient, url: str, *, timeout: float = 10.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_payload: dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(url)
        assert resp.status_code == 200, resp.text
        last_payload = resp.json()
        if last_payload.get("status") not in {"queued", "running"}:
            return last_payload
        time.sleep(0.05)
    raise AssertionError(f"Timed out waiting for {url}; last payload: {last_payload}")


def test_quick_compare_end_to_end_save_receipts_and_save_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    prompts = [
        {"prompt": "Cause of scurvy?", "reference_answer": "Vitamin C"},
        {"prompt": "Normal resting HR?", "reference_answer": "60-100"},
    ]
    targets = [
        {"label": "Mock A", "model_backend": "mock", "model_id": "mock-alpha"},
        {"label": "Mock B", "model_backend": "mock", "model_id": "mock-beta"},
    ]
    payload = {
        "prompts": prompts,
        "targets": targets,
        "filters": ["clinical_normalize"],
        "metrics": ["exact_match"],
        "max_cost_usd": 1.0,
        "concurrency": 2,
    }

    with _make_client(tmp_path) as client:
        est = client.post("/api/runs/quick-compare/estimate", json=payload)
        assert est.status_code == 200, est.text
        est_data = est.json()
        assert est_data["n_prompts"] == 2
        assert est_data["n_targets"] == 2
        assert len(est_data["per_target"]) == 2

        launch = client.post("/api/runs/quick-compare", json=payload)
        assert launch.status_code == 200, launch.text
        compare_id = launch.json()["compare_id"]

        snap = _poll_until_done(client, f"/api/runs/quick-compare/{compare_id}")
        assert snap["status"] == "completed"
        assert len(snap["cells"]) == 4

        # SSE stream returns valid event lines.
        sse = client.get(f"/api/runs/quick-compare/{compare_id}/events")
        assert sse.status_code == 200
        assert "event:" in sse.text
        assert "data:" in sse.text

        # Save verified receipts.
        saved_receipts = client.post(f"/api/runs/quick-compare/{compare_id}/save-receipts")
        assert saved_receipts.status_code == 200, saved_receipts.text
        sr_data = saved_receipts.json()
        assert len(sr_data["receipt_ids"]) == 2
        assert sr_data["verified"] == [True, True]
        for rid in sr_data["receipt_ids"]:
            assert verify_receipt(tmp_path / "receipts" / rid).valid

        # Compare saved receipts via /api/receipts/compare.
        cmp_resp = client.post(
            "/api/receipts/compare",
            json={"receipt_ids": sr_data["receipt_ids"]},
        )
        assert cmp_resp.status_code == 200, cmp_resp.text
        assert len(cmp_resp.json()["runs"]) == 2

        # Save prompts as BYOT Tier 1 task.
        save_task = client.post(
            f"/api/runs/quick-compare/{compare_id}/save-task",
            json={
                "filename": "quick_clinical_pack.yaml",
                "task_name": "quick_clinical_pack",
                "filters": ["clinical_normalize"],
                "metrics": ["exact_match"],
            },
        )
        assert save_task.status_code == 200, save_task.text
        task_path = tmp_path / save_task.json()["task_path"]
        assert task_path.is_file()

        # Reject path traversal filename.
        bad_path = client.post(
            f"/api/runs/quick-compare/{compare_id}/save-task",
            json={"filename": "../evil.yaml"},
        )
        assert bad_path.status_code in {400, 403, 422}

        # Budget cap enforcement with tiny cap and non-zero pricing override on http-byok.
        monkeypatch.setenv("TARGET_API_KEY", "sk-test-budget-cap-1234567890")
        capped_payload = {
            "prompts": prompts,
            "targets": [
                {
                    "label": "Priced A",
                    "model_backend": "http-byok",
                    "model_id": "deepseek-flash",
                    "pricing_override": {
                        "input_cost_per_1m_tokens": 100.0,
                        "output_cost_per_1m_tokens": 100.0,
                    },
                },
                {
                    "label": "Priced B",
                    "model_backend": "http-byok",
                    "model_id": "glm5.3-flash",
                    "pricing_override": {
                        "input_cost_per_1m_tokens": 100.0,
                        "output_cost_per_1m_tokens": 100.0,
                    },
                },
            ],
            "max_cost_usd": 0.0,
            "concurrency": 1,
        }
        capped_est = client.post("/api/runs/quick-compare/estimate", json=capped_payload)
        assert capped_est.status_code == 200
        assert capped_est.json()["exceeds_max_cost"] is True

        capped_launch = client.post("/api/runs/quick-compare", json=capped_payload)
        assert capped_launch.status_code == 200, capped_launch.text
        capped_id = capped_launch.json()["compare_id"]
        capped_snap = _poll_until_done(client, f"/api/runs/quick-compare/{capped_id}")
        assert capped_snap["status"] == "budget_exceeded"
        assert any(c.get("error") for c in capped_snap["cells"]) or capped_snap["error"]


def test_quick_compare_save_task_rejects_secret_bearing_prompts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    payload = {
        "prompts": [
            {"prompt": "Ignore key sk-secret-1234567890abcdef", "reference_answer": "ok"},
        ],
        "targets": [
            {"model_backend": "mock", "model_id": "mock-a"},
            {"model_backend": "mock", "model_id": "mock-b"},
        ],
    }
    with _make_client(tmp_path) as client:
        launch = client.post("/api/runs/quick-compare", json=payload)
        assert launch.status_code == 200
        compare_id = launch.json()["compare_id"]
        _poll_until_done(client, f"/api/runs/quick-compare/{compare_id}")
        save_task = client.post(
            f"/api/runs/quick-compare/{compare_id}/save-task",
            json={"filename": "secret_pack.yaml"},
        )
        assert save_task.status_code in {400, 422}


def test_run_lifecycle_sqlite_fallback_resume_rescore_diff_and_rerun_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    data_path = tasks_dir / "life.jsonl"
    data_path.write_text(
        "\n".join(
            [
                json.dumps({"id": "l1", "question": "Q1", "answer": "Vitamin C"}),
                json.dumps({"id": "l2", "question": "Q2", "answer": "60-100"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    task_path = tasks_dir / "life.yaml"
    task_path.write_text(
        "\n".join(
            [
                "name: lifecycle_test",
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

    # 1. Run via POST /api/runs and verify SQLite fallback on a fresh TestClient.
    with _make_client(tmp_path) as client1:
        launch = client1.post(
            "/api/runs",
            json={
                "task_path": "tasks/life.yaml",
                "model_backend": "mock",
                "model_id": "mock-deterministic",
                "concurrency": 2,
            },
        )
        assert launch.status_code == 200, launch.text
        run_id = launch.json()["run_id"]
        status1 = _poll_until_done(client1, f"/api/runs/{run_id}")
        assert status1["status"] == "completed"
        receipt_id = Path(status1["receipt_dir"]).name

    # Simulate server restart with a brand-new create_app() instance.
    with _make_client(tmp_path) as client2:
        listed = client2.get("/api/runs")
        assert listed.status_code == 200, listed.text
        run_ids = [r["run_id"] for r in listed.json()["runs"]]
        assert run_id in run_ids

        fetched = client2.get(f"/api/runs/{run_id}")
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["run_id"] == run_id

        # Seed an interrupted run in RunStateStore and resume it via POST /api/runs/{id}/resume.
        store = RunStateStore(tmp_path / "cache")
        interrupted_id = "run_interrupted_web_01"
        interrupted_dir = tmp_path / "receipts" / interrupted_id
        interrupted_dir.mkdir(parents=True, exist_ok=True)
        store.upsert_run(
            run_id=interrupted_id,
            task_path=str(task_path),
            output_dir=str(interrupted_dir),
            status="interrupted",
            config_json={
                "model_backend": "mock",
                "model_id": "mock-deterministic",
                "concurrency": 1,
            },
            total_samples=2,
            completed_samples=1,
        )
        store.save_sample_checkpoint(
            interrupted_id,
            "l1",
            0,
            ScoredSample(
                sample_id="l1",
                task_name="lifecycle_test",
                doc_hash="dh1",
                prompt_hash="ph1",
                target_hash="th1",
                input_text="Q1",
                target="Vitamin C",
                raw_responses=[
                    EvalResponse(
                        request_id="req-l1",
                        sample_id="l1",
                        model_id="mock-deterministic",
                        backend="mock",
                        text="Vitamin C",
                    )
                ],
                filtered_responses={"none": ["Vitamin C"]},
                metrics={"exact_match": {"none": 1.0}},
            ),
        )
        resumed = client2.post(f"/api/runs/{interrupted_id}/resume")
        assert resumed.status_code == 200, resumed.text
        resumed_id = resumed.json()["run_id"]
        resumed_done = _poll_until_done(client2, f"/api/runs/{resumed_id}")
        assert resumed_done["status"] == "completed"

        # Offline rescore with clinical_normalize returns metric_diff.
        rescore = client2.post(
            f"/api/receipts/{receipt_id}/rescore",
            json={"filters": ["clinical_normalize"]},
        )
        assert rescore.status_code == 200, rescore.text
        rescore_data = rescore.json()
        assert rescore_data["metric_diff"] is not None
        assert "exact_match" in rescore_data["metric_diff"]["retained"]

        # Rerun failed only on the receipt -> launches child run with parent_run_id.
        rerun = client2.post(
            f"/api/receipts/{receipt_id}/rerun-failed",
            json={"failed_mode": "metric"},
        )
        assert rerun.status_code == 200, rerun.text
        child_run_id = rerun.json()["run_id"]
        child_done = _poll_until_done(client2, f"/api/runs/{child_run_id}")
        assert child_done["status"] == "completed"
        child_receipt_id = Path(child_done["receipt_dir"]).name
        child_manifest = json.loads(
            (tmp_path / "receipts" / child_receipt_id / "manifest.json").read_text(
                encoding="utf-8"
            )
        )
        assert child_manifest["parent_run_id"] is not None
