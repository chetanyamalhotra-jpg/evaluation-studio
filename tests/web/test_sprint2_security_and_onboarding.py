"""Integration tests for Sprint 2 Stage 2 web security, streaming, and onboarding APIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from eval_studio.cli.app import app as cli_app
from eval_studio.core.schema import EvalResponse, ScoredSample
from eval_studio.receipts.manifest import ReceiptManifest, compute_manifest_digest
from eval_studio.web.routes_runs import ActiveRunRecord
from eval_studio.web.server import create_app


def _make_app_and_client(
    tmp_path: Path,
    *,
    allow_unsafe_plugins: bool = False,
    max_upload_bytes: int = 25 * 1024 * 1024,
) -> tuple[Any, TestClient]:
    static_dir = tmp_path / "static"
    static_dir.mkdir(parents=True, exist_ok=True)
    (static_dir / "index.html").write_text(
        '<!doctype html><html><head><meta name="eval-studio-token" content="" /></head>'
        "<body><div id='root'></div></body></html>",
        encoding="utf-8",
    )
    app = create_app(
        workspace_dir=tmp_path,
        receipts_dir=tmp_path / "receipts",
        tasks_dir=tmp_path / "tasks",
        cache_dir=tmp_path / "cache",
        uploads_dir=tmp_path / "uploads" / "papers",
        static_dir=static_dir,
        allow_unsafe_plugins=allow_unsafe_plugins,
        max_upload_bytes=max_upload_bytes,
    )
    client = TestClient(app)
    client.headers["X-Eval-Studio-Token"] = app.state.session_token
    return app, client


def test_host_origin_and_csrf_session_token_enforcement(tmp_path: Path) -> None:
    app, client = _make_app_and_client(tmp_path)
    with client:
        # 1. index.html injects the per-launch session token with Cache-Control: no-store
        spa = client.get("/")
        assert spa.status_code == 200
        assert app.state.session_token in spa.text
        assert spa.headers.get("cache-control") == "no-store"

        # 2. Non-local Host header rejected (DNS rebinding guard)
        evil_host = client.get("/api/health", headers={"Host": "evil.attacker.com:8420"})
        assert evil_host.status_code == 403

        # 3. Missing X-Eval-Studio-Token on mutating endpoint -> 403
        no_tok = client.post(
            "/api/byok/keys",
            json={"role": "TARGET_API_KEY", "api_key": "sk-test-1234567890", "storage": "session"},
            headers={"X-Eval-Studio-Token": ""},
        )
        assert no_tok.status_code == 403

        # 4. Wrong X-Eval-Studio-Token -> 403
        bad_tok = client.post(
            "/api/byok/keys",
            json={"role": "TARGET_API_KEY", "api_key": "sk-test-1234567890", "storage": "session"},
            headers={"X-Eval-Studio-Token": "wrong-token"},
        )
        assert bad_tok.status_code == 403

        # 5. Cross-origin Origin header -> 403
        cross_orig = client.post(
            "/api/byok/keys",
            json={"role": "TARGET_API_KEY", "api_key": "sk-test-1234567890", "storage": "session"},
            headers={"Origin": "https://evil.example"},
        )
        assert cross_orig.status_code == 403


def test_upload_byte_limit_returns_413_and_tier3_blocked(tmp_path: Path) -> None:
    _, client = _make_app_and_client(tmp_path, max_upload_bytes=128)
    with client:
        oversized = b"a" * 256
        ds_resp = client.post(
            "/api/byot/upload-dataset",
            files={"file": ("big.jsonl", oversized, "application/jsonl")},
        )
        assert ds_resp.status_code == 413

        paper_resp = client.post(
            "/api/byop/upload",
            files={"file": ("big.md", oversized, "text/markdown")},
        )
        assert paper_resp.status_code == 413

        # Tier 3 / trust_remote_code blocked with 403 when allow_unsafe_plugins=False
        val_resp = client.post(
            "/api/byot/validate",
            json={
                "yaml_text": (
                    "name: unsafe_task\ntrust_tier: tier3_code_plugin\n"
                    "output_type: generate_until\n"
                )
            },
        )
        assert val_resp.status_code == 403

        run_resp = client.post(
            "/api/runs",
            json={
                "task_path": "examples/tasks/sample.yaml",
                "model_backend": "mock",
                "model_id": "mock-deterministic",
                "trust_remote_code": True,
            },
        )
        assert run_resp.status_code == 403


def test_paginated_samples_status_filter_and_bounded_sse_replay(tmp_path: Path) -> None:
    app, client = _make_app_and_client(tmp_path)
    receipt_dir = tmp_path / "receipts" / "r-page-01"
    receipt_dir.mkdir(parents=True, exist_ok=True)
    samples = [
        ScoredSample(
            sample_id="p1",
            task_name="page_test",
            doc_hash="d1",
            target="Alpha",
            raw_responses=[
                EvalResponse(
                    request_id="r1",
                    sample_id="p1",
                    model_id="mock",
                    backend="mock",
                    text="Alpha",
                )
            ],
            filtered_responses={"none": ["Alpha"]},
            metrics={"none": {"exact_match": 1.0}},
        ),
        ScoredSample(
            sample_id="f1",
            task_name="page_test",
            doc_hash="d2",
            target="Beta",
            raw_responses=[
                EvalResponse(
                    request_id="r2",
                    sample_id="f1",
                    model_id="mock",
                    backend="mock",
                    text="Wrong",
                )
            ],
            filtered_responses={"none": ["Wrong"]},
            metrics={"none": {"exact_match": 0.0}},
        ),
        ScoredSample(
            sample_id="t1",
            task_name="page_test",
            doc_hash="d3",
            target="Gamma",
            raw_responses=[
                EvalResponse(
                    request_id="r3",
                    sample_id="t1",
                    model_id="mock",
                    backend="mock",
                    text="",
                    thinking_truncated=True,
                )
            ],
            filtered_responses={"none": [""]},
            metrics={"none": {"exact_match": 0.0}},
        ),
    ]
    (receipt_dir / "samples.jsonl").write_text(
        "\n".join(s.model_dump_json() for s in samples) + "\n",
        encoding="utf-8",
    )
    manifest = ReceiptManifest(
        run_id="r-page-01",
        created_at_utc="2026-12-13T00:00:00Z",
        backend="mock",
        model_id="mock",
        task_name="page_test",
        task_sha256="abc",
        samples_sha256="def",
    )
    manifest.manifest_sha256 = compute_manifest_digest(manifest)
    (receipt_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    with client:
        passed = client.get("/api/receipts/r-page-01/samples?status=passed")
        assert passed.status_code == 200
        assert passed.json()["total"] == 1
        assert passed.json()["samples"][0]["sample_id"] == "p1"

        truncated = client.get("/api/receipts/r-page-01/samples?status=truncated")
        assert truncated.status_code == 200
        assert truncated.json()["total"] == 1
        assert truncated.json()["samples"][0]["sample_id"] == "t1"

        failed = client.get("/api/receipts/r-page-01/samples?status=failed&offset=1&limit=1")
        assert failed.status_code == 200
        assert failed.json()["total"] == 2
        assert len(failed.json()["samples"]) == 1

        # Bounded SSE with Last-Event-ID replay
        rec = ActiveRunRecord(
            run_id="run-sse-1", output_dir=receipt_dir, status="completed", done=True
        )
        rec.push_event("run_started", {"run_id": "run-sse-1", "total": 2})
        rec.push_event("sample_scored", {"run_id": "run-sse-1", "index": 0})
        rec.push_event("completed", {"run_id": "run-sse-1"})
        app.state.studio.runs_state["run-sse-1"] = rec

        sse_replay = client.get("/api/runs/run-sse-1/events", headers={"Last-Event-ID": "1"})
        assert sse_replay.status_code == 200
        assert "id: 1\n" not in sse_replay.text
        assert "id: 2\n" in sse_replay.text
        assert "id: 3\n" in sse_replay.text


def test_clinical_starters_hf_importer_and_local_discovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, client = _make_app_and_client(tmp_path)

    def _mock_hf_handler(request: httpx.Request) -> httpx.Response:
        if "/splits" in str(request.url):
            return httpx.Response(
                200,
                json={"splits": [{"config": "default", "split": "test"}]},
            )
        return httpx.Response(
            200,
            json={
                "rows": [
                    {
                        "row": {
                            "id": "hf1",
                            "question": "Normal potassium?",
                            "answer": "3.5-5.0 mEq/L",
                        }
                    },
                    {
                        "row": {
                            "id": "hf2",
                            "question": "Antidote for heparin?",
                            "answer": "Protamine sulfate",
                        }
                    },
                ]
            },
        )

    orig_client_init = httpx.Client.__init__

    def _patched_sync_init(self: httpx.Client, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("transport") is None:
            kwargs["transport"] = httpx.MockTransport(_mock_hf_handler)
        orig_client_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "__init__", _patched_sync_init)

    with client:
        starters = client.get("/api/tasks/starters")
        assert starters.status_code == 200
        starter_ids = [s["id"] for s in starters.json()["starters"]]
        assert set(starter_ids) == {
            "clinical_mcqa",
            "biomedical_evidence_qa",
            "clinical_calc_units",
        }

        mat = client.post(
            "/api/tasks/import",
            json={"source": "starter:clinical_calc_units"},
        )
        assert mat.status_code == 200, mat.text
        assert mat.json()["num_samples"] == 3
        assert "clinical_normalized_match" in mat.json()["metrics"]

        hf_imp = client.post(
            "/api/tasks/import",
            json={"source": "hf:medorg/demo_qa", "limit": 2},
        )
        assert hf_imp.status_code == 200, hf_imp.text
        assert hf_imp.json()["num_samples"] == 2
        assert (tmp_path / hf_imp.json()["path"]).is_file()

    # Local discovery with mocked AsyncClient transport
    def _mock_local_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "11434/api/tags" in url:
            return httpx.Response(200, json={"models": [{"name": "llama3.1:8b"}]})
        return httpx.Response(503, json={"error": "offline"})

    orig_async_init = httpx.AsyncClient.__init__

    def _patched_async_init(self: httpx.AsyncClient, *args: Any, **kwargs: Any) -> None:
        if kwargs.get("transport") is None:
            kwargs["transport"] = httpx.MockTransport(_mock_local_handler)
        orig_async_init(self, *args, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", _patched_async_init)

    with client:
        disc = client.get("/api/byok/discover-local")
        assert disc.status_code == 200, disc.text
        eps = {ep["provider"]: ep for ep in disc.json()["endpoints"]}
        assert eps["ollama"]["reachable"] is True
        assert eps["ollama"]["models"][0]["id"] == "llama3.1:8b"
        assert eps["ollama"]["models"][0]["input_usd_per_1m"] == 0.0

    # CLI commands `eval-studio import` and `eval-studio discover`
    runner = CliRunner()
    cli_imp = runner.invoke(
        cli_app,
        ["import", "starter:clinical_mcqa", "--output-dir", str(tmp_path / "cli_tasks")],
    )
    assert cli_imp.exit_code == 0, cli_imp.output
    assert "IMPORTED:" in cli_imp.output

    cli_disc = runner.invoke(cli_app, ["discover", "--timeout", "0.2"])
    assert cli_disc.exit_code == 0, cli_disc.output
    assert "Discovered" in cli_disc.output
