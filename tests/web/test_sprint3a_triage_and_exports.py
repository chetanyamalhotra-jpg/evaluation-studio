"""Integration tests for Sprint 3A Web Studio triage, slice export, and deliverables APIs."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.receipts.manifest import (
    MetricSummary,
    ReceiptManifest,
    compute_manifest_digest,
)
from eval_studio.web.server import create_app


def _make_client(tmp_path: Path) -> tuple[TestClient, str]:
    app = create_app(
        workspace_dir=tmp_path,
        receipts_dir=tmp_path / "receipts",
        tasks_dir=tmp_path / "tasks",
        cache_dir=tmp_path / "cache",
        uploads_dir=tmp_path / "uploads" / "papers",
    )
    client = TestClient(app)
    client.headers["X-Eval-Studio-Token"] = app.state.session_token
    return client, str(app.state.session_token)


def _seed_receipt(
    receipts_dir: Path,
    dir_name: str,
    *,
    model_id: str,
    scores: list[tuple[float, float | None]],
    reportable: bool = True,
    audit_flags: list[str] | None = None,
) -> Path:
    rdir = receipts_dir / dir_name
    rdir.mkdir(parents=True, exist_ok=True)
    samples: list[ScoredSample] = []
    for i, (em, judge) in enumerate(scores):
        m_dict: dict[str, float] = {"exact_match": em}
        if judge is not None:
            m_dict["llm_judge"] = judge
        samples.append(
            ScoredSample(
                sample_id=f"s-{i}",
                task_name="clin_triage",
                input_text=f"Question {i}",
                target="Gold",
                raw_responses=[
                    EvalResponse(
                        request_id=f"req-{i}",
                        sample_id=f"s-{i}",
                        model_id=model_id,
                        backend="mock",
                        text="Gold" if em == 1.0 else "Alt",
                        latency_ms=20.0 + (500.0 if i == len(scores) - 1 else 0.0),
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                    )
                ],
                filtered_responses={"default": ["Gold" if em == 1.0 else "Alt"]},
                metrics={"default": m_dict},
                doc_hash=f"dh-{i}",
            )
        )
    samples_txt = "\n".join(s.model_dump_json() for s in samples) + "\n"
    (rdir / "samples.jsonl").write_text(samples_txt, encoding="utf-8")
    samples_sha = hashlib.sha256(samples_txt.encode("utf-8")).hexdigest()

    em_mean = sum(s[0] for s in scores) / len(scores)
    metrics = {
        "exact_match": MetricSummary(
            value=em_mean,
            stderr=0.05,
            n_samples=len(scores),
            bootstrap_iters=100,
        )
    }
    if any(s[1] is not None for s in scores):
        j_vals = [s[1] for s in scores if s[1] is not None]
        metrics["llm_judge"] = MetricSummary(
            value=sum(j_vals) / len(j_vals),
            stderr=0.05,
            n_samples=len(j_vals),
            bootstrap_iters=100,
        )

    manifest = ReceiptManifest(
        run_id=f"run-{dir_name}",
        created_at_utc="2026-12-14T00:00:00Z",
        backend="mock",
        model_id=model_id,
        task_name="clin_triage",
        task_sha256="tsha",
        samples_sha256=samples_sha,
        total_prompt_tokens=10 * len(scores),
        total_completion_tokens=5 * len(scores),
        total_cost_usd=0.01,
        reproduce_command=f"eval-studio run --task tasks/t.yaml --model mock --model-id {model_id}",
        metrics=metrics,
        reportable=reportable,
        audit_flags=list(audit_flags or []),
    )
    manifest.manifest_sha256 = compute_manifest_digest(manifest)
    (rdir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return rdir


def test_triage_crud_filtered_pagination_and_slice_exports(tmp_path: Path) -> None:
    receipts_dir = tmp_path / "receipts"
    _seed_receipt(
        receipts_dir,
        "r_a",
        model_id="model_a",
        scores=[(1.0, 1.0), (0.0, 0.9), (0.0, 0.0)],
    )
    _seed_receipt(
        receipts_dir,
        "r_b",
        model_id="model_b",
        scores=[(0.0, 0.0), (1.0, 1.0), (0.0, 0.0)],
    )
    client, _ = _make_client(tmp_path)

    with client:
        # CSRF check: missing token -> 403
        no_tok = client.put(
            "/api/receipts/r_a/samples/s-1/triage",
            json={"tags": ["formatting"], "note": "Period mismatch"},
            headers={"X-Eval-Studio-Token": ""},
        )
        assert no_tok.status_code == 403

        # Valid triage PUT
        put_res = client.put(
            "/api/receipts/r_a/samples/s-1/triage",
            json={"tags": ["formatting", "custom-check"], "note": "Period mismatch"},
        )
        assert put_res.status_code == 200, put_res.text
        assert put_res.json()["tag_counts"] == {"custom-check": 1, "formatting": 1}

        # Triage summary
        sum_res = client.get("/api/receipts/r_a/triage/summary")
        assert sum_res.status_code == 200, sum_res.text
        fc = sum_res.json()["filter_counts"]
        assert fc["all"] == 3
        assert fc["judge_pass_exact_fail"] == 1
        assert fc["tagged"] == 1

        # Filtered streaming samples
        filt = client.get(
            "/api/receipts/r_a/samples?triage_filter=judge_pass_exact_fail"
        )
        assert filt.status_code == 200, filt.text
        assert filt.json()["total"] == 1
        assert filt.json()["samples"][0]["sample_id"] == "s-1"
        assert "s-1" in filt.json()["triage_by_sample"]

        # Single-receipt BYOT slice export + traversal guard
        bad_slug = client.post(
            "/api/receipts/r_a/export-slice",
            json={"slug": "../evil", "triage_filter": "judge_pass_exact_fail"},
        )
        assert bad_slug.status_code == 422

        slice_res = client.post(
            "/api/receipts/r_a/export-slice",
            json={"slug": "fmt_slice", "triage_filter": "judge_pass_exact_fail"},
        )
        assert slice_res.status_code == 200, slice_res.text
        assert slice_res.json()["num_samples"] == 1
        assert (tmp_path / slice_res.json()["task_path"]).is_file()

        # Pairwise BYOT slice export
        pair_res = client.post(
            "/api/compare/export-slice",
            json={
                "baseline_id": "r_a",
                "challenger_id": "r_b",
                "slug": "disagree_slice",
                "pairwise_filter": "disagreements",
            },
        )
        assert pair_res.status_code == 200, pair_res.text
        assert pair_res.json()["num_samples"] == 2
        assert (tmp_path / pair_res.json()["task_path"]).is_file()


def test_export_tables_html_bundle_and_unreportable_guard(tmp_path: Path) -> None:
    receipts_dir = tmp_path / "receipts"
    _seed_receipt(receipts_dir, "r_clean", model_id="model_a", scores=[(1.0, None), (0.0, None)])
    _seed_receipt(
        receipts_dir,
        "r_biased",
        model_id="model_biased",
        scores=[(1.0, None), (1.0, None)],
        reportable=False,
        audit_flags=["selection_biased_metric_rerun"],
    )
    client, _ = _make_client(tmp_path)

    with client:
        # Rejects non-reportable receipt by default (400)
        blocked = client.post(
            "/api/exports/tables",
            json={"receipt_ids": ["r_clean", "r_biased"], "include_unreportable": False},
        )
        assert blocked.status_code == 400

        # Path traversal receipt ID rejected (400)
        bad_rid = client.post(
            "/api/exports/tables",
            json={"receipt_ids": ["../r_clean"]},
        )
        assert bad_rid.status_code == 400

        # Missing CSRF token -> 403
        no_tok = client.post(
            "/api/exports/bundle",
            json={"receipt_ids": ["r_clean"]},
            headers={"X-Eval-Studio-Token": ""},
        )
        assert no_tok.status_code == 403

        # Opt-in include_unreportable=True succeeds with warning
        tables = client.post(
            "/api/exports/tables",
            json={"receipt_ids": ["r_clean", "r_biased"], "include_unreportable": True},
        )
        assert tables.status_code == 200, tables.text
        assert "EXPLORATORY / SELECTION-BIASED" in tables.json()["markdown"]
        assert r"\toprule" in tables.json()["latex"]

        html_resp = client.post(
            "/api/exports/html",
            json={"receipt_ids": ["r_clean"]},
        )
        assert html_resp.status_code == 200
        assert "attachment;" in html_resp.headers["content-disposition"]
        assert b"Evaluation Studio Offline Report" in html_resp.content

        zip_resp = client.post(
            "/api/exports/bundle",
            json={"receipt_ids": ["r_clean"]},
        )
        assert zip_resp.status_code == 200
        assert "attachment;" in zip_resp.headers["content-disposition"]
        with zipfile.ZipFile(io.BytesIO(zip_resp.content), "r") as zf:
            assert "BUNDLE_SHA256SUMS.txt" in zf.namelist()
            assert "report.html" in zf.namelist()
