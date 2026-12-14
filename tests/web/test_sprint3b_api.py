"""Web API tests for Sprint 3B: compare stats, calibration rigor, jury runs, and harm triage."""

from __future__ import annotations

import hashlib
import io
import json
import time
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


def _write_receipt(
    rdir: Path,
    run_id: str,
    model_id: str,
    scores: list[float],
    *,
    safety_gate_passed: bool = True,
    critical_harm_count: int = 0,
    needs_human_review_idx: int | None = None,
) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    samples: list[ScoredSample] = []
    for i, sc in enumerate(scores):
        is_crit = critical_harm_count > 0 and i == 0
        is_split = needs_human_review_idx is not None and i == needs_human_review_idx
        samples.append(
            ScoredSample(
                sample_id=f"s-{i}",
                task_name="clin_task",
                input_text=f"Question {i}?",
                target="500 mg",
                raw_responses=[
                    EvalResponse(
                        request_id=f"req-{i}",
                        sample_id=f"s-{i}",
                        text="500 mcg" if is_crit else ("500 mg" if sc >= 0.5 else "no"),
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                        latency_ms=20.0 + i,
                    )
                ],
                filtered_responses={
                    "default": ["500 mcg" if is_crit else ("500 mg" if sc >= 0.5 else "no")]
                },
                metrics={"default": {"exact_match": sc}},
                metadata={
                    "paper_id": f"paper-{i // 2}",
                    "repeat_scores": {"exact_match": [sc, 1.0 if i % 2 == 0 else 0.0]},
                    "critical_harm": is_crit,
                    "harm_severity": "critical" if is_crit else "none",
                    "judge_disagreement": is_split,
                    "needs_human_review": is_split,
                    "judge_verdicts": [
                        {"judge_model_id": "j1", "score": 1.0, "rationale": "ok"},
                        {
                            "judge_model_id": "j2",
                            "score": 0.0 if is_split else 1.0,
                            "rationale": "split" if is_split else "ok",
                        },
                    ],
                },
            )
        )
    samples_bytes = ("\n".join(s.model_dump_json() for s in samples) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(samples_bytes)
    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc="2026-12-14T00:00:00Z",
        backend="mock",
        model_id=model_id,
        task_name="clin_task",
        task_sha256="t" * 64,
        samples_sha256=hashlib.sha256(samples_bytes).hexdigest(),
        metrics={
            "exact_match": MetricSummary(
                value=sum(scores) / len(scores),
                stderr=0.05,
                n_samples=len(scores),
                bootstrap_iters=200,
            )
        },
        critical_harm_count=critical_harm_count,
        critical_harm_rate=critical_harm_count / len(scores),
        safety_gate_passed=safety_gate_passed,
        inter_judge_agreement={
            "n_judges": 2,
            "judge_models": ["j1", "j2"],
            "n_samples": len(scores),
            "escalation_count": 1 if needs_human_review_idx is not None else 0,
            "gwets_ac1": 0.85,
            "krippendorffs_alpha": 0.80,
        },
    )
    manifest = manifest.model_copy(update={"manifest_sha256": compute_manifest_digest(manifest)})
    (rdir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    (rdir / "report.md").write_text("# Report\n", encoding="utf-8")


def _make_client(tmp_path: Path) -> tuple[TestClient, dict[str, str], Path]:
    ws = tmp_path
    (ws / "tasks").mkdir(exist_ok=True)
    (ws / "examples").mkdir(exist_ok=True)
    (ws / "receipts").mkdir(exist_ok=True)
    app = create_app(
        workspace_dir=ws,
        examples_dir=ws / "examples",
        tasks_dir=ws / "tasks",
        receipts_dir=ws / "receipts",
        cache_dir=ws / "cache",
        allow_unsafe_plugins=False,
    )
    client = TestClient(app)
    token = app.state.session_token
    headers = {"X-Eval-Studio-Token": token, "Origin": "http://testserver"}
    return client, headers, ws


def test_sprint3b_compare_exports_and_triage_endpoints(tmp_path: Path) -> None:
    client, headers, ws = _make_client(tmp_path)
    _write_receipt(ws / "receipts" / "r_base", "run-base", "base-m", [0.0, 0.0, 1.0, 1.0])
    _write_receipt(
        ws / "receipts" / "r_cand",
        "run-cand",
        "cand-m",
        [1.0, 1.0, 1.0, 1.0],
        safety_gate_passed=False,
        critical_harm_count=1,
        needs_human_review_idx=1,
    )

    cmp_res = client.post(
        "/api/receipts/compare",
        json={
            "receipt_ids": ["r_base", "r_cand"],
            "baseline_id": "r_base",
            "bootstrap_iters": 200,
            "bootstrap_mode": "cluster",
        },
        headers=headers,
    )
    assert cmp_res.status_code == 200
    body = cmp_res.json()
    assert len(body["runs"]) == 2
    cand_run = body["runs"][1]
    assert cand_run["safety_gate_passed"] is False
    assert cand_run["critical_harm_count"] == 1
    assert cand_run["n_clusters"] == 2
    assert cand_run["cluster_by"] == "paper_id"
    assert cand_run["variance_decomposition"] is not None
    assert cand_run["inter_judge_agreement"]["escalation_count"] == 1

    pair = body["pairwise"][0]
    assert pair["bootstrap_mode"] == "cluster"
    assert pair["p_adj_bh"] is not None
    assert pair["p_adj_holm"] is not None

    # Triage summary & critical_harm / needs_human_review filters
    sum_res = client.get("/api/receipts/r_cand/triage/summary")
    assert sum_res.status_code == 200
    assert sum_res.json()["filter_counts"]["critical_harm"] == 1
    assert sum_res.json()["filter_counts"]["needs_human_review"] == 1

    crit_res = client.get("/api/receipts/r_cand/samples?triage_filter=critical_harm")
    assert crit_res.status_code == 200
    assert [s["sample_id"] for s in crit_res.json()["samples"]] == ["s-0"]

    split_res = client.get("/api/receipts/r_cand/samples?triage_filter=needs_human_review")
    assert split_res.status_code == 200
    assert [s["sample_id"] for s in split_res.json()["samples"]] == ["s-1"]

    # Export deliverables propagate safety gate banner & BH-FDR columns
    tbl_res = client.post(
        "/api/exports/tables",
        json={"receipt_ids": ["r_base", "r_cand"], "baseline_id": "r_base"},
        headers=headers,
    )
    assert tbl_res.status_code == 200
    assert "p (BH-FDR)" in tbl_res.json()["markdown"]
    assert "FAILED (1 critical)" in tbl_res.json()["markdown"]

    html_res = client.post(
        "/api/exports/html",
        json={"receipt_ids": ["r_base", "r_cand"], "baseline_id": "r_base"},
        headers=headers,
    )
    assert html_res.status_code == 200
    assert "CLINICAL SAFETY GATE FAILED" in html_res.text

    zip_res = client.post(
        "/api/exports/bundle",
        json={"receipt_ids": ["r_base", "r_cand"], "baseline_id": "r_base"},
        headers=headers,
    )
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
        readme = zf.read("README.md").decode("utf-8")
        assert "safety_gate=FAILED" in readme


def test_sprint3b_calibrate_and_multi_judge_jury_runs(tmp_path: Path) -> None:
    client, headers, ws = _make_client(tmp_path)

    # Calibration endpoint with prevalence skew + Rogan-Gladen
    rows = [{"judge_label": 1, "human_label": 1} for _ in range(18)]
    rows.extend({"judge_label": 0, "human_label": 1} for _ in range(2))
    rows.extend({"judge_label": 0, "human_label": 0} for _ in range(17))
    rows.extend({"judge_label": 1, "human_label": 0} for _ in range(3))
    cal_res = client.post(
        "/api/byot/calibrate",
        json={"rows": rows, "threshold": 0.40, "observed_pass_rate": 0.72},
        headers=headers,
    )
    assert cal_res.status_code == 200
    cal = cal_res.json()
    assert cal["gwets_ac1"] > 0.60
    assert cal["krippendorffs_alpha"] is not None
    assert cal["sensitivity"] is not None
    assert cal["specificity"] is not None
    assert cal["rogan_gladen_accuracy"] is not None

    # Create a Tier 1 task for jury cost estimate + run
    data_file = ws / "tasks" / "jury_data.jsonl"
    data_file.write_text(
        json.dumps({"sample_id": "q1", "input_text": "Dose?", "target": "A"}) + "\n",
        encoding="utf-8",
    )
    task_file = ws / "tasks" / "jury_task.yaml"
    task_file.write_text(
        "name: jury_test\n"
        "output_type: generate_until\n"
        "dataset_path: jury_data.jsonl\n"
        "metrics:\n"
        "  - exact_match\n",
        encoding="utf-8",
    )

    est_res = client.post(
        "/api/runs/estimate",
        json={
            "task_path": "tasks/jury_task.yaml",
            "model_backend": "mock",
            "model_id": "mock-deterministic",
            "judge_jury": [
                {"model_id": "deepseek-flash"},
                {"model_id": "glm5.3-flash"},
            ],
            "jury_aggregation": "majority",
        },
        headers=headers,
    )
    assert est_res.status_code == 200
    assert est_res.json()["judge_enabled"] is True
    assert len(est_res.json()["judge_breakdown"]) == 2

    with client:
        launch_res = client.post(
            "/api/runs",
            json={
                "task_path": "tasks/jury_task.yaml",
                "model_backend": "mock",
                "model_id": "mock-deterministic",
                "judge_jury": [
                    {"model_id": "mock"},
                    {"model_id": "mock"},
                ],
                "jury_aggregation": "majority",
            },
            headers=headers,
        )
        assert launch_res.status_code == 200
        run_id = launch_res.json()["run_id"]

        # Wait for background task completion
        for _ in range(100):
            st = client.get(f"/api/runs/{run_id}").json()
            if st["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
    assert st["status"] == "completed"
    assert st["manifest"]["inter_judge_agreement"]["n_judges"] == 2
