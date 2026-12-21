"""Web API tests for UX Phase 1: workspace overview, task health, and clinician review."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.receipts.manifest import MetricSummary, ReceiptManifest, compute_manifest_digest
from eval_studio.web.server import create_app


def _seed_receipt(
    rdir: Path,
    *,
    run_id: str,
    task_name: str,
    model_id: str,
    scores: list[float],
    judge_scores: list[float],
    safety_gate_passed: bool = True,
    critical_harm_count: int = 0,
    split_indices: set[int] | None = None,
    ablation_group_id: str | None = None,
) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    splits = split_indices or set()
    samples = []
    for i, (sc, jsc) in enumerate(zip(scores, judge_scores, strict=True)):
        samples.append(
            ScoredSample(
                sample_id=f"s-{i}",
                task_name=task_name,
                doc_hash=f"dh-{i}",
                prompt_hash=f"ph-{i}",
                target_hash=f"th-{i}",
                input_text=f"Clinical case {i}",
                target="Pass",
                raw_responses=[
                    EvalResponse(
                        request_id=f"{run_id}-{i}",
                        sample_id=f"s-{i}",
                        text="Pass" if sc >= 0.5 else "Fail",
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, cost_usd=0.01),
                        latency_ms=100.0,
                    )
                ],
                filtered_responses={"default": ["Pass" if sc >= 0.5 else "Fail"]},
                metrics={"default": {"exact_match": sc, "llm_judge": jsc}},
                metadata={"needs_human_review": i in splits},
            )
        )
    samples_bytes = ("\n".join(s.model_dump_json() for s in samples) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(samples_bytes)
    samples_sha = hashlib.sha256(samples_bytes).hexdigest()

    redacted_cfg = {"ablation_group_id": ablation_group_id} if ablation_group_id else {}
    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        backend="mock",
        model_id=model_id,
        task_name=task_name,
        task_sha256="c" * 64,
        samples_sha256=samples_sha,
        total_prompt_tokens=10 * len(scores),
        total_completion_tokens=5 * len(scores),
        total_cost_usd=0.01 * len(scores),
        redacted_config=redacted_cfg,
        metrics={
            "exact_match": MetricSummary(
                value=sum(scores) / len(scores),
                stderr=0.05,
                n_samples=len(scores),
                bootstrap_iters=100,
                unresolved=False,
            ),
            "llm_judge": MetricSummary(
                value=sum(judge_scores) / len(judge_scores),
                stderr=0.05,
                n_samples=len(scores),
                bootstrap_iters=100,
                unresolved=False,
            ),
        },
        critical_harm_count=critical_harm_count,
        safety_gate_passed=safety_gate_passed,
    )
    digest = compute_manifest_digest(manifest)
    signed = manifest.model_copy(update={"manifest_sha256": digest})
    txt = signed.model_dump_json(indent=2)
    (rdir / "manifest.json").write_text(txt, encoding="utf-8")
    (rdir / "receipt.json").write_text(txt, encoding="utf-8")


def test_workspace_overview_task_health_and_clinician_calibration(tmp_path: Path) -> None:
    receipts_dir = tmp_path / "receipts"
    _seed_receipt(
        receipts_dir / "r_safe",
        run_id="r1",
        task_name="medqa",
        model_id="deepseek-flash",
        scores=[1.0, 1.0, 0.0, 0.0],
        judge_scores=[1.0, 1.0, 0.0, 1.0],
        split_indices={2, 3},
        ablation_group_id="think-sweep-1",
    )
    _seed_receipt(
        receipts_dir / "r_harm",
        run_id="r2",
        task_name="medqa",
        model_id="glm5.3-flash",
        scores=[1.0, 0.0, 0.0, 0.0],
        judge_scores=[1.0, 0.0, 0.0, 0.0],
        safety_gate_passed=False,
        critical_harm_count=1,
        ablation_group_id="think-sweep-1",
    )

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "data.csv").write_text(
        "question,target\nWhat is normal BP?,120/80 mmHg\nWhat is normal BP?,120/80 mmHg\n",
        encoding="utf-8",
    )
    (tasks_dir / "demo.yaml").write_text(
        "name: demo\n"
        "dataset_path: data.csv\n"
        "output_type: generate_until\n"
        'doc_to_text: "{{ question }}"\n'
        'doc_to_target: "{{ target }}"\n'
        "metrics: [exact_match]\n",
        encoding="utf-8",
    )

    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    headers = {"X-Eval-Studio-Token": app.state.session_token}

    # 1. Task health & column inspection
    health_res = client.get("/api/byot/tasks/tasks/demo.yaml/health")
    assert health_res.status_code == 200, health_res.text
    hdata = health_res.json()
    assert hdata["total_samples"] == 2
    assert hdata["duplicate_prompt_count"] == 1
    assert hdata["recommend_clinical_normalize"] is True

    # CSRF check on inspect-columns
    unauth_insp = client.post(
        "/api/byot/inspect-columns",
        files={"file": ("sample.csv", b"question,answer\nQ1,A1\n", "text/csv")},
    )
    assert unauth_insp.status_code == 403

    insp_res = client.post(
        "/api/byot/inspect-columns",
        headers=headers,
        files={"file": ("sample.csv", b"question,answer\nQ1,A1\n", "text/csv")},
    )
    assert insp_res.status_code == 200
    assert insp_res.json()["prompt_col"] == "question"
    assert insp_res.json()["reference_col"] == "answer"

    # 2. Clinician review CSRF + live Rogan-Gladen calibration
    unauth_rev = client.put(
        "/api/receipts/r_safe/samples/s-0/review",
        json={"human_verdict": "pass"},
    )
    assert unauth_rev.status_code == 403

    for sid, verdict in [("s-0", "pass"), ("s-1", "pass"), ("s-2", "fail"), ("s-3", "fail")]:
        rev = client.put(
            f"/api/receipts/r_safe/samples/{sid}/review",
            headers=headers,
            json={"human_verdict": verdict, "human_note": f"checked {sid}"},
        )
        assert rev.status_code == 200, rev.text

    cal = client.get("/api/receipts/r_safe/calibration")
    assert cal.status_code == 200
    cdata = cal.json()
    assert cdata["graded_count"] == 4
    assert cdata["split_count"] == 2
    assert cdata["gwets_ac1"] is not None
    assert cdata["sensitivity"] == 1.0
    assert cdata["rogan_gladen_accuracy"] is not None

    # Queue filtering & attached reviews
    q_splits = client.get("/api/receipts/r_safe/samples?queue=needs_human_review")
    assert q_splits.status_code == 200
    assert q_splits.json()["total"] == 2
    assert q_splits.json()["reviews_by_sample"]["s-2"]["human_verdict"] == "fail"

    # 3. Workspace overview auto-grouping
    ov = client.get("/api/workspace/overview")
    assert ov.status_code == 200, ov.text
    odata = ov.json()
    assert odata["total_runs_7d"] == 2
    assert len(odata["safety_gate_failures"]) == 1
    assert odata["safety_gate_failures"][0]["receipt_id"] == "r_harm"
    assert len(odata["run_groups"]) == 1
    assert odata["run_groups"][0]["group_type"] == "ablation"
    assert set(odata["run_groups"][0]["receipt_ids"]) == {"r_safe", "r_harm"}
