"""Web API tests for UX Phase 2: Ablation Sweep Launcher & Extended Compare/Export payloads."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from fastapi.testclient import TestClient

from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.receipts.manifest import MetricSummary, ReceiptManifest, compute_manifest_digest
from eval_studio.stats.ablation import build_harness_config
from eval_studio.web.server import create_app


def _seed_receipt(
    rdir: Path,
    *,
    run_id: str,
    model_id: str,
    scores: list[float],
    categories: list[str],
    cost_usd: float,
    latency_ms: float,
    system_prompt: str,
    judge_rubric: str = "Standard clinical rubric.",
) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    samples: list[ScoredSample] = []
    for i, (sc, cat) in enumerate(zip(scores, categories, strict=True)):
        samples.append(
            ScoredSample(
                sample_id=f"s-{i}",
                task_name="clin_phase2",
                input_text=f"Clinical case {i}",
                target="Pass",
                raw_responses=[
                    EvalResponse(
                        request_id=f"{run_id}-{i}",
                        sample_id=f"s-{i}",
                        text="Pass" if sc >= 0.5 else "Fail",
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5, cost_usd=0.01),
                        latency_ms=latency_ms,
                    )
                ],
                filtered_responses={"default": ["Pass" if sc >= 0.5 else "Fail"]},
                metrics={"default": {"exact_match": sc, "llm_judge": sc}},
                metadata={"category": cat},
            )
        )
    samples_bytes = ("\n".join(s.model_dump_json() for s in samples) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(samples_bytes)
    samples_sha = hashlib.sha256(samples_bytes).hexdigest()

    hcfg = build_harness_config(
        model_id=model_id,
        system_prompt=system_prompt,
        prompt_template="Case: {{input_text}}",
        judge_rubric=judge_rubric,
    )
    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc="2026-12-14T12:00:00+00:00",
        backend="mock",
        model_id=model_id,
        task_name="clin_phase2",
        task_sha256="a" * 64,
        samples_sha256=samples_sha,
        total_cost_usd=cost_usd,
        metrics={
            "exact_match": MetricSummary(
                value=sum(scores) / len(scores),
                stderr=0.05,
                n_samples=len(scores),
                bootstrap_iters=100,
                unresolved=False,
            )
        },
        harness_config=hcfg,
    )
    digest = compute_manifest_digest(manifest)
    manifest = manifest.model_copy(update={"manifest_sha256": digest})
    (rdir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (rdir / "report.md").write_text("# Report\n", encoding="utf-8")


def test_ablation_sweep_api_csrf_cap_and_execution(tmp_path: Path) -> None:
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(parents=True)
    (tasks_dir / "ds.jsonl").write_text(
        '{"sample_id": "q1", "input_text": "2+2?", "target": "4"}\n'
        '{"sample_id": "q2", "input_text": "3+3?", "target": "6"}\n',
        encoding="utf-8",
    )
    (tasks_dir / "smoke.yaml").write_text(
        "name: smoke_ablate\n"
        "dataset_path: ds.jsonl\n"
        "output_type: generate_until\n"
        "doc_to_text: 'Q: {{input_text}}'\n"
        "metrics: [exact_match]\n",
        encoding="utf-8",
    )

    app = create_app(workspace_dir=tmp_path, cache_dir=tmp_path / "cache")
    with TestClient(app) as client:
        token = app.state.session_token
        headers = {"X-Eval-Studio-Token": token}

        # CSRF check: missing token returns 403
        unauth = client.post(
            "/api/runs/ablate/estimate",
            json={"task_path": "tasks/smoke.yaml"},
        )
        assert unauth.status_code == 403

        # Arm cap check: >16 arms returns 422
        too_many = client.post(
            "/api/runs/ablate/estimate",
            headers=headers,
            json={
                "task_path": "tasks/smoke.yaml",
                "thinking_values": [False, True],
                "reasoning_efforts": ["low", "medium", "high"],
                "filter_presets": ["none", "clinical_normalize"],
                "few_shot_values": [0, 1],
            },
        )
        assert too_many.status_code == 422

        # Valid 2-arm estimate
        est = client.post(
            "/api/runs/ablate/estimate",
            headers=headers,
            json={
                "task_path": "tasks/smoke.yaml",
                "thinking_values": [False],
                "filter_presets": ["none", "clinical_normalize"],
                "max_cost_usd": 1.0,
            },
        )
        assert est.status_code == 200
        assert est.json()["n_arms"] == 2
        assert len(est.json()["arms_preview"]) == 2

        # Launch 2-arm sweep
        launch = client.post(
            "/api/runs/ablate",
            headers=headers,
            json={
                "task_path": "tasks/smoke.yaml",
                "thinking_values": [False],
                "filter_presets": ["none", "clinical_normalize"],
                "max_cost_usd": 1.0,
                "ablation_group_id": "sweep-unit-test",
            },
        )
        assert launch.status_code == 200
        run_id = launch.json()["run_id"]
        assert launch.json()["ablation_group_id"] == "sweep-unit-test"

        # Poll status until completed
        final_status = None
        for _ in range(150):
            st = client.get(f"/api/runs/{run_id}").json()
            if st["status"] in ("completed", "failed", "budget_exceeded"):
                final_status = st
                break
            time.sleep(0.05)

        assert final_status is not None
        assert final_status["status"] == "completed"
        assert len(final_status["receipt_ids"]) == 2

        # Workspace overview auto-groups the sweep
        ov = client.get("/api/workspace/overview").json()
        ablation_groups = [g for g in ov["run_groups"] if g["group_type"] == "ablation"]
        assert any(
            g["label"] == "sweep-unit-test" and len(g["receipt_ids"]) == 2
            for g in ablation_groups
        )


def test_extended_compare_ablation_and_export_calibration(tmp_path: Path) -> None:
    r_base = tmp_path / "receipts" / "r_base"
    r_cand = tmp_path / "receipts" / "r_cand"
    _seed_receipt(
        r_base,
        run_id="r_base",
        model_id="m-base",
        scores=[1.0, 0.0, 0.0, 0.0],
        categories=["cardiology", "cardiology", "pharmacology", "pharmacology"],
        cost_usd=0.05,
        latency_ms=100.0,
        system_prompt="Line 1\nOld instruction",
    )
    _seed_receipt(
        r_cand,
        run_id="r_cand",
        model_id="m-cand",
        scores=[1.0, 1.0, 1.0, 0.0],
        categories=["cardiology", "cardiology", "pharmacology", "pharmacology"],
        cost_usd=0.02,
        latency_ms=40.0,
        system_prompt="Line 1\nNew clinical instruction",
    )

    app = create_app(workspace_dir=tmp_path, cache_dir=tmp_path / "cache")
    client = TestClient(app)
    headers = {"X-Eval-Studio-Token": app.state.session_token}

    # Record clinician verdicts on r_cand
    for sid, verdict in [("s-0", "pass"), ("s-1", "pass"), ("s-2", "pass"), ("s-3", "fail")]:
        rev = client.put(
            f"/api/receipts/r_cand/samples/{sid}/review",
            headers=headers,
            json={"human_verdict": verdict},
        )
        assert rev.status_code == 200

    cmp_res = client.post(
        "/api/receipts/compare",
        headers=headers,
        json={"receipt_ids": ["r_base", "r_cand"], "baseline_id": "r_base", "bootstrap_iters": 100},
    )
    assert cmp_res.status_code == 200
    body = cmp_res.json()
    assert body["pareto_frontier"] is not None
    assert len(body["pareto_frontier"]["cost_frontier"]) == 2
    assert body["subgroup_matrix"]["detected_field"] == "category"
    assert body["subgroup_matrix"]["categories"] == ["cardiology", "pharmacology"]
    assert len(body["prompt_rubric_diffs"]) == 1
    assert body["prompt_rubric_diffs"][0]["has_changes"] is True

    cand_run = next(r for r in body["runs"] if r["receipt_id"] == "r_cand")
    assert cand_run["clinician_calibration"] is not None
    assert cand_run["clinician_calibration"]["graded_count"] == 4

    abl_res = client.post(
        "/api/receipts/ablation",
        headers=headers,
        json={"receipt_ids": ["r_base", "r_cand"], "baseline_id": "r_base"},
    )
    assert abl_res.status_code == 200
    assert len(abl_res.json()["prompt_rubric_diffs"]) == 1

    tbl_res = client.post(
        "/api/exports/tables",
        headers=headers,
        json={"receipt_ids": ["r_base", "r_cand"], "baseline_id": "r_base"},
    )
    assert tbl_res.status_code == 200
    assert "Bias-Corr. Acc (AC1)" in tbl_res.json()["markdown"]
