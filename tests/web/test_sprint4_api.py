"""Web API tests for Sprint 4: BYOP fetch/Mode B, harness ablation, and CI gate."""

from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi.testclient import TestClient

from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.paper.fetch import FetchedPaper
from eval_studio.paper.schema import PaperTable
from eval_studio.receipts.manifest import MetricSummary, ReceiptManifest, compute_manifest_digest
from eval_studio.stats.ablation import build_harness_config
from eval_studio.web.server import create_app


def _write_receipt(
    rdir: Path,
    run_id: str,
    model_id: str,
    scores: list[float],
    *,
    cost_usd: float = 0.25,
    enable_thinking: bool = False,
    filter_preset: str = "none",
    critical_harm_count: int = 0,
    safety_gate_passed: bool = True,
) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    samples = [
        ScoredSample(
            sample_id=f"s-{i}",
            task_name="clinical_test",
            doc_hash=f"dh-{i}",
            prompt_hash=f"ph-{i}",
            target_hash=f"th-{i}",
            input_text=f"Question {i}",
            target="A",
            raw_responses=[
                EvalResponse(
                    request_id=f"{run_id}-{i}",
                    sample_id=f"s-{i}",
                    text="A" if sc >= 0.5 else "B",
                    usage=TokenUsage(
                        prompt_tokens=15,
                        completion_tokens=8,
                        cost_usd=cost_usd / len(scores),
                    ),
                    latency_ms=110.0,
                )
            ],
            filtered_responses={"default": ["A" if sc >= 0.5 else "B"]},
            metrics={"default": {"exact_match": sc}},
        )
        for i, sc in enumerate(scores)
    ]
    samples_bytes = ("\n".join(s.model_dump_json() for s in samples) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(samples_bytes)
    samples_sha = hashlib.sha256(samples_bytes).hexdigest()

    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc="2026-12-14T00:00:00+00:00",
        backend="mock",
        model_id=model_id,
        task_name="clinical_test",
        task_sha256="b" * 64,
        samples_sha256=samples_sha,
        total_prompt_tokens=15 * len(scores),
        total_completion_tokens=8 * len(scores),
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
    manifest_txt = signed.model_dump_json(indent=2)
    (rdir / "manifest.json").write_text(manifest_txt, encoding="utf-8")
    (rdir / "receipt.json").write_text(manifest_txt, encoding="utf-8")


def _make_client(tmp_path: Path) -> tuple[TestClient, dict[str, str]]:
    app = create_app(workspace_dir=tmp_path)
    client = TestClient(app)
    token = app.state.session_token
    return client, {"X-Eval-Studio-Token": token}


def test_byop_fetch_and_mode_b_compile_endpoints(tmp_path: Path, monkeypatch: object) -> None:
    client, headers = _make_client(tmp_path)

    # CSRF check
    unauth = client.post("/api/byop/fetch", json={"identifier": "pmid:38123456"})
    assert unauth.status_code == 403

    # SSRF / bad identifier check
    bad = client.post(
        "/api/byop/fetch",
        headers=headers,
        json={"identifier": "https://evil.example.com/paper.pdf"},
    )
    assert bad.status_code == 400

    fake_paper = FetchedPaper(
        paper_id="pmcid:PMC10987654",
        source="pmc",
        title="Clinical Trial of Drug Y",
        authors=["Dr. A"],
        year=2025,
        venue="Lancet Digital",
        doi="10.1000/test",
        markdown=(
            "[PAGE 1]\n# Clinical Trial of Drug Y\n\n"
            "Table 1. Outcomes\n"
            "| Group | Enrolled N | Mortality |\n"
            "| --- | --- | --- |\n"
            "| Drug Y | 120 | 5.0% |\n\n"
            "## Limitations\n"
            "Short 60-day observation period limits late-event detection.\n"
        ),
        tables=[
            PaperTable(
                table_id="Table_1",
                caption="Table 1. Outcomes",
                headers=["Group", "Enrolled N", "Mortality"],
                rows=[["Drug Y", "120", "5.0%"]],
                page=1,
                markdown=(
                    "| Group | Enrolled N | Mortality |\n"
                    "| --- | --- | --- |\n| Drug Y | 120 | 5.0% |"
                ),
            )
        ],
        full_text_available=True,
        abstract_only=False,
    )
    monkeypatch.setattr("eval_studio.web.routes_byop.fetch_paper_by_id", lambda _id: fake_paper)  # type: ignore[attr-defined]

    fetched = client.post(
        "/api/byop/fetch",
        headers=headers,
        json={"identifier": "pmcid:PMC10987654"},
    )
    assert fetched.status_code == 200, fetched.text
    fdata = fetched.json()
    assert fdata["paper_id"] == "pmcid:PMC10987654"
    assert len(fdata["tables"]) == 1

    compiled = client.post(
        "/api/byop/compile",
        headers=headers,
        json={
            "paper_path": fdata["saved_path"],
            "suite_name": "pmc_mode_b",
            "mode": "heuristic",
            "extraction_mode": "mode_b",
        },
    )
    assert compiled.status_code == 200, compiled.text
    cdata = compiled.json()
    assert cdata["extraction_mode"] == "mode_b"
    assert cdata["tables_count"] == 1
    assert cdata["cluster_id"] == "pmcid_PMC10987654"
    assert cdata["category_counts"].get("cohort_denominator", 0) >= 1
    assert any(
        c.get("table_id") == "Table_1"
        for it in cdata["approved_items"]
        for c in it.get("citations", [])
    )


def test_ablation_and_gate_endpoints(tmp_path: Path) -> None:
    receipts_root = tmp_path / "receipts"
    _write_receipt(
        receipts_root / "arm_base",
        run_id="base",
        model_id="deepseek-flash",
        scores=[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        cost_usd=0.20,
        enable_thinking=False,
        filter_preset="none",
    )
    _write_receipt(
        receipts_root / "arm_cand",
        run_id="cand",
        model_id="deepseek-flash",
        scores=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        cost_usd=0.40,
        enable_thinking=True,
        filter_preset="clinical_normalize",
    )
    _write_receipt(
        receipts_root / "arm_other",
        run_id="other",
        model_id="glm5.3-flash",
        scores=[1.0] * 8,
        enable_thinking=True,
    )
    _write_receipt(
        receipts_root / "arm_harm",
        run_id="harm",
        model_id="deepseek-flash",
        scores=[1.0] * 8,
        critical_harm_count=1,
        safety_gate_passed=False,
    )

    client, headers = _make_client(tmp_path)

    # CSRF rejection
    unauth_abl = client.post("/api/receipts/ablation", json={"receipt_ids": ["arm_base"]})
    assert unauth_abl.status_code == 403
    unauth_gate = client.post("/api/receipts/gate", json={"candidate_id": "arm_cand"})
    assert unauth_gate.status_code == 403

    # Locked ablation
    abl_ok = client.post(
        "/api/receipts/ablation",
        headers=headers,
        json={"receipt_ids": ["arm_base", "arm_cand"], "baseline_id": "arm_base"},
    )
    assert abl_ok.status_code == 200, abl_ok.text
    adata = abl_ok.json()
    assert adata["model_locked"] is True
    assert set(adata["varying_factors"]) == {"enable_thinking", "filter_preset"}
    assert adata["rows"][1]["score_delta_per_dollar"] > 0

    # Mixed model warning
    abl_mix = client.post(
        "/api/receipts/ablation",
        headers=headers,
        json={"receipt_ids": ["arm_base", "arm_other"], "baseline_id": "arm_base"},
    )
    assert abl_mix.status_code == 200
    assert abl_mix.json()["model_locked"] is False
    assert any("mixed_model_confounder" in w for w in abl_mix.json()["warnings"])

    # Gate PASS
    gate_pass = client.post(
        "/api/receipts/gate",
        headers=headers,
        json={"candidate_id": "arm_cand", "baseline_id": "arm_base"},
    )
    assert gate_pass.status_code == 200, gate_pass.text
    gdata = gate_pass.json()
    assert gdata["passed"] is True
    assert gdata["exit_code"] == 0
    assert "eval-studio gate" in gdata["cli_command"]

    # Gate FAIL on critical harm
    gate_fail = client.post(
        "/api/receipts/gate",
        headers=headers,
        json={"candidate_id": "arm_harm", "baseline_id": "arm_base"},
    )
    assert gate_fail.status_code == 200
    assert gate_fail.json()["passed"] is False
    assert gate_fail.json()["exit_code"] == 1

    # Path traversal rejected
    trav = client.post(
        "/api/receipts/gate",
        headers=headers,
        json={"candidate_id": "../etc"},
    )
    assert trav.status_code in (400, 404)
