"""Unit tests for Sprint 3B Stage 1: paired-delta inference, BH-FDR/Holm, cluster bootstrap."""

from __future__ import annotations

import json
from pathlib import Path

from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.exports.html_report import build_standalone_html_report
from eval_studio.exports.tables import build_comparison_tables
from eval_studio.receipts.manifest import (
    MetricSummary,
    ReceiptManifest,
    compute_manifest_digest,
)
from eval_studio.receipts.verify import verify_receipt
from eval_studio.stats.inference import (
    apply_multiplicity_correction,
    benjamini_hochberg,
    cluster_bootstrap_ci,
    compute_repeat_variance_from_samples,
    decompose_repeat_variance,
    detect_cluster_ids,
    holm_bonferroni,
    paired_cluster_bootstrap_test,
)


def test_benjamini_hochberg_and_holm_edge_cases_and_monotonicity() -> None:
    assert benjamini_hochberg([]) == []
    assert holm_bonferroni([]) == []
    assert benjamini_hochberg([0.03]) == [0.03]
    assert holm_bonferroni([0.03]) == [0.03]
    assert benjamini_hochberg([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]

    raw = [0.04, 0.01, 0.01, 0.20]
    res = apply_multiplicity_correction(raw, alpha=0.05)
    # Ties get identical adjusted values
    assert res.p_adj_bh[1] == res.p_adj_bh[2]
    assert res.p_adj_holm[1] == res.p_adj_holm[2]
    # BH <= Holm elementwise
    assert all(b <= h + 1e-12 for b, h in zip(res.p_adj_bh, res.p_adj_holm, strict=True))
    # 0.04 * 4 / 3 = 0.0533 -> flips non-significant under BH!
    assert res.raw_significant[0] is True
    assert res.bh_significant[0] is False
    assert res.multiplicity_flipped[0] is True


def test_cluster_bootstrap_produces_wider_ci_than_iid_on_correlated_clusters() -> None:
    # 4 clusters of 10 identical items each -> strong intra-cluster correlation
    cluster_ids = [f"c{c}" for c in range(4) for _ in range(10)]
    values = [val for c in range(4) for val in ([1.0 if c < 2 else 0.0] * 10)]

    c_res = cluster_bootstrap_ci(values, cluster_ids, bootstrap_iters=1000, seed=42)
    iid_res = cluster_bootstrap_ci(
        values,
        [str(i) for i in range(len(values))],
        bootstrap_iters=1000,
        seed=42,
    )
    assert c_res.clustered is True
    assert c_res.n_clusters == 4
    assert (c_res.ci_high - c_res.ci_low) > (iid_res.ci_high - iid_res.ci_low)
    assert c_res.stderr > iid_res.stderr


def test_paired_cluster_bootstrap_and_noise_floor() -> None:
    a = [0.0] * 10 + [1.0] * 10
    b = [0.0] * 10 + [1.0] * 10
    zero_res = paired_cluster_bootstrap_test(a, b, bootstrap_iters=500, seed=7)
    assert zero_res.mean_delta == 0.0
    assert zero_res.ci_low <= 0.0 <= zero_res.ci_high
    assert zero_res.p_value == 1.0
    assert zero_res.unresolved is True

    # Significant delta masked by large noise_floor -> unresolved=True
    a2 = [0.0] * 20
    b2 = [1.0] * 20
    nf_res = paired_cluster_bootstrap_test(
        a2, b2, bootstrap_iters=500, seed=7, noise_floor=1.5
    )
    assert nf_res.significant is True
    assert nf_res.unresolved is True


def test_repeat_variance_decomposition_and_cluster_detection() -> None:
    # 3 items, 3 repeats each: item 0 always 0, item 1 mixed, item 2 always 1
    rep = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]]
    vd = decompose_repeat_variance(rep)
    assert vd.n_items == 3
    assert vd.mean_repeats == 3.0
    assert vd.within_item_variance > 0.0
    assert vd.between_item_variance > 0.0
    assert 0.0 < vd.icc < 1.0

    samples = [
        ScoredSample(
            sample_id=f"s-{i}",
            task_name="t",
            target="x",
            metadata={"paper_id": f"p-{i // 2}", "repeat_scores": {"exact_match": rep[i % 3]}},
        )
        for i in range(4)
    ]
    cids, key = detect_cluster_ids(samples)
    assert key == "paper_id"
    assert cids == ["p-0", "p-0", "p-1", "p-1"]
    vd2 = compute_repeat_variance_from_samples(samples, "exact_match")
    assert vd2 is not None and vd2.n_items == 4


def _make_receipt(
    rdir: Path,
    run_id: str,
    model_id: str,
    scores: list[float],
    *,
    safety_gate_passed: bool = True,
    critical_harm_count: int = 0,
) -> Path:
    rdir.mkdir(parents=True, exist_ok=True)
    samples: list[ScoredSample] = []
    for i, sc in enumerate(scores):
        samples.append(
            ScoredSample(
                sample_id=f"s-{i}",
                task_name="clin_task",
                input_text=f"Q{i}",
                target="yes",
                raw_responses=[
                    EvalResponse(
                        request_id=f"req-{i}",
                        sample_id=f"s-{i}",
                        text="yes" if sc >= 0.5 else "no",
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                        latency_ms=20.0 + i,
                    )
                ],
                filtered_responses={"default": ["yes" if sc >= 0.5 else "no"]},
                metrics={"default": {"exact_match": sc}},
                metadata={"paper_id": f"paper-{i // 2}"},
            )
        )
    samples_bytes = ("\n".join(s.model_dump_json() for s in samples) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(samples_bytes)
    import hashlib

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
    )
    manifest = manifest.model_copy(update={"manifest_sha256": compute_manifest_digest(manifest)})
    (rdir / "manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return rdir


def test_exports_include_bhdfr_cluster_and_safety_gate_banner(tmp_path: Path) -> None:
    r1 = _make_receipt(tmp_path / "r1", "run-1", "base_model", [0.0, 0.0, 1.0, 1.0])
    r2 = _make_receipt(
        tmp_path / "r2",
        "run-2",
        "cand_model",
        [1.0, 1.0, 1.0, 1.0],
        safety_gate_passed=False,
        critical_harm_count=1,
    )
    assert verify_receipt(r1).valid is True
    assert verify_receipt(r2).valid is True

    tbl = build_comparison_tables([r1, r2], baseline_id="r1", bootstrap_iters=200)
    assert "p (BH-FDR)" in tbl.markdown
    assert "FAILED (1 critical)" in tbl.markdown
    assert r"\toprule" in tbl.latex
    assert r"p_{\text{BH}}" in tbl.latex
    assert tbl.rows[0].bootstrap_mode == "cluster"
    assert tbl.rows[0].n_clusters == 2

    html_doc = build_standalone_html_report([r1, r2], baseline_id="r1")
    assert "CLINICAL SAFETY GATE FAILED" in html_doc
    assert "p (BH-FDR)" in html_doc
