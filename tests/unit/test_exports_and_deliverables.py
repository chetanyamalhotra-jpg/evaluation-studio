"""Unit tests for publication tables, offline HTML report, OSF ZIP bundle, and CLI."""

from __future__ import annotations

import hashlib
import io
import re
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_studio.cache.triage_store import TriageStore
from eval_studio.cli.app import app
from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.exports import (
    build_comparison_tables,
    build_reproducibility_bundle,
    build_standalone_html_report,
    escape_latex,
)
from eval_studio.receipts.manifest import (
    MetricSummary,
    ReceiptManifest,
    compute_manifest_digest,
)


def _create_receipt(
    receipt_dir: Path,
    *,
    run_id: str,
    model_id: str,
    scores: list[float],
    reportable: bool = True,
    audit_flags: list[str] | None = None,
    prompt_prefix: str = "Clinical Q",
    resp_text: str = "Answer",
    trace: str | None = None,
) -> Path:
    receipt_dir.mkdir(parents=True, exist_ok=True)
    samples: list[ScoredSample] = []
    for i, sc in enumerate(scores):
        samples.append(
            ScoredSample(
                sample_id=f"s-{i}",
                task_name="clinical_bench",
                input_text=f"{prompt_prefix} {i}",
                target="Gold",
                raw_responses=[
                    EvalResponse(
                        request_id=f"req-{i}",
                        sample_id=f"s-{i}",
                        model_id=model_id,
                        backend="mock",
                        text=resp_text if sc == 1.0 else "Wrong",
                        reasoning_trace=trace,
                        latency_ms=25.0 + i,
                        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
                    )
                ],
                filtered_responses={"default": [resp_text if sc == 1.0 else "Wrong"]},
                metrics={"default": {"exact_match": sc}},
                doc_hash=f"dh-{i}",
            )
        )
    samples_text = "\n".join(s.model_dump_json() for s in samples) + "\n"
    (receipt_dir / "samples.jsonl").write_text(samples_text, encoding="utf-8")
    samples_sha = hashlib.sha256(samples_text.encode("utf-8")).hexdigest()

    mean_val = sum(scores) / len(scores)
    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc="2026-12-14T00:00:00Z",
        backend="mock",
        model_id=model_id,
        task_name="clinical_bench",
        task_sha256="tsha123",
        samples_sha256=samples_sha,
        total_prompt_tokens=10 * len(scores),
        total_completion_tokens=5 * len(scores),
        total_cost_usd=0.012,
        reproduce_command=(
            f"eval-studio run --task tasks/clin.yaml --model mock --model-id {model_id}"
        ),
        metrics={
            "exact_match": MetricSummary(
                value=mean_val,
                stderr=0.05,
                n_samples=len(scores),
                bootstrap_iters=100,
                unresolved=False,
            )
        },
        audit_flags=list(audit_flags or []),
        reportable=reportable,
    )
    manifest.manifest_sha256 = compute_manifest_digest(manifest)
    (receipt_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (receipt_dir / "report.md").write_text(f"# Receipt {run_id}\n", encoding="utf-8")
    return receipt_dir


def test_escape_latex_handles_all_special_characters() -> None:
    raw = r"a\b & c% $d #e _f {g} ~h ^i"
    escaped = escape_latex(raw)
    assert r"\textbackslash{}" in escaped
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"\$" in escaped
    assert r"\#" in escaped
    assert r"\_" in escaped
    assert r"\{" in escaped
    assert r"\}" in escaped
    assert r"\textasciitilde{}" in escaped
    assert r"\textasciicircum{}" in escaped


def test_tables_and_unreportable_exclusion_and_opt_in(tmp_path: Path) -> None:
    r_a = _create_receipt(
        tmp_path / "r_a",
        run_id="run-a",
        model_id="model_alpha_v1",
        scores=[1.0, 0.0, 1.0, 0.0],
    )
    r_b = _create_receipt(
        tmp_path / "r_b",
        run_id="run-b",
        model_id="model&beta%2",
        scores=[1.0, 1.0, 1.0, 0.0],
    )
    r_tainted = _create_receipt(
        tmp_path / "r_tainted",
        run_id="run-t",
        model_id="tainted_model",
        scores=[1.0, 1.0, 1.0, 1.0],
        reportable=False,
        audit_flags=["selection_biased_metric_rerun"],
    )

    res = build_comparison_tables([r_a, r_b, r_tainted], baseline_id="r_a")
    assert res.included_receipt_ids == ["r_a", "r_b"]
    assert res.excluded_unreportable_ids == ["r_tainted"]
    assert "tainted_model" not in res.markdown
    assert r"\toprule" in res.latex
    assert r"model\_alpha\_v1" in res.latex
    assert r"model\&beta\%2" in res.latex

    opt_res = build_comparison_tables(
        [r_a, r_tainted],
        baseline_id="r_a",
        include_unreportable=True,
    )
    assert "r_tainted" in opt_res.included_receipt_ids
    assert "EXPLORATORY / SELECTION-BIASED" in opt_res.markdown
    assert "EXPLORATORY / SELECTION-BIASED" in opt_res.latex


def test_standalone_html_report_xss_safe_offline_and_audit_banner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    xss = "</script><img src=x onerror=alert(1)>"
    r_a = _create_receipt(
        tmp_path / "r_a",
        run_id="run-a",
        model_id="model-a",
        scores=[1.0, 0.0],
        prompt_prefix=f"Prompt {xss}",
        resp_text=f"Resp {xss}",
        trace=f"Trace {xss}",
    )
    r_tainted = _create_receipt(
        tmp_path / "r_t",
        run_id="run-t",
        model_id="model-t",
        scores=[1.0, 1.0],
        reportable=False,
        audit_flags=["selection_biased_metric_rerun"],
    )
    store = TriageStore()
    store.set_sample_triage(
        "r_a",
        "s-1",
        tags=["hallucination"],
        note=f"Note {xss} sk-test-1234567890",
    )

    html_doc = build_standalone_html_report(
        [r_a, r_tainted],
        include_unreportable=True,
        triage_store=store,
    )
    # Zero external CDN links
    assert not re.search(r'<(?:script|link)\b[^>]+(?:src|href)=["\']https?://', html_doc, re.I)
    # Unescaped XSS payload must not appear raw
    assert "<img src=x onerror=alert(1)>" not in html_doc
    assert "sk-test-1234567890" not in html_doc
    assert "NON-REPORTABLE / AUDIT WARNING" in html_doc


def test_reproducibility_bundle_contents_and_sha256sums(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    r_a = _create_receipt(tmp_path / "r_a", run_id="run-a", model_id="model-a", scores=[1.0, 0.0])
    r_b = _create_receipt(tmp_path / "r_b", run_id="run-b", model_id="model-b", scores=[1.0, 1.0])
    store = TriageStore()
    store.set_sample_triage("r_a", "s-1", tags=["omission"], note="Missed unit")

    zip_path = tmp_path / "bundle.zip"
    zip_bytes = build_reproducibility_bundle(
        [r_a, r_b],
        out_zip_path=zip_path,
        triage_store=store,
    )
    assert zip_path.is_file()

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        for expected in (
            "README.md",
            "report.html",
            "tables/comparison.md",
            "tables/comparison.tex",
            "triage/annotations.json",
            "triage/annotations.csv",
            "reproduce.sh",
            "reproduce.ps1",
            "BUNDLE_SHA256SUMS.txt",
            "receipts/r_a/manifest.json",
            "receipts/r_b/manifest.json",
        ):
            assert expected in names

        sums_text = zf.read("BUNDLE_SHA256SUMS.txt").decode("utf-8")
        for line in sums_text.strip().splitlines():
            digest, arcname = line.split("  ", 1)
            assert hashlib.sha256(zf.read(arcname)).hexdigest() == digest


def test_cli_export_and_triage_subcommands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    r_a = _create_receipt(tmp_path / "r_a", run_id="run-a", model_id="model-a", scores=[1.0, 0.0])
    runner = CliRunner()

    tag_res = runner.invoke(
        app,
        [
            "triage",
            "tag",
            "--receipt",
            str(r_a),
            "--sample-id",
            "s-1",
            "--tag",
            "formatting",
            "--note",
            "Trailing period",
        ],
    )
    assert tag_res.exit_code == 0, tag_res.output

    list_res = runner.invoke(app, ["triage", "list", "--receipt", str(r_a)])
    assert list_res.exit_code == 0, list_res.output
    assert "formatting" in list_res.output

    slice_res = runner.invoke(
        app,
        [
            "triage",
            "export-slice",
            "--receipt",
            str(r_a),
            "--slug",
            "cli_tagged_slice",
            "--filter",
            "tagged",
            "--tag",
            "formatting",
            "--tasks-dir",
            str(tmp_path / "tasks"),
        ],
    )
    assert slice_res.exit_code == 0, slice_res.output
    assert (tmp_path / "tasks" / "cli_tagged_slice.yaml").is_file()

    out_zip = tmp_path / "cli_bundle.zip"
    exp_res = runner.invoke(
        app,
        [
            "export",
            "--receipts",
            str(r_a),
            "--format",
            "zip",
            "--out",
            str(out_zip),
        ],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert out_zip.is_file()
