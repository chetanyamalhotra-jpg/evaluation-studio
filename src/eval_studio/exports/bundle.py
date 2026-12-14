"""Verifiable OSF-ready reproducibility ZIP bundle exporter."""

from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from eval_studio.cache.triage_store import TriageStore
from eval_studio.exports.html_report import build_standalone_html_report
from eval_studio.exports.tables import build_comparison_tables, load_receipts_for_export
from eval_studio.gateway.secrets import contains_secret, redact_secrets

_SAFE_ARC_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_arc_part(name: str) -> str:
    cleaned = _SAFE_ARC_RE.sub("_", Path(name).name.strip()).strip("._")
    return cleaned or "item"


def _assert_clean_text(arcname: str, text: str) -> bytes:
    redacted = redact_secrets(text)
    if contains_secret(redacted):
        raise ValueError(f"Secret leakage detected in bundle entry '{arcname}'.")
    return redacted.encode("utf-8")


def build_reproducibility_bundle(
    receipt_dirs: Sequence[Path],
    *,
    out_zip_path: Path | None = None,
    baseline_id: str | None = None,
    metrics: Sequence[str] | None = None,
    include_unreportable: bool = False,
    triage_store: TriageStore | None = None,
    cluster_by: str | None = None,
    bootstrap_mode: Literal["auto", "iid", "cluster"] = "auto",
    ablation_mode: bool = False,
    gate_report: Any | None = None,
) -> bytes:
    """Create a tamper-verifiable OSF reproducibility .zip archive with BUNDLE_SHA256SUMS.txt."""
    loaded, excluded_ids, warnings = load_receipts_for_export(
        receipt_dirs,
        include_unreportable=include_unreportable,
    )
    store = triage_store or TriageStore()
    table_res = build_comparison_tables(
        receipt_dirs,
        baseline_id=baseline_id,
        metrics=metrics,
        include_unreportable=include_unreportable,
        cluster_by=cluster_by,
        bootstrap_mode=bootstrap_mode,
        ablation_mode=ablation_mode,
        gate_report=gate_report,
        triage_store=store,
    )
    html_report = build_standalone_html_report(
        receipt_dirs,
        baseline_id=baseline_id,
        metrics=metrics,
        include_unreportable=include_unreportable,
        triage_store=store,
        cluster_by=cluster_by,
        bootstrap_mode=bootstrap_mode,
        ablation_mode=ablation_mode,
        gate_report=gate_report,
    )
    receipt_ids = [b.receipt_id for b in loaded]

    entries: dict[str, bytes] = {}

    any_exploratory = any(
        (not b.manifest.reportable) or ("selection_biased_metric_rerun" in b.manifest.audit_flags)
        for b in loaded
    )
    readme_lines = [
        "# Evaluation Studio Reproducibility Bundle",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Primary Metric: `{table_res.primary_metric}`",
        "",
        "## Included Receipts",
        "",
    ]
    for b in loaded:
        gate_str = "PASS" if b.manifest.safety_gate_passed else "FAILED"
        readme_lines.append(
            f"- `{b.receipt_id}` (`{b.manifest.model_id}` on `{b.manifest.task_name}`, "
            f"reportable={b.manifest.reportable}, safety_gate={gate_str}, "
            f"critical_harm={b.manifest.critical_harm_count})"
        )
    if excluded_ids:
        readme_lines.extend(
            [
                "",
                "## Excluded Non-Reportable Receipts",
                "",
                *[f"- `{eid}`" for eid in excluded_ids],
            ]
        )
    if any_exploratory or warnings:
        readme_lines.extend(["", "## Audit Disclosure", ""])
        for w in warnings:
            readme_lines.append(f"- {w}")
    readme_lines.extend(
        [
            "",
            "## Verification",
            "",
            "```bash",
            "sha256sum -c BUNDLE_SHA256SUMS.txt",
            "```",
        ]
    )
    entries["README.md"] = _assert_clean_text("README.md", "\n".join(readme_lines) + "\n")
    entries["report.html"] = _assert_clean_text("report.html", html_report)
    entries["tables/comparison.md"] = _assert_clean_text(
        "tables/comparison.md", table_res.markdown
    )
    entries["tables/comparison.tex"] = _assert_clean_text(
        "tables/comparison.tex", table_res.latex
    )
    entries["triage/annotations.json"] = _assert_clean_text(
        "triage/annotations.json", store.export_triage_json(receipt_ids)
    )
    entries["triage/annotations.csv"] = _assert_clean_text(
        "triage/annotations.csv", store.export_triage_csv(receipt_ids)
    )
    entries["triage/clinician_reviews.json"] = _assert_clean_text(
        "triage/clinician_reviews.json", store.export_clinician_reviews_json(receipt_ids)
    )
    cal_payload = [
        store.get_receipt_calibration_summary(b.receipt_id, b.samples, b.manifest).model_dump(
            mode="json"
        )
        for b in loaded
    ]
    entries["triage/calibration_summary.json"] = _assert_clean_text(
        "triage/calibration_summary.json",
        json.dumps(cal_payload, indent=2, ensure_ascii=False) + "\n",
    )

    sh_lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    ps1_lines = ["$ErrorActionPreference = 'Stop'", ""]
    for b in loaded:
        safe_rid = _safe_arc_part(b.receipt_id)
        for fname in sorted(p.name for p in b.receipt_dir.iterdir() if p.is_file()):
            safe_fname = _safe_arc_part(fname)
            fpath = b.receipt_dir / fname
            arc = f"receipts/{safe_rid}/{safe_fname}"
            if fname.endswith((".json", ".jsonl", ".md", ".html", ".txt", ".yaml", ".yml")):
                entries[arc] = _assert_clean_text(arc, fpath.read_text(encoding="utf-8"))
            else:
                entries[arc] = fpath.read_bytes()
        cmd = redact_secrets(b.manifest.reproduce_command or "").strip()
        if cmd:
            if contains_secret(cmd):
                raise ValueError(
                    f"Secret leakage detected in reproduce_command for {b.receipt_id}."
                )
            sh_lines.append(cmd)
            ps1_lines.append(cmd)

    entries["reproduce.sh"] = _assert_clean_text("reproduce.sh", "\n".join(sh_lines) + "\n")
    entries["reproduce.ps1"] = _assert_clean_text("reproduce.ps1", "\n".join(ps1_lines) + "\n")

    sum_lines = [
        f"{hashlib.sha256(data).hexdigest()}  {arcname}"
        for arcname, data in sorted(entries.items())
    ]
    entries["BUNDLE_SHA256SUMS.txt"] = ("\n".join(sum_lines) + "\n").encode("utf-8")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in sorted(entries.items()):
            zf.writestr(arcname, data)

    zip_bytes = buf.getvalue()
    if out_zip_path is not None:
        out_zip_path.parent.mkdir(parents=True, exist_ok=True)
        out_zip_path.write_bytes(zip_bytes)
    return zip_bytes
