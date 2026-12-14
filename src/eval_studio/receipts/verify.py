"""Cryptographic integrity and secret-redaction audit for Portable Eval Receipts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from eval_studio.gateway.secrets import contains_secret
from eval_studio.receipts.manifest import ReceiptManifest, compute_manifest_digest


@dataclass
class ReceiptVerificationResult:
    """Outcome of `eval-studio verify-receipt`."""

    valid: bool
    errors: list[str] = field(default_factory=list)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_receipt(
    receipt_dir: Path,
    *,
    task_path: Path | None = None,
    source_paper_path: Path | None = None,
) -> ReceiptVerificationResult:
    """Verify manifest, receipt.json, samples.jsonl, task YAML, source paper, and secret hygiene."""
    errors: list[str] = []
    manifest_path = receipt_dir / "manifest.json"
    receipt_json_path = receipt_dir / "receipt.json"
    samples_path = receipt_dir / "samples.jsonl"

    if not manifest_path.is_file():
        return ReceiptVerificationResult(valid=False, errors=[f"Missing {manifest_path}"])

    raw_manifest = manifest_path.read_text(encoding="utf-8")
    if contains_secret(raw_manifest):
        errors.append("Secret leak detected in manifest.json.")

    try:
        manifest = ReceiptManifest.model_validate_json(raw_manifest)
    except Exception as exc:
        return ReceiptVerificationResult(valid=False, errors=[f"Invalid manifest.json: {exc}"])

    expected_digest = compute_manifest_digest(manifest)
    if manifest.manifest_sha256 != expected_digest:
        errors.append(
            f"Manifest SHA-256 mismatch: expected {expected_digest}, got {manifest.manifest_sha256}"
        )

    if receipt_json_path.is_file():
        raw_receipt = receipt_json_path.read_text(encoding="utf-8")
        if contains_secret(raw_receipt):
            errors.append("Secret leak detected in receipt.json.")
        try:
            if json.loads(raw_receipt) != json.loads(raw_manifest):
                errors.append("receipt.json differs from manifest.json (tampering detected).")
        except Exception as exc:
            errors.append(f"Invalid receipt.json: {exc}")

    if not samples_path.is_file():
        errors.append(f"Missing {samples_path}")
    else:
        raw_samples = samples_path.read_bytes()
        if contains_secret(raw_samples.decode("utf-8", errors="replace")):
            errors.append("Secret leak detected in samples.jsonl.")
        actual_samples_hash = _sha256_bytes(raw_samples)
        if actual_samples_hash != manifest.samples_sha256:
            errors.append(
                f"Samples SHA-256 mismatch: expected {manifest.samples_sha256}, "
                f"got {actual_samples_hash}"
            )

    # Check report artifacts for secret leaks if present
    for report_name in ("report.md", "report.html"):
        report_path = receipt_dir / report_name
        if report_path.is_file() and contains_secret(report_path.read_text(encoding="utf-8")):
            errors.append(f"Secret leak detected in {report_name}.")

    # Verify task YAML hash if provided or recorded path exists on disk
    resolved_task = task_path or (Path(manifest.task_path) if manifest.task_path else None)
    if resolved_task is not None:
        if not resolved_task.is_file():
            if task_path is not None:
                errors.append(f"Task YAML file not found: {resolved_task}")
        else:
            actual_task_hash = _sha256_bytes(resolved_task.read_bytes())
            if actual_task_hash != manifest.task_sha256:
                errors.append(
                    f"Task YAML SHA-256 mismatch for {resolved_task}: "
                    f"expected {manifest.task_sha256}, got {actual_task_hash}"
                )

    # Verify source paper hash if provided or recorded path exists on disk
    resolved_paper = source_paper_path or (
        Path(manifest.source_paper_path) if manifest.source_paper_path else None
    )
    if manifest.source_paper_sha256 is not None and resolved_paper is not None:
        if not resolved_paper.is_file():
            if source_paper_path is not None:
                errors.append(f"Source paper file not found: {resolved_paper}")
        else:
            actual_paper_hash = _sha256_bytes(resolved_paper.read_bytes())
            if actual_paper_hash != manifest.source_paper_sha256:
                errors.append(
                    f"Source paper SHA-256 mismatch for {resolved_paper}: "
                    f"expected {manifest.source_paper_sha256}, got {actual_paper_hash}"
                )

    return ReceiptVerificationResult(valid=len(errors) == 0, errors=errors)
