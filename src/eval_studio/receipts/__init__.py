"""Portable Eval Receipts: manifest schema, tamper verification, and rendering."""

from eval_studio.receipts.manifest import (
    MetricSummary,
    ReceiptManifest,
    build_reproduce_command,
    compute_manifest_digest,
)
from eval_studio.receipts.render import render_receipt_html, render_receipt_markdown
from eval_studio.receipts.verify import ReceiptVerificationResult, verify_receipt

__all__ = [
    "MetricSummary",
    "ReceiptManifest",
    "ReceiptVerificationResult",
    "build_reproduce_command",
    "compute_manifest_digest",
    "render_receipt_html",
    "render_receipt_markdown",
    "verify_receipt",
]
