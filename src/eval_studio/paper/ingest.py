"""Unified paper ingestion entrypoint for Markdown, text, PDF, and fetched papers."""

from __future__ import annotations

from pathlib import Path

from eval_studio.paper.layout import parse_paper_layout
from eval_studio.paper.schema import ParsedPaperDocument


def ingest_paper(source_path: Path) -> ParsedPaperDocument:
    """Load and parse a paper file into layout-aware chunks and structured tables."""
    return parse_paper_layout(source_path)
