"""Layout- and table-aware document parsing for Markdown, text, and PDF papers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from eval_studio.paper.schema import PaperChunk, PaperTable, ParsedPaperDocument

_PAGE_MARKER_RE = re.compile(r"^\[PAGE\s+(\d+)\]\s*$", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PLAIN_SECTION_RE = re.compile(
    r"^(Abstract|Introduction|Background|Methods|Materials and Methods|"
    r"Results|Discussion|Limitations|Conclusion|Conclusions)\s*:?\s*$",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(r"^(?:Table|TABLE)\s+(\d+|[A-Z]\d*)[\.:]?\s*(.*)$")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")


def _split_pipe_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _is_separator_row(line: str) -> bool:
    if "|" not in line:
        return False
    cells = _split_pipe_row(line)
    if not cells or all(not c for c in cells):
        return False
    return all(bool(_SEPARATOR_CELL_RE.match(c.replace(" ", ""))) for c in cells if c)


def _format_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    if not headers and not rows:
        return ""
    col_count = max([len(headers), *(len(r) for r in rows)], default=0)
    norm_headers = headers + [""] * max(0, col_count - len(headers))
    lines = [
        "| " + " | ".join(norm_headers) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in rows:
        padded = row + [""] * max(0, col_count - len(row))
        lines.append("| " + " | ".join(padded[:col_count]) + " |")
    return "\n".join(lines)


def _extract_markdown_tables_and_chunks(text: str) -> ParsedPaperDocument:
    lines = text.splitlines()
    tables: list[PaperTable] = []
    chunks: list[PaperChunk] = []

    current_page = 1
    max_page = 1
    current_section = "Body"
    prose_buf: list[str] = []
    chunk_idx = 0
    table_counter = 0

    def flush_prose() -> None:
        nonlocal chunk_idx
        body = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if not body:
            return
        chunk_idx += 1
        chunks.append(
            PaperChunk(
                chunk_id=f"chunk_{chunk_idx:04d}",
                section=current_section,
                page=current_page,
                kind="prose",
                text=body,
                table_id=None,
            )
        )

    i = 0
    last_caption = ""
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        page_match = _PAGE_MARKER_RE.match(stripped)
        if page_match:
            flush_prose()
            current_page = max(1, int(page_match.group(1)))
            max_page = max(max_page, current_page)
            i += 1
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            flush_prose()
            current_section = heading_match.group(2).strip()
            prose_buf.append(line)
            i += 1
            continue

        if _PLAIN_SECTION_RE.match(stripped):
            flush_prose()
            current_section = stripped.rstrip(":").strip()
            prose_buf.append(line)
            i += 1
            continue

        if _CAPTION_RE.match(stripped):
            last_caption = stripped

        # Detect Markdown pipe table: header row + separator row
        if (
            "|" in stripped
            and i + 1 < len(lines)
            and _is_separator_row(lines[i + 1].strip())
        ):
            flush_prose()
            headers = _split_pipe_row(stripped)
            i += 2
            rows: list[list[str]] = []
            while i < len(lines):
                row_line = lines[i].strip()
                if not row_line or "|" not in row_line or _PAGE_MARKER_RE.match(row_line):
                    break
                if _is_separator_row(row_line):
                    i += 1
                    continue
                rows.append(_split_pipe_row(row_line))
                i += 1

            table_counter += 1
            table_id = f"Table_{table_counter}"
            caption = last_caption
            last_caption = ""
            table_md = _format_markdown_table(headers, rows)
            tables.append(
                PaperTable(
                    table_id=table_id,
                    caption=caption,
                    headers=headers,
                    rows=rows,
                    page=current_page,
                    markdown=table_md,
                )
            )
            chunk_idx += 1
            table_text = f"{caption}\n{table_md}".strip() if caption else table_md
            chunks.append(
                PaperChunk(
                    chunk_id=f"chunk_{chunk_idx:04d}",
                    section=current_section,
                    page=current_page,
                    kind="table",
                    text=table_text,
                    table_id=table_id,
                )
            )
            continue

        prose_buf.append(line)
        i += 1

    flush_prose()
    return ParsedPaperDocument(
        text=text,
        tables=tables,
        chunks=chunks,
        page_count=max_page,
    )


def _extract_pdf_with_pdfplumber(path: Path) -> ParsedPaperDocument | None:
    try:
        import pdfplumber  # type: ignore[import-not-found]
    except ImportError:
        return None

    pages_text: list[str] = []
    tables: list[PaperTable] = []
    chunks: list[PaperChunk] = []
    table_counter = 0
    chunk_idx = 0

    with pdfplumber.open(str(path)) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            raw_text = (page.extract_text() or "").strip()
            pages_text.append(f"[PAGE {page_idx}]\n{raw_text}")
            if raw_text:
                chunk_idx += 1
                chunks.append(
                    PaperChunk(
                        chunk_id=f"chunk_{chunk_idx:04d}",
                        section=f"Page {page_idx}",
                        page=page_idx,
                        kind="prose",
                        text=raw_text,
                        table_id=None,
                    )
                )
            for raw_table in page.extract_tables() or []:
                cleaned_rows = [
                    [str(cell or "").strip() for cell in row]
                    for row in raw_table
                    if row and any(str(cell or "").strip() for cell in row)
                ]
                if not cleaned_rows:
                    continue
                table_counter += 1
                table_id = f"Table_{table_counter}"
                headers = cleaned_rows[0]
                data_rows = cleaned_rows[1:] if len(cleaned_rows) > 1 else []
                table_md = _format_markdown_table(headers, data_rows)
                tables.append(
                    PaperTable(
                        table_id=table_id,
                        caption=f"Page {page_idx} {table_id}",
                        headers=headers,
                        rows=data_rows,
                        page=page_idx,
                        markdown=table_md,
                    )
                )
                chunk_idx += 1
                chunks.append(
                    PaperChunk(
                        chunk_id=f"chunk_{chunk_idx:04d}",
                        section=f"Page {page_idx}",
                        page=page_idx,
                        kind="table",
                        text=table_md,
                        table_id=table_id,
                    )
                )

    return ParsedPaperDocument(
        text="\n\n".join(pages_text),
        tables=tables,
        chunks=chunks,
        page_count=max(1, len(pages_text)),
    )


def _extract_pdf_with_fitz(path: Path) -> ParsedPaperDocument | None:
    try:
        import fitz  # type: ignore[import-not-found]
    except ImportError:
        return None

    doc: Any = fitz.open(str(path))
    pages_text: list[str] = []
    for page_idx, page in enumerate(doc, start=1):
        blocks = page.get_text("blocks") or []
        blocks_sorted = sorted(blocks, key=lambda b: (round(float(b[1]), 1), round(float(b[0]), 1)))
        page_text = "\n".join(str(b[4]).strip() for b in blocks_sorted if str(b[4]).strip())
        pages_text.append(f"[PAGE {page_idx}]\n{page_text}")
    combined = "\n\n".join(pages_text)
    return _extract_markdown_tables_and_chunks(combined)


def _extract_pdf_with_pypdf(path: Path) -> ParsedPaperDocument | None:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError:
        return None

    reader = PdfReader(str(path))
    pages_text: list[str] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        pages_text.append(f"[PAGE {page_idx}]\n{page_text}")
    combined = "\n\n".join(pages_text)
    return _extract_markdown_tables_and_chunks(combined)


def parse_paper_layout(path: Path) -> ParsedPaperDocument:
    """Parse a Markdown, text, or PDF paper into prose chunks and structured tables."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        for extractor in (
            _extract_pdf_with_pdfplumber,
            _extract_pdf_with_fitz,
            _extract_pdf_with_pypdf,
        ):
            parsed = extractor(path)
            if parsed is not None:
                return parsed
        raise ImportError(
            "PDF extraction requires optional extra evaluation-studio[pdf] "
            "(install with: pip install 'evaluation-studio[pdf]' / pypdf)."
        )

    text = path.read_text(encoding="utf-8")
    return _extract_markdown_tables_and_chunks(text)


def parse_paper_text_layout(text: str) -> ParsedPaperDocument:
    """Parse raw Markdown/plain text into layout-aware chunks and tables."""
    return _extract_markdown_tables_and_chunks(text)
