"""Stage 1 BYOP paper parser and candidate item extractor (Markdown/text + optional [pdf])."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Literal

from eval_studio.core.schema import EvalRequest, OutputType
from eval_studio.gateway.base import InferenceGateway
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.paper.ingest import ingest_paper
from eval_studio.paper.schema import (
    Citation,
    ExtractedItem,
    PaperTable,
    VerificationStatus,
)

logger = logging.getLogger(__name__)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PAGE_MARKER_RE = re.compile(r"^\[PAGE\s+(\d+)\]\s*(.*)$", re.IGNORECASE)
_STD_SECTION_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(?:Abstract|Introduction|Background|Methods|Materials and Methods|"
    r"Study Design|Results|Discussion|Limitations|Conclusions?|Tables?|Table\s+\d+|References)"
    r"\b.*$",
    re.IGNORECASE,
)
_STD_SECTION_BARE_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(?:Abstract|Introduction|Background|Methods|Materials and Methods|"
    r"Study Design|Results|Discussion|Limitations|Conclusions?|Tables?|Table\s+\d+|References)"
    r"\s*[:.]?\s*$",
    re.IGNORECASE,
)
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?%?(?:\s*(?:ng/mL|mg/dL|bpm|hours?|patients?))?\b")

_EXTRACTION_SCHEMA_PROMPT = """\
You are a scientific benchmark compiler. Extract self-contained, unambiguous evaluation items \
(claims, methods, quantitative table findings, and limitations) strictly grounded in the source \
paper chunk below.

Rules:
- Every item MUST include at least one verbatim citation with 1-based `page` (use `[PAGE N]` \
markers when present, else 1), exact `section`, and an exact verbatim `quote` substring copied \
character-for-character from the source chunk text.
- Questions MUST NOT leak `reference_answer` verbatim and MUST NOT reference unseen figures/tables.
- Respond ONLY with a single valid JSON object (no markdown fences, no prose) matching this schema:
{{
  "items": [
    {{
      "item_id": "paper-chunk{chunk_idx}-001",
      "question": "Self-contained clinical/scientific question",
      "reference_answer": "Concise gold answer",
      "rubric": "Grading criteria grounded in the citation",
      "category": "claim | method | quantitative_finding | limitation",
      "citations": [
        {{
          "page": 1,
          "section": "Section heading",
          "quote": "Exact verbatim substring from source text"
        }}
      ]
    }}
  ]
}}

Source paper chunk {chunk_idx}/{total_chunks}:
{chunk_text}
"""

_MODE_B_EXTRACTION_PROMPT = """\
You are a rigorous clinical-scientific benchmark auditor (BYOP Mode B). Extract high-rigor \
evaluation items testing claim veracity, cohort denominators/tables, study limitations/caveats, \
and overclaiming traps strictly grounded in the source paper chunk below.

Rules:
- Every item MUST include at least one verbatim citation with 1-based `page`, exact `section`, \
optional `table_id` (e.g. "Table_1" when citing a table), and an exact verbatim `quote` substring \
copied character-for-character from the source prose or table cell/row.
- Do NOT generate trivial copy-paste recall questions. Questions MUST NOT leak `reference_answer`.
- Respond ONLY with a single valid JSON object (no markdown fences, no prose) matching this schema:
{{
  "items": [
    {{
      "item_id": "paper-modeb-chunk{chunk_idx}-001",
      "question": "Rigorous clinical/scientific audit question",
      "reference_answer": "Precise grounded answer",
      "rubric": "Grading criteria specifying exact numbers, denominators, or caveats",
      "category": "claim_veracity | cohort_denominator | limitation_caveat | overclaiming_trap",
      "citations": [
        {{
          "page": 1,
          "section": "Section heading",
          "table_id": null,
          "quote": "Exact verbatim substring from source text or table"
        }}
      ]
    }}
  ]
}}

Source paper chunk {chunk_idx}/{total_chunks}:
{chunk_text}
"""


def read_paper_text(source_path: Path) -> str:
    """Read source paper text from Markdown/text or optional [pdf] extra (with [PAGE N] markers)."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Source paper not found: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix == ".pdf":
        try:
            import pypdf  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "PDF extraction requires optional extra evaluation-studio[pdf] "
                "(install with: pip install 'evaluation-studio[pdf]' / pypdf)."
            ) from exc
        reader = pypdf.PdfReader(str(source_path))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            page_txt = (page.extract_text() or "").strip()
            if page_txt:
                pages.append(f"[PAGE {idx}]\n{page_txt}")
        text = "\n\n".join(pages).strip()
        if not text:
            raise ValueError(f"PDF file contains no extractable text: {source_path}")
        return text

    raw_bytes = source_path.read_bytes()
    if b"\x00" in raw_bytes:
        raise ValueError(f"Corrupt or binary non-text input rejected: {source_path}")
    text = raw_bytes.decode("utf-8").strip()
    if not text:
        raise ValueError(f"Source paper is empty: {source_path}")
    return text


def _is_section_heading(line: str) -> tuple[bool, str, str]:
    """Return (is_heading, clean_section_title, raw_heading_line)."""
    stripped = line.strip()
    if not stripped:
        return False, "", ""
    if m := _HEADING_RE.match(stripped):
        return True, m.group(2).strip(), stripped
    if len(stripped) <= 100 and _STD_SECTION_RE.match(stripped) and (
        not stripped.endswith(".")
        or _STD_SECTION_BARE_RE.match(stripped) is not None
        or ":" in stripped
        or re.match(r"^Table\s+\d+\b", stripped, re.IGNORECASE) is not None
    ):
        return True, stripped.rstrip(":").strip(), stripped
    return False, "", ""


def _make_section_header(
    page: int,
    section: str,
    *,
    cont: bool,
    max_chars: int,
    raw_heading: str = "",
    include_page: bool = True,
) -> str:
    """Build a bounded section header guaranteed to leave room for body content."""
    if max_chars < 20:
        return ""
    max_header_len = max(0, min(max_chars // 2, max_chars - 1))
    page_prefix = f"[PAGE {page}]\n" if include_page else ""

    if cont:
        sec_label = section or "Section"
        prefix = f"{page_prefix}# "
        suffix = " (cont.)\n"
        if len(prefix) + len(sec_label) + len(suffix) > max_header_len:
            avail = max_header_len - len(prefix) - len(suffix)
            if avail > 3:
                sec_label = sec_label[: avail - 3] + "..."
            elif avail > 0:
                sec_label = sec_label[:avail]
            else:
                if page_prefix and len(page_prefix) <= max_header_len:
                    return page_prefix
                return ""
        return f"{prefix}{sec_label}{suffix}"

    if raw_heading:
        header = f"{page_prefix}{raw_heading}\n"
    elif section:
        header = f"{page_prefix}# {section}\n"
    else:
        header = page_prefix

    if len(header) > max_header_len:
        if page_prefix and len(page_prefix) < max_header_len - 4:
            avail = max_header_len - len(page_prefix) - 4
            trimmed = (raw_heading or section)[:avail]
            header = f"{page_prefix}{trimmed}...\n"
        else:
            header = header[:max_header_len].rstrip("\n") + "\n"
            if len(header) > max_header_len:
                header = header[:max_header_len]
    return header


def _trim_overlap_tail(text: str, max_len: int) -> str:
    """Return a clean trailing overlap slice of up to max_len characters."""
    if max_len <= 0 or not text:
        return ""
    if len(text) <= max_len:
        return text
    tail = text[-max_len:]
    if not text[-max_len - 1].isspace():
        ws = re.search(r"\s+", tail)
        if ws and ws.end() < len(tail):
            tail = tail[ws.end() :]
    return tail


def _split_oversized_section(
    page: int,
    section: str,
    raw_heading: str,
    paragraphs: list[str],
    *,
    max_chars: int,
    overlap_chars: int,
    include_page: bool,
) -> list[str]:
    """Split a single oversized section into <= max_chars chunks with overlap."""
    first_header = _make_section_header(
        page,
        section,
        cont=False,
        max_chars=max_chars,
        raw_heading=raw_heading,
        include_page=include_page,
    )
    cont_header = (
        _make_section_header(
            page,
            section,
            cont=True,
            max_chars=max_chars,
            raw_heading="",
            include_page=include_page,
        )
        if (section or include_page)
        else ""
    )
    min_body_budget = max(1, max_chars - max(len(first_header), len(cont_header)))

    pieces: list[tuple[str, str]] = []
    for para in paragraphs:
        if len(para) <= min_body_budget:
            pieces.append((para, "\n\n"))
            continue
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", para) if s]
        if not sentences:
            sentences = [para]
        for s_idx, sent in enumerate(sentences):
            s_sep = "\n\n" if s_idx == 0 else " "
            if len(sent) <= min_body_budget:
                pieces.append((sent, s_sep))
            else:
                for start in range(0, len(sent), min_body_budget):
                    h_sep = s_sep if start == 0 else ""
                    pieces.append((sent[start : start + min_body_budget], h_sep))

    if not pieces:
        return [first_header.rstrip("\n")] if first_header else []

    out_chunks: list[str] = []
    piece_idx = 0
    is_first = True
    overlap_prefix = ""

    while piece_idx < len(pieces):
        header = first_header if is_first else cont_header
        body_budget = max(1, max_chars - len(header))
        body_parts: list[str] = []
        body_len = 0

        if overlap_prefix:
            next_text, next_sep = pieces[piece_idx]
            sep_needed = len(next_sep)
            max_ov = max(0, body_budget - len(next_text) - sep_needed)
            ov = _trim_overlap_tail(overlap_prefix, max_ov)
            if ov:
                body_parts.append(ov)
                body_len = len(ov)

        while piece_idx < len(pieces):
            p_text, p_sep = pieces[piece_idx]
            actual_sep = p_sep if body_parts else ""
            if body_parts and body_len + len(actual_sep) + len(p_text) > body_budget:
                break
            if not body_parts and len(p_text) > body_budget:
                body_parts.append(p_text[:body_budget])
                body_len = body_budget
                pieces[piece_idx] = (p_text[body_budget:], "")
                break
            if body_parts:
                body_parts.append(actual_sep)
            body_parts.append(p_text)
            body_len += len(actual_sep) + len(p_text)
            piece_idx += 1

        chunk_body = "".join(body_parts)
        out_chunks.append(f"{header}{chunk_body}")
        is_first = False
        if overlap_chars > 0 and piece_idx < len(pieces):
            overlap_prefix = _trim_overlap_tail(chunk_body, overlap_chars)
        else:
            overlap_prefix = ""

    return out_chunks


def _chunk_paper_sections(
    text: str,
    *,
    max_chars: int = 12000,
    overlap_chars: int = 400,
) -> list[str]:
    """Split paper text into section- and page-aware chunks with bounded headers and overlap."""
    max_chars = max(1, max_chars)
    overlap_cap = max(0, (max_chars // 2) - 1)
    eff_overlap = max(0, min(overlap_chars, overlap_cap))

    if len(text) <= max_chars:
        return [text]

    has_page_markers = bool(re.search(r"^\[PAGE\s+\d+\]", text, re.MULTILINE | re.IGNORECASE))

    # Parse into (page, section_title, raw_heading, paragraphs)
    blocks: list[tuple[int, str, str, list[str]]] = []
    current_page = 1
    current_section = ""
    current_heading = ""
    current_paras: list[str] = []
    para_lines: list[str] = []

    def _flush_para() -> None:
        if para_lines:
            current_paras.append("\n".join(para_lines))
            para_lines.clear()

    def _flush_block() -> None:
        _flush_para()
        if current_paras or current_heading:
            blocks.append((current_page, current_section, current_heading, list(current_paras)))
            current_paras.clear()

    for raw_line in text.splitlines():
        line_stripped = raw_line.strip()
        if page_match := _PAGE_MARKER_RE.match(line_stripped):
            _flush_block()
            current_page = max(1, int(page_match.group(1)))
            remainder = page_match.group(2).strip()
            if not remainder:
                continue
            raw_line = remainder
            line_stripped = remainder

        is_head, sec_title, raw_head = _is_section_heading(raw_line)
        if is_head:
            _flush_block()
            current_section = sec_title
            current_heading = raw_head
            continue

        if not line_stripped:
            _flush_para()
        else:
            para_lines.append(raw_line)

    _flush_block()

    if not blocks:
        return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]

    chunks: list[str] = []
    pending_chunk = ""

    for page, section, raw_heading, paragraphs in blocks:
        if not paragraphs and raw_heading:
            block_header = _make_section_header(
                page,
                section,
                cont=False,
                max_chars=max_chars,
                raw_heading=raw_heading,
                include_page=has_page_markers,
            )
            block_text = block_header.rstrip("\n")
        else:
            block_header = _make_section_header(
                page,
                section,
                cont=False,
                max_chars=max_chars,
                raw_heading=raw_heading,
                include_page=has_page_markers,
            )
            block_text = f"{block_header}" + "\n\n".join(paragraphs)

        if len(block_text) <= max_chars:
            if pending_chunk and len(pending_chunk) + 2 + len(block_text) <= max_chars:
                pending_chunk = f"{pending_chunk}\n\n{block_text}"
            else:
                if pending_chunk:
                    chunks.append(pending_chunk)
                pending_chunk = block_text
        else:
            if pending_chunk:
                chunks.append(pending_chunk)
                pending_chunk = ""
            chunks.extend(
                _split_oversized_section(
                    page,
                    section,
                    raw_heading,
                    paragraphs,
                    max_chars=max_chars,
                    overlap_chars=eff_overlap,
                    include_page=has_page_markers,
                )
            )

    if pending_chunk:
        chunks.append(pending_chunk)
    return chunks


def _chunk_paper_text(
    text: str,
    *,
    max_chars: int = 12000,
    overlap_chars: int = 0,
) -> list[str]:
    """Split multi-page paper text into section- and paragraph-aligned chunks up to max_chars."""
    return _chunk_paper_sections(text, max_chars=max_chars, overlap_chars=overlap_chars)


def _extract_deterministic_markdown_items(text: str, stem: str) -> list[ExtractedItem]:
    """Deterministically extract citation-grounded items from Markdown/plain text offline."""
    sections: list[tuple[str, list[str]]] = []
    current_section = "Introduction"
    current_lines: list[str] = []

    for line in text.splitlines():
        m = _HEADING_RE.match(line.strip())
        if m:
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = m.group(2).strip()
        elif line.strip():
            current_lines.append(line.strip())
    if current_lines:
        sections.append((current_section, current_lines))

    items: list[ExtractedItem] = []
    idx = 0
    for section_name, lines in sections:
        paragraph = " ".join(lines)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", paragraph)
            if len(s.strip().split()) >= 6
            and not s.strip().casefold().startswith("no quantitative")
        ]
        for sentence in sentences:
            idx += 1
            num_match = _NUMBER_TOKEN_RE.search(sentence)
            if num_match:
                ref_answer = num_match.group(0).strip()
                question = (
                    f"According to {section_name}, what quantitative value is reported "
                    f"regarding the primary finding in item {idx}?"
                )
                category = "quantitative_finding"
            else:
                words = sentence.split()
                ref_answer = " ".join(words[-4:]).rstrip(".!?")
                question = (
                    f"Based on {section_name}, summarize the key clinical claim "
                    f"reported in statement {idx}."
                )
                category = "claim"

            # Ensure question never leaks reference_answer verbatim
            if ref_answer and ref_answer.casefold() in question.casefold():
                question = f"What key finding is reported in {section_name} (item {idx})?"

            items.append(
                ExtractedItem(
                    item_id=f"{stem}-item-{idx:03d}",
                    question=question,
                    reference_answer=ref_answer,
                    rubric=f"Answer must match '{ref_answer}' supported by {section_name}.",
                    category=category,
                    citations=[
                        Citation(
                            page=1,
                            section=section_name,
                            quote=sentence,
                        )
                    ],
                )
            )
    return items


def _strip_markdown_fences(text: str) -> str:
    """Strip complete or unclosed markdown code fences before JSON root detection."""
    stripped = text.strip()
    if not stripped:
        return ""
    if stripped.startswith("```"):
        unwrapped = re.sub(r"^```(?:json)?\s*\n?", "", stripped, count=1, flags=re.IGNORECASE)
        unwrapped = re.sub(r"\n?```\s*$", "", unwrapped, count=1)
        return unwrapped.strip()
    if not (stripped.startswith("{") or stripped.startswith("[")):
        closed = re.search(
            r"```(?:json)?\s*\n?(.*?)\s*```",
            stripped,
            flags=re.DOTALL | re.IGNORECASE,
        )
        if closed:
            return closed.group(1).strip()
        opened = re.search(r"```(?:json)?\s*\n?", stripped, flags=re.IGNORECASE)
        if opened:
            return stripped[opened.end() :].strip()
    return stripped


def _recover_complete_item_dicts(candidate: str) -> list[dict[str, Any]]:
    """Recover all complete JSON item dicts inside an 'items' array via brace matching."""
    items_match = re.search(r'"items"\s*:\s*\[', candidate)
    if items_match:
        pos = items_match.end()
    else:
        list_match = re.search(r"\[\s*\{", candidate)
        if not list_match:
            return []
        pos = list_match.start() + 1

    recovered: list[dict[str, Any]] = []
    in_string = False
    escape = False
    depth = 0
    obj_start: int | None = None

    for idx in range(pos, len(candidate)):
        ch = candidate[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue

        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                obj_start = idx
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and obj_start is not None:
                    snippet = candidate[obj_start : idx + 1]
                    obj_start = None
                    try:
                        parsed = json.loads(snippet)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        recovered.append(parsed)
        elif ch == "]" and depth == 0:
            break

    return recovered


def _extract_deterministic_mode_b_items(
    text: str,
    tables: list[PaperTable],
    stem: str,
    *,
    paper_id: str,
) -> list[ExtractedItem]:
    """Deterministically extract Mode B (claims, denominators, limitations, traps) offline."""
    items: list[ExtractedItem] = []
    idx = 0

    for table in tables:
        if not table.rows:
            continue
        for r_idx, row in enumerate(table.rows, start=1):
            non_empty = [c.strip() for c in row if c.strip()]
            if len(non_empty) < 2:
                continue
            label = non_empty[0]
            val = non_empty[1]
            quote_line = f"| {' | '.join(row)} |"
            if quote_line not in table.markdown:
                quote_line = val
            idx += 1
            items.append(
                ExtractedItem(
                    item_id=f"{stem}-modeb-{idx:03d}",
                    question=(
                        f"In {table.table_id}, what cohort denominator or outcome value is "
                        f"reported for '{label}'?"
                    ),
                    reference_answer=val,
                    rubric=(
                        f"Answer must accurately report '{val}' from "
                        f"{table.table_id} row {r_idx}."
                    ),
                    category="cohort_denominator",
                    paper_id=paper_id,
                    cluster_id=paper_id,
                    citations=[
                        Citation(
                            page=table.page,
                            section=table.caption or table.table_id,
                            table_id=table.table_id,
                            quote=quote_line if quote_line in table.markdown else non_empty[1],
                        )
                    ],
                )
            )

    current_section = "Body"
    for line in text.splitlines():
        stripped = line.strip()
        if m := _HEADING_RE.match(stripped):
            current_section = m.group(2).strip()
            continue
        if len(stripped.split()) < 6 or stripped.startswith("|"):
            continue
        lowered_sec = current_section.casefold()
        if (
            "limitation" in lowered_sec
            or "caveat" in lowered_sec
            or "exclusion" in stripped.casefold()
        ):
            idx += 1
            words = stripped.split()
            ref_answer = " ".join(words[-5:]).rstrip(".!?")
            items.append(
                ExtractedItem(
                    item_id=f"{stem}-modeb-{idx:03d}",
                    question=(
                        f"What key methodological boundary or caveat is noted in {current_section} "
                        f"(audit item {idx})?"
                    ),
                    reference_answer=ref_answer,
                    rubric=f"Must identify the limitation/caveat grounded in {current_section}.",
                    category="limitation_caveat",
                    paper_id=paper_id,
                    cluster_id=paper_id,
                    citations=[Citation(page=1, section=current_section, quote=stripped)],
                )
            )
        elif _NUMBER_TOKEN_RE.search(stripped):
            num_match = _NUMBER_TOKEN_RE.search(stripped)
            if not num_match:
                continue
            ref_answer = num_match.group(0).strip()
            idx += 1
            items.append(
                ExtractedItem(
                    item_id=f"{stem}-modeb-{idx:03d}",
                    question=(
                        f"Verify the quantitative effect or sample count reported in "
                        f"{current_section} (audit item {idx})."
                    ),
                    reference_answer=ref_answer,
                    rubric=f"Must state '{ref_answer}' without overclaiming causality.",
                    category="claim_veracity",
                    paper_id=paper_id,
                    cluster_id=paper_id,
                    citations=[Citation(page=1, section=current_section, quote=stripped)],
                )
            )

    if not items:
        return _extract_deterministic_markdown_items(text, stem)
    return items


def _entries_to_extracted_items(raw_items: list[Any]) -> list[ExtractedItem]:
    """Convert raw parsed item dicts into ExtractedItem models, preserving uncited items."""
    results: list[ExtractedItem] = []
    for i, entry in enumerate(raw_items):
        if not isinstance(entry, dict):
            continue
        raw_cites = entry.get("citations") or []
        parsed_cites: list[Citation] = []
        if isinstance(raw_cites, list):
            for c in raw_cites:
                if isinstance(c, dict):
                    try:
                        parsed_cites.append(Citation.model_validate(c))
                    except Exception:
                        continue
        if parsed_cites:
            results.append(
                ExtractedItem(
                    item_id=str(entry.get("item_id") or f"item-{i + 1:03d}"),
                    question=str(entry.get("question", "")),
                    reference_answer=str(entry.get("reference_answer", "")),
                    rubric=str(entry.get("rubric", "")),
                    category=str(entry.get("category", "claim")),
                    choices=[str(x) for x in (entry.get("choices") or [])],
                    citations=parsed_cites,
                )
            )
        else:
            # Preserve uncited items via model_construct so Stage 2 gate audits & rejects them
            results.append(
                ExtractedItem.model_construct(
                    item_id=str(entry.get("item_id") or f"item-{i + 1:03d}"),
                    question=str(entry.get("question", "")),
                    reference_answer=str(entry.get("reference_answer", "")),
                    rubric=str(entry.get("rubric", "")),
                    category=str(entry.get("category", "claim")),
                    choices=[str(x) for x in (entry.get("choices") or [])],
                    citations=[],
                    verification_status=VerificationStatus.PENDING,
                    verification_notes="",
                    item_sha256=None,
                )
            )
    return results


def _parse_gateway_items(raw_text: str) -> list[ExtractedItem]:
    cleaned = _strip_markdown_fences(raw_text)
    if not cleaned:
        raise ValueError(
            redact_secrets(
                f"Failed to parse extraction JSON from gateway output. Preview: {raw_text[:240]}"
            )
        )

    decoder = json.JSONDecoder()
    data: Any = None
    parsed_ok = False
    try:
        data = json.loads(cleaned)
        parsed_ok = True
    except json.JSONDecodeError:
        # Locate JSON root avoiding prose brackets such as [PAGE 1]
        root_candidates: list[int] = []
        if items_root := re.search(r'\{\s*"items"\s*:', cleaned):
            root_candidates.append(items_root.start())
        if brace_root := re.search(r"\{", cleaned):
            root_candidates.append(brace_root.start())
        if list_root := re.search(r"\[\s*\{", cleaned):
            root_candidates.append(list_root.start())

        for start_idx in root_candidates:
            try:
                data, _ = decoder.raw_decode(cleaned[start_idx:])
                parsed_ok = True
                break
            except json.JSONDecodeError:
                continue

    if parsed_ok:
        if isinstance(data, list):
            return _entries_to_extracted_items(data)
        if isinstance(data, dict):
            raw_items = data.get("items")
            if raw_items is None:
                raw_items = []
            if isinstance(raw_items, list):
                return _entries_to_extracted_items(raw_items)

    recovered = _recover_complete_item_dicts(cleaned)
    if recovered:
        logger.warning(
            "Recovered %d item(s) from truncated/malformed JSON payload.",
            len(recovered),
        )
        return _entries_to_extracted_items(recovered)

    raise ValueError(
        redact_secrets(
            f"Failed to parse extraction JSON from gateway output. Preview: {raw_text[:240]}"
        )
    )


def _deduplicate_items(items: list[ExtractedItem]) -> list[ExtractedItem]:
    """Deduplicate items across chunks by normalized (question, reference_answer)."""
    deduped: list[ExtractedItem] = []
    seen_idx: dict[tuple[str, str], int] = {}
    used_ids: set[str] = set()

    for item in items:
        key = (
            item.question.strip().casefold(),
            item.reference_answer.strip().casefold(),
        )
        if key in seen_idx:
            idx = seen_idx[key]
            existing = deduped[idx]
            existing_cites = list(existing.citations)
            cite_keys = {(c.page, c.section, c.quote) for c in existing_cites}
            added = False
            for c in item.citations:
                ck = (c.page, c.section, c.quote)
                if ck not in cite_keys:
                    cite_keys.add(ck)
                    existing_cites.append(c)
                    added = True
            if added:
                if not existing.citations and existing_cites:
                    deduped[idx] = ExtractedItem(
                        item_id=existing.item_id,
                        question=existing.question,
                        reference_answer=existing.reference_answer,
                        rubric=existing.rubric,
                        category=existing.category,
                        choices=list(existing.choices),
                        citations=existing_cites,
                        verification_status=existing.verification_status,
                        verification_notes=existing.verification_notes,
                        item_sha256=existing.item_sha256,
                    )
                else:
                    deduped[idx] = existing.model_copy(update={"citations": existing_cites})
            continue

        item_id = item.item_id
        if item_id in used_ids:
            suffix = 2
            while f"{item.item_id}-dup{suffix}" in used_ids:
                suffix += 1
            item_id = f"{item.item_id}-dup{suffix}"
            item = item.model_copy(update={"item_id": item_id})
        used_ids.add(item_id)
        seen_idx[key] = len(deduped)
        deduped.append(item)

    return deduped


class PaperExtractor:
    """Extracts grounded candidate items with mandatory page/section citations."""

    def __init__(
        self,
        extractor_model: str = "mock-extractor",
        *,
        gateway: InferenceGateway | None = None,
        chunk_max_chars: int = 12000,
        chunk_overlap_chars: int = 400,
    ) -> None:
        self.extractor_model = extractor_model
        self.gateway = gateway
        self.chunk_max_chars = max(1000, chunk_max_chars)
        self.chunk_overlap_chars = max(
            0, min(chunk_overlap_chars, max(0, (self.chunk_max_chars // 2) - 1))
        )

    def extract_from_path(
        self,
        source_path: Path,
        *,
        extraction_mode: Literal["mode_a", "mode_b"] = "mode_a",
        paper_id: str | None = None,
    ) -> list[ExtractedItem]:
        """Parse PDF/Markdown and extract candidate items across all paper chunks."""
        parsed = ingest_paper(source_path)
        text = parsed.text
        resolved_paper_id = paper_id or source_path.stem
        is_mode_b = extraction_mode == "mode_b"

        if self.gateway is not None:
            if parsed.chunks:
                raw_blocks: list[str] = []
                for c in parsed.chunks:
                    prefix = f"[PAGE {c.page}]\n## {c.section}"
                    if c.table_id:
                        prefix += f" ({c.table_id})"
                    raw_blocks.append(f"{prefix}\n{c.text}")
                chunks = []
                buf = ""
                for blk in raw_blocks:
                    if len(blk) > self.chunk_max_chars:
                        if buf:
                            chunks.append(buf)
                            buf = ""
                        chunks.extend(
                            _chunk_paper_sections(
                                blk,
                                max_chars=self.chunk_max_chars,
                                overlap_chars=self.chunk_overlap_chars,
                            )
                        )
                    elif buf and len(buf) + 2 + len(blk) <= self.chunk_max_chars:
                        buf = f"{buf}\n\n{blk}"
                    else:
                        if buf:
                            chunks.append(buf)
                        buf = blk
                if buf:
                    chunks.append(buf)
            else:
                chunks = _chunk_paper_sections(
                    text,
                    max_chars=self.chunk_max_chars,
                    overlap_chars=self.chunk_overlap_chars,
                )
            prompt_tmpl = _MODE_B_EXTRACTION_PROMPT if is_mode_b else _EXTRACTION_SCHEMA_PROMPT
            total_chunks = len(chunks)
            chunk_reqs = [
                EvalRequest(
                    request_id=f"extract-{source_path.stem}-chunk{idx}",
                    sample_id=f"{source_path.stem}-chunk{idx}",
                    task_name="compile_paper",
                    output_type=OutputType.GENERATE_UNTIL,
                    context=prompt_tmpl.format(
                        chunk_idx=idx,
                        total_chunks=total_chunks,
                        chunk_text=chunk,
                    ),
                    generation_kwargs={
                        "max_tokens": 4096,
                        "reasoning_effort": "low",
                        "temperature": 0.0,
                    },
                )
                for idx, chunk in enumerate(chunks, start=1)
            ]
            responses = self.gateway.generate_until(chunk_reqs)
            all_items: list[ExtractedItem] = []
            for resp in responses:
                if resp.thinking_truncated and not (resp.text or "").strip():
                    raise ValueError(
                        "Stage 1 extractor exhausted max_tokens inside reasoning trace "
                        "(thinking_truncated=True); increase max_tokens or lower reasoning_effort."
                    )
                for item in _parse_gateway_items(resp.text or ""):
                    all_items.append(
                        item.model_copy(
                            update={
                                "paper_id": item.paper_id or resolved_paper_id,
                                "cluster_id": item.cluster_id or resolved_paper_id,
                            }
                        )
                    )
            return _deduplicate_items(all_items)

        if is_mode_b:
            return _extract_deterministic_mode_b_items(
                text, parsed.tables, source_path.stem, paper_id=resolved_paper_id
            )
        base_items = _extract_deterministic_markdown_items(text, source_path.stem)
        return [
            item.model_copy(
                update={
                    "paper_id": item.paper_id or resolved_paper_id,
                    "cluster_id": item.cluster_id or resolved_paper_id,
                }
            )
            for item in base_items
        ]
