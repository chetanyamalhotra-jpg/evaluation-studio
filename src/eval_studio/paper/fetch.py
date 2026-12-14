"""Safe, identifier-only arXiv and PubMed/PMC paper ingestion with SSRF guardrails."""

from __future__ import annotations

import io
import re
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from eval_studio.paper.layout import parse_paper_text_layout
from eval_studio.paper.schema import PaperTable

ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "export.arxiv.org",
        "arxiv.org",
        "eutils.ncbi.nlm.nih.gov",
        "www.ncbi.nlm.nih.gov",
    }
)
MAX_FETCH_BYTES = 25 * 1024 * 1024
FETCH_TIMEOUT_SECONDS = 15.0

_ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)$")
_PMID_RE = re.compile(r"^\d{1,12}$")
_PMCID_RE = re.compile(r"^PMC\d{1,12}$", re.IGNORECASE)

HttpGetFn = Callable[[str, float], bytes]


class FetchedPaper(BaseModel):
    """Normalized paper metadata and Markdown representation from arXiv or PubMed/PMC."""

    paper_id: str
    source: Literal["arxiv", "pubmed", "pmc"]
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str = ""
    markdown: str
    tables: list[PaperTable] = Field(default_factory=list)
    full_text_available: bool = True
    abstract_only: bool = False
    warnings: list[str] = Field(default_factory=list)


def validate_fetch_url(url: str) -> None:
    """Enforce HTTPS/HTTP allowlist against SSRF."""
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"Blocked non-HTTP URL scheme: {parsed.scheme!r}")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_HOSTS:
        raise ValueError(f"Blocked non-allowlisted host {host!r} for paper fetch.")


def _default_http_get(url: str, timeout: float = FETCH_TIMEOUT_SECONDS) -> bytes:
    validate_fetch_url(url)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "evaluation-studio/0.1 (scientific-byop-fetcher)"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        buf = io.BytesIO()
        total = 0
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_FETCH_BYTES:
                raise ValueError(
                    f"Remote paper response exceeded {MAX_FETCH_BYTES} bytes limit."
                )
            buf.write(chunk)
        return buf.getvalue()


def _safe_parse_xml(raw_bytes: bytes) -> ET.Element:
    text = raw_bytes.decode("utf-8", errors="replace")
    lowered = text[:4096].lower()
    if "<!doctype" in lowered or "<!entity" in lowered:
        raise ValueError("Unsafe XML payload containing DOCTYPE/ENTITY declarations rejected.")
    return ET.fromstring(text)


def _normalize_identifier(identifier: str) -> tuple[Literal["arxiv", "pmid", "pmcid"], str]:
    raw = identifier.strip()
    if ":" not in raw:
        raise ValueError(
            "Paper identifier must use an explicit prefix: "
            "'arxiv:<id>', 'pmid:<id>', or 'pmcid:<PMC_id>'."
        )
    prefix, value = raw.split(":", 1)
    prefix_l = prefix.strip().lower()
    val = value.strip()
    if prefix_l == "arxiv":
        if not _ARXIV_ID_RE.match(val):
            raise ValueError(f"Invalid arXiv identifier: {val!r}")
        return "arxiv", val
    if prefix_l == "pmid":
        if not _PMID_RE.match(val):
            raise ValueError(f"Invalid PubMed PMID identifier: {val!r}")
        return "pmid", val
    if prefix_l in {"pmcid", "pmc"}:
        norm_pmc = val.upper() if val.upper().startswith("PMC") else f"PMC{val}"
        if not _PMCID_RE.match(norm_pmc):
            raise ValueError(f"Invalid PMC identifier: {val!r}")
        return "pmcid", norm_pmc
    raise ValueError(
        f"Unsupported paper identifier prefix {prefix!r}. Expected arxiv, pmid, or pmcid."
    )


def _parse_arxiv_atom(xml_bytes: bytes, arxiv_id: str) -> FetchedPaper:
    root = _safe_parse_xml(xml_bytes)
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        raise ValueError(f"No arXiv entry found for arxiv:{arxiv_id}")

    title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
    summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
    published = (entry.findtext("atom:published", "", ns) or "").strip()
    year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else None
    authors = [
        " ".join((a.findtext("atom:name", "", ns) or "").split())
        for a in entry.findall("atom:author", ns)
        if (a.findtext("atom:name", "", ns) or "").strip()
    ]
    doi = (entry.findtext("arxiv:doi", "", ns) or "").strip()
    venue = (entry.findtext("arxiv:journal_ref", "", ns) or "arXiv preprint").strip()

    md = (
        f"[PAGE 1]\n# {title or f'arXiv:{arxiv_id}'}\n\n"
        f"**Paper ID:** arxiv:{arxiv_id}\n"
        f"**Authors:** {', '.join(authors) if authors else 'Unknown'}\n"
        f"**Year:** {year or 'Unknown'}\n"
        f"**Venue:** {venue}\n"
        + (f"**DOI:** {doi}\n" if doi else "")
        + f"\n## Abstract\n{summary}\n"
    )
    return FetchedPaper(
        paper_id=f"arxiv:{arxiv_id}",
        source="arxiv",
        title=title or f"arXiv:{arxiv_id}",
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        markdown=md,
        tables=[],
        full_text_available=False,
        abstract_only=True,
        warnings=[
            "arXiv Atom metadata provides title and abstract only; "
            "upload the PDF for full-text table and Methods/Results extraction."
        ],
    )


def _parse_pubmed_xml(xml_bytes: bytes, pmid: str) -> FetchedPaper:
    root = _safe_parse_xml(xml_bytes)
    article = root.find(".//PubmedArticle")
    if article is None:
        raise ValueError(f"No PubMed article found for pmid:{pmid}")

    title_el = article.find(".//ArticleTitle")
    title = (
        " ".join("".join(title_el.itertext()).split())
        if title_el is not None
        else f"PMID {pmid}"
    )
    abstract_parts: list[str] = []
    for elem in article.findall(".//AbstractText"):
        label = elem.attrib.get("Label", "").strip()
        body = " ".join("".join(elem.itertext()).split())
        if body:
            abstract_parts.append(f"**{label}:** {body}" if label else body)
    abstract_text = "\n\n".join(abstract_parts) if abstract_parts else "No abstract available."

    authors: list[str] = []
    for author in article.findall(".//Author"):
        fore = (author.findtext("ForeName") or "").strip()
        last = (author.findtext("LastName") or "").strip()
        full = f"{fore} {last}".strip()
        if full:
            authors.append(full)

    year_text = (
        article.findtext(".//Journal/JournalIssue/PubDate/Year")
        or article.findtext(".//PubDate/Year")
        or ""
    ).strip()
    year = int(year_text[:4]) if len(year_text) >= 4 and year_text[:4].isdigit() else None
    venue = (article.findtext(".//Journal/Title") or "PubMed").strip()
    doi = ""
    for aid in article.findall(".//ArticleId"):
        if aid.attrib.get("IdType") == "doi" and (aid.text or "").strip():
            doi = (aid.text or "").strip()
            break

    md = (
        f"[PAGE 1]\n# {title}\n\n"
        f"**Paper ID:** pmid:{pmid}\n"
        f"**Authors:** {', '.join(authors) if authors else 'Unknown'}\n"
        f"**Year:** {year or 'Unknown'}\n"
        f"**Venue:** {venue}\n"
        + (f"**DOI:** {doi}\n" if doi else "")
        + f"\n## Abstract\n{abstract_text}\n"
    )
    return FetchedPaper(
        paper_id=f"pmid:{pmid}",
        source="pubmed",
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        markdown=md,
        tables=[],
        full_text_available=False,
        abstract_only=True,
        warnings=[
            "PubMed record contains title and abstract only (abstract_only=true). "
            "Use pmcid:PMC... for open-access full text when available."
        ],
    )


def _jats_table_to_markdown(table_wrap: ET.Element, idx: int) -> tuple[PaperTable, str]:
    label_el = table_wrap.find("label")
    label = (
        " ".join("".join(label_el.itertext()).split())
        if label_el is not None
        else f"Table {idx}"
    )
    caption_el = table_wrap.find("caption")
    caption_body = (
        " ".join("".join(caption_el.itertext()).split())
        if caption_el is not None
        else ""
    )
    full_caption = f"{label}: {caption_body}".strip(": ")

    headers: list[str] = []
    thead = table_wrap.find(".//thead")
    if thead is not None:
        first_tr = thead.find(".//tr")
        if first_tr is not None:
            headers = [" ".join("".join(cell.itertext()).split()) for cell in first_tr]

    rows: list[list[str]] = []
    tbody = table_wrap.find(".//tbody")
    row_elems = tbody.findall(".//tr") if tbody is not None else table_wrap.findall(".//tr")
    for r_idx, tr in enumerate(row_elems):
        cells = [" ".join("".join(c.itertext()).split()) for c in tr]
        if not cells:
            continue
        if not headers and r_idx == 0:
            headers = cells
        else:
            rows.append(cells)

    col_count = max([len(headers), *(len(r) for r in rows)], default=0)
    if col_count == 0:
        md = ""
    else:
        norm_headers = headers + [""] * max(0, col_count - len(headers))
        lines = [
            "| " + " | ".join(norm_headers[:col_count]) + " |",
            "| " + " | ".join(["---"] * col_count) + " |",
        ]
        for r in rows:
            padded = r + [""] * max(0, col_count - len(r))
            lines.append("| " + " | ".join(padded[:col_count]) + " |")
        md = "\n".join(lines)

    table_id = f"Table_{idx}"
    return (
        PaperTable(
            table_id=table_id,
            caption=full_caption,
            headers=headers,
            rows=rows,
            page=1,
            markdown=md,
        ),
        f"{full_caption}\n{md}".strip(),
    )


def _parse_pmc_jats(xml_bytes: bytes, pmcid: str) -> FetchedPaper:
    root = _safe_parse_xml(xml_bytes)
    article = root.find(".//article")
    if article is None:
        raise ValueError(f"No PMC JATS article found for pmcid:{pmcid}")

    title_el = article.find(".//article-title")
    title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else pmcid

    authors: list[str] = []
    for contrib in article.findall(".//contrib[@contrib-type='author']"):
        given = (contrib.findtext(".//given-names") or "").strip()
        surname = (contrib.findtext(".//surname") or "").strip()
        full = f"{given} {surname}".strip()
        if full:
            authors.append(full)

    year_text = (article.findtext(".//pub-date/year") or "").strip()
    year = int(year_text[:4]) if len(year_text) >= 4 and year_text[:4].isdigit() else None
    venue = (article.findtext(".//journal-title") or "PubMed Central").strip()
    doi = (article.findtext(".//article-id[@pub-id-type='doi']") or "").strip()

    md_sections: list[str] = [
        f"[PAGE 1]\n# {title}\n\n**Paper ID:** pmcid:{pmcid}\n"
        f"**Authors:** {', '.join(authors) if authors else 'Unknown'}\n"
        f"**Year:** {year or 'Unknown'}\n**Venue:** {venue}\n"
        + (f"**DOI:** {doi}\n" if doi else "")
    ]

    abstract_el = article.find(".//abstract")
    if abstract_el is not None:
        abs_text = " ".join("".join(abstract_el.itertext()).split())
        if abs_text:
            md_sections.append(f"## Abstract\n{abs_text}")

    body_el = article.find(".//body")
    tables: list[PaperTable] = []
    if body_el is not None:
        for sec_idx, sec in enumerate(body_el.findall("./sec"), start=2):
            sec_title_el = sec.find("title")
            sec_title = (
                " ".join("".join(sec_title_el.itertext()).split())
                if sec_title_el is not None
                else f"Section {sec_idx}"
            )
            paras = [
                " ".join("".join(p.itertext()).split())
                for p in sec.findall(".//p")
                if " ".join("".join(p.itertext()).split())
            ]
            if paras:
                md_sections.append(f"[PAGE {sec_idx}]\n## {sec_title}\n" + "\n\n".join(paras))

        for t_idx, tw in enumerate(body_el.findall(".//table-wrap"), start=1):
            table_obj, table_md_block = _jats_table_to_markdown(tw, t_idx)
            tables.append(table_obj)
            if table_md_block:
                md_sections.append(table_md_block)

    full_md = "\n\n".join(md_sections)
    if not tables:
        tables = parse_paper_text_layout(full_md).tables

    full_text_available = body_el is not None
    return FetchedPaper(
        paper_id=f"pmcid:{pmcid}",
        source="pmc",
        title=title,
        authors=authors,
        year=year,
        venue=venue,
        doi=doi,
        markdown=full_md,
        tables=tables,
        full_text_available=full_text_available,
        abstract_only=not full_text_available,
        warnings=[] if full_text_available else ["PMC XML lacked full-text body; abstract only."],
    )


def fetch_paper_by_id(
    identifier: str,
    *,
    http_get: HttpGetFn | None = None,
) -> FetchedPaper:
    """Fetch a paper safely by arxiv:, pmid:, or pmcid: identifier."""
    kind, norm_id = _normalize_identifier(identifier)
    getter = http_get or _default_http_get

    if kind == "arxiv":
        url = f"https://export.arxiv.org/api/query?id_list={norm_id}"
        validate_fetch_url(url)
        raw = getter(url, FETCH_TIMEOUT_SECONDS)
        return _parse_arxiv_atom(raw, norm_id)

    if kind == "pmid":
        url = (
            "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
            f"?db=pubmed&id={norm_id}&retmode=xml"
        )
        validate_fetch_url(url)
        raw = getter(url, FETCH_TIMEOUT_SECONDS)
        return _parse_pubmed_xml(raw, norm_id)

    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
        f"?db=pmc&id={norm_id}&retmode=xml"
    )
    validate_fetch_url(url)
    raw = getter(url, FETCH_TIMEOUT_SECONDS)
    return _parse_pmc_jats(raw, norm_id)
