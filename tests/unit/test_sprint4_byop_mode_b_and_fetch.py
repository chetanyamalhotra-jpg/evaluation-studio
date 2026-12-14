"""Tests for Sprint 4 Stage 1: layout/table BYOP ingestion, arXiv/PubMed fetch, and Mode B."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from eval_studio.cli.app import app
from eval_studio.core.schema import EvalRequest, EvalResponse
from eval_studio.gateway.base import InferenceGateway
from eval_studio.paper.compiler import compile_paper, suite_to_task_yaml_dict
from eval_studio.paper.extract import PaperExtractor
from eval_studio.paper.fetch import fetch_paper_by_id, validate_fetch_url
from eval_studio.paper.ingest import ingest_paper
from eval_studio.paper.schema import Citation, ExtractedItem, VerificationStatus
from eval_studio.paper.verify import AnswerabilityVerifier


class _StubGateway(InferenceGateway):
    def __init__(self, payload_text: str) -> None:
        self._payload_text = payload_text

    def loglikelihood(self, requests: list[EvalRequest]) -> list[EvalResponse]:
        return []

    def generate_until(self, requests: list[EvalRequest]) -> list[EvalResponse]:
        return [
            EvalResponse(
                request_id=r.request_id,
                sample_id=r.sample_id,
                text=self._payload_text,
            )
            for r in requests
        ]

    def chat(self, requests: list[EvalRequest]) -> list[EvalResponse]:
        return self.generate_until(requests)


def test_layout_parses_markdown_tables_and_chunks(tmp_path: Path) -> None:
    paper = tmp_path / "study.md"
    paper.write_text(
        "[PAGE 1]\n"
        "# Randomized Trial of Therapy X\n\n"
        "## Methods\n"
        "We enrolled 240 adult patients across three academic centers.\n\n"
        "Table 1. Baseline Characteristics\n"
        "| Arm | Enrolled N | 90-Day Mortality |\n"
        "| --- | --- | --- |\n"
        "| Therapy X | 120 | 8.3% |\n"
        "| Placebo | 120 | 15.0% |\n\n"
        "## Limitations\n"
        "Follow-up was limited to 90 days and excluded pediatric cohorts.\n",
        encoding="utf-8",
    )
    parsed = ingest_paper(paper)
    assert parsed.page_count == 1
    assert len(parsed.tables) == 1
    tbl = parsed.tables[0]
    assert tbl.table_id == "Table_1"
    assert tbl.headers == ["Arm", "Enrolled N", "90-Day Mortality"]
    assert tbl.rows[0] == ["Therapy X", "120", "8.3%"]
    assert any(c.kind == "table" and c.table_id == "Table_1" for c in parsed.chunks)
    assert any(c.kind == "prose" and c.section == "Limitations" for c in parsed.chunks)


def test_fetch_paper_ssrf_and_identifier_validation() -> None:
    with pytest.raises(ValueError, match="allowlisted"):
        validate_fetch_url("https://evil.example.com/paper.xml")
    with pytest.raises(ValueError, match="scheme"):
        validate_fetch_url("file:///etc/passwd")
    with pytest.raises(ValueError, match="Unsupported paper identifier prefix"):
        fetch_paper_by_id("https://arxiv.org/abs/2401.12345")
    with pytest.raises(ValueError, match="explicit prefix"):
        fetch_paper_by_id("2401.12345")
    with pytest.raises(ValueError, match="Invalid arXiv"):
        fetch_paper_by_id("arxiv:not-an-id/../../etc")


def test_fetch_arxiv_pubmed_and_pmc_mocked() -> None:
    arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <title>Clinical LLM Evaluation</title>
        <summary>We evaluate 12 clinical models on 500 cases.</summary>
        <published>2024-02-01T00:00:00Z</published>
        <author><name>Jane Doe</name></author>
        <arxiv:doi>10.1000/arxiv.test</arxiv:doi>
      </entry>
    </feed>"""
    fetched_arxiv = fetch_paper_by_id("arxiv:2401.12345", http_get=lambda _u, _t: arxiv_xml)
    assert fetched_arxiv.source == "arxiv"
    assert fetched_arxiv.abstract_only is True
    assert fetched_arxiv.year == 2024
    assert "Clinical LLM Evaluation" in fetched_arxiv.markdown

    pubmed_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <Article>
            <Journal>
              <JournalIssue><PubDate><Year>2023</Year></PubDate></JournalIssue>
              <Title>NEJM</Title>
            </Journal>
            <ArticleTitle>Sepsis Bundle Outcomes</ArticleTitle>
            <Abstract>
              <AbstractText Label="RESULTS">Mortality was 11.2% vs 18.4%.</AbstractText>
            </Abstract>
            <AuthorList><Author><ForeName>Alex</ForeName><LastName>Kim</LastName></Author></AuthorList>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>"""
    fetched_pm = fetch_paper_by_id("pmid:38123456", http_get=lambda _u, _t: pubmed_xml)
    assert fetched_pm.source == "pubmed"
    assert fetched_pm.abstract_only is True
    assert fetched_pm.full_text_available is False
    assert "Mortality was 11.2% vs 18.4%." in fetched_pm.markdown

    pmc_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <pmc-articleset>
      <article>
        <front>
          <journal-meta><journal-title>PLOS Medicine</journal-title></journal-meta>
          <article-meta>
            <article-id pub-id-type="doi">10.1371/test</article-id>
            <title-group><article-title>Open Access Trial</article-title></title-group>
            <pub-date><year>2025</year></pub-date>
            <abstract><p>Summary of trial.</p></abstract>
          </article-meta>
        </front>
        <body>
          <sec><title>Results</title><p>Primary endpoint occurred in 14 of 200 patients.</p></sec>
          <table-wrap>
            <label>Table 1</label>
            <caption><p>Outcomes</p></caption>
            <thead><tr><th>Group</th><th>Events</th></tr></thead>
            <tbody><tr><td>Drug</td><td>14/200</td></tr></tbody>
          </table-wrap>
        </body>
      </article>
    </pmc-articleset>"""
    fetched_pmc = fetch_paper_by_id("pmcid:PMC10987654", http_get=lambda _u, _t: pmc_xml)
    assert fetched_pmc.source == "pmc"
    assert fetched_pmc.full_text_available is True
    assert fetched_pmc.abstract_only is False
    assert len(fetched_pmc.tables) == 1
    assert fetched_pmc.tables[0].rows == [["Drug", "14/200"]]


def test_fetch_rejects_doctype_xml() -> None:
    malicious = b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><feed/>'
    with pytest.raises(ValueError, match="DOCTYPE"):
        fetch_paper_by_id("arxiv:2401.12345", http_get=lambda _u, _t: malicious)


def test_mode_b_extraction_table_citation_and_cluster_id(tmp_path: Path) -> None:
    paper = tmp_path / "cardio_trial.md"
    paper.write_text(
        "[PAGE 1]\n"
        "# Cardio Trial\n\n"
        "Table 1. Primary Outcomes\n"
        "| Group | Analyzed n | Event Rate |\n"
        "| --- | --- | --- |\n"
        "| Intervention | 150 | 6.0% |\n\n"
        "## Limitations\n"
        "Single-center observational design limits external generalizability to rural clinics.\n",
        encoding="utf-8",
    )

    extractor = PaperExtractor()
    items = extractor.extract_from_path(paper, extraction_mode="mode_b")
    assert any(it.category == "cohort_denominator" for it in items)
    assert any(it.category == "limitation_caveat" for it in items)
    assert all(it.cluster_id == "cardio_trial" for it in items)

    suite = compile_paper(
        paper,
        items=items,
        suite_name="cardio_mode_b",
        extraction_mode="mode_b",
    )
    assert suite.items
    yaml_dict = suite_to_task_yaml_dict(suite)
    meta_items: list[dict[str, Any]] = yaml_dict["metadata"]["items"]
    assert all(entry["cluster_id"] == "cardio_trial" for entry in meta_items)
    assert all(entry["paper_id"] == "cardio_trial" for entry in meta_items)


def test_mode_b_verifier_rejects_copy_paste_and_recovers_truncated_json(tmp_path: Path) -> None:
    paper = tmp_path / "truncated_test.md"
    paper.write_text(
        "# Study\n\n"
        "| Arm | N |\n| --- | --- |\n| Active | 95 |\n",
        encoding="utf-8",
    )

    truncated_json = (
        '```json\n{"items": ['
        '{"item_id": "m1", "question": "How many participants were in the Active arm?", '
        '"reference_answer": "95", "category": "cohort_denominator", '
        '"citations": [{"page": 1, "section": "Table 1", "table_id": "Table_1", "quote": "95"}]}, '
        '{"item_id": "m2", "question": "Unterminated'
    )
    gw = _StubGateway(truncated_json)
    extractor = PaperExtractor(gateway=gw)
    recovered = extractor.extract_from_path(paper, extraction_mode="mode_b")
    assert len(recovered) == 1
    assert recovered[0].citations[0].table_id == "Table_1"

    verifier = AnswerabilityVerifier()
    # Verbatim table-cell quote passes
    ok_outcome = verifier.verify_item(
        recovered[0],
        source_text=paper.read_text(encoding="utf-8"),
        tables=ingest_paper(paper).tables,
        extraction_mode="mode_b",
    )
    assert ok_outcome.status == VerificationStatus.APPROVED

    # Near-verbatim copy-paste recall item rejected in mode_b
    quote_txt = (
        "Single center observational design limits external generalizability to rural clinics"
    )
    copy_paste_item = ExtractedItem(
        item_id="cp1",
        question=f"{quote_txt}?",
        reference_answer="rural clinics",
        category="limitation_caveat",
        citations=[
            Citation(
                page=1,
                section="Limitations",
                quote=quote_txt,
            )
        ],
    )
    cp_outcome = verifier.verify_item(
        copy_paste_item,
        source_text=quote_txt,
        extraction_mode="mode_b",
    )
    assert cp_outcome.status == VerificationStatus.REJECTED
    assert any("copy-paste" in r for r in cp_outcome.reasons)


def test_cli_compile_paper_mode_b(tmp_path: Path) -> None:
    paper = tmp_path / "cli_paper.md"
    paper.write_text(
        "# Trial\n\n"
        "| Cohort | Count |\n| --- | --- |\n| Treated | 80 |\n\n"
        "## Limitations\n"
        "Short 30-day follow-up window restricts long-term safety inference.\n",
        encoding="utf-8",
    )
    out = tmp_path / "suite.yaml"
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["compile-paper", str(paper), "--mode", "mode_b", "--out", str(out)],
    )
    assert res.exit_code == 0, res.output
    assert out.exists()
    data = json.loads(json.dumps(out.read_text(encoding="utf-8")))
    assert "cluster_id: cli_paper" in data
