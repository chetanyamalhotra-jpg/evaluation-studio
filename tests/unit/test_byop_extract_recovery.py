"""Unit tests for BYOP section chunking, JSON truncation recovery, and Stage 2 checks."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path

import pytest

from eval_studio.core.schema import EvalRequest, EvalResponse
from eval_studio.paper.extract import (
    PaperExtractor,
    _chunk_paper_sections,
    _parse_gateway_items,
)
from eval_studio.paper.schema import Citation, ExtractedItem, VerificationStatus
from eval_studio.paper.verify import AnswerabilityVerifier


class _ScriptedChunkGateway:
    """Offline fake gateway returning scripted responses for each chunk request."""

    backend_name = "mock"
    model_id = "mock-scripted-extractor"

    def __init__(self, responses_by_chunk: list[str]) -> None:
        self._responses = responses_by_chunk
        self.requests: list[EvalRequest] = []

    def loglikelihood(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def loglikelihood_rolling(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def generate_until(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        self.requests.extend(requests)
        out: list[EvalResponse] = []
        for idx, req in enumerate(requests):
            text = self._responses[idx] if idx < len(self._responses) else '{"items": []}'
            out.append(
                EvalResponse(
                    request_id=req.request_id,
                    sample_id=req.sample_id,
                    text=text,
                    backend=self.backend_name,
                    model_id=self.model_id,
                )
            )
        return out

    def chat(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return self.generate_until(requests)


def _build_long_clinical_paper() -> str:
    sections = [
        ("Abstract", "Early troponin kinetics guide rule-out decisions in chest pain."),
        ("Introduction", "Chest pain accounts for millions of emergency visits annually."),
        ("Methods", "Patients were enrolled prospectively with serial 0h and 1h assays."),
        ("Results", "The 0/1-hour protocol achieved 99.6% negative predictive value."),
        ("Discussion", "Multicenter validation confirmed safety across diverse cohorts."),
        ("Limitations", "Single-platform assay calibration limits direct generalization."),
        ("Table 1", "Cohort A n=412 sensitivity 99.1%; Cohort B n=388 sensitivity 99.4%."),
    ]
    blocks: list[str] = []
    for idx, (title, lead) in enumerate(sections, start=1):
        filler = " ".join(
            f"{title} clinical observation sentence {j} with standardized protocol details."
            for j in range(1, 35)
        )
        blocks.append(f"[PAGE {idx}]\n# {title}\n{lead} {filler}")
    text = "\n\n".join(blocks)
    assert len(text) > 15000
    return text


def test_long_multisection_paper_chunks_extracts_past_4000_dedups_and_bounds_headers(
    tmp_path: Path,
) -> None:
    paper_text = _build_long_clinical_paper()
    paper_path = tmp_path / "long_study.md"
    paper_path.write_text(paper_text, encoding="utf-8")

    chunks = _chunk_paper_sections(paper_text, max_chars=3000, overlap_chars=300)
    assert len(chunks) >= 5
    for chunk in chunks:
        assert len(chunk) <= 3000

    # Also test tight chunk_max_chars with a very long section heading to ensure (cont.) header
    # remains strictly bounded inside max_chars.
    long_title = "VeryLongSectionTitle_" + ("X" * 180)
    oversized = f"[PAGE 2]\n# {long_title}\n" + ("Sentence one about clinical trial. " * 25)
    tight_chunks = _chunk_paper_sections(oversized, max_chars=120, overlap_chars=30)
    assert len(tight_chunks) >= 3
    for tc in tight_chunks:
        assert len(tc) <= 120

    # Prepare gateway payloads for chunks including:
    # - duplicate item across overlap chunks with distinct citations to merge
    # - item extracted strictly from > 4000 char Results/Limitations chunks
    shared_quote_a = "Patients were enrolled prospectively with serial 0h and 1h assays."
    shared_quote_b = "The 0/1-hour protocol achieved 99.6% negative predictive value."
    late_quote = "Single-platform assay calibration limits direct generalization."
    assert paper_text.index(late_quote) > 4000

    payloads: list[str] = []
    for idx in range(len(chunks)):
        if idx == 0:
            payloads.append(
                json.dumps(
                    {
                        "items": [
                            {
                                "item_id": "dup-1",
                                "question": "What serial assay timing was used?",
                                "reference_answer": "0h and 1h",
                                "rubric": "Must mention 0h and 1h",
                                "category": "method",
                                "citations": [
                                    {"page": 3, "section": "Methods", "quote": shared_quote_a}
                                ],
                            }
                        ]
                    }
                )
            )
        elif idx == 2:
            payloads.append(
                json.dumps(
                    {
                        "items": [
                            {
                                "item_id": "dup-1-overlap",
                                "question": "What serial assay timing was used?",
                                "reference_answer": "0h and 1h",
                                "rubric": "Must mention 0h and 1h",
                                "category": "method",
                                "citations": [
                                    {"page": 4, "section": "Results", "quote": shared_quote_b}
                                ],
                            }
                        ]
                    }
                )
            )
        elif idx == len(chunks) - 1:
            payloads.append(
                json.dumps(
                    {
                        "items": [
                            {
                                "item_id": "late-item",
                                "question": "What factor limits direct generalization?",
                                "reference_answer": "Single-platform assay calibration",
                                "rubric": "Must identify calibration",
                                "category": "limitation",
                                "citations": [
                                    {
                                        "page": 6,
                                        "section": "Limitations",
                                        "quote": late_quote,
                                    }
                                ],
                            }
                        ]
                    }
                )
            )
        else:
            payloads.append('{"items": []}')

    gw = _ScriptedChunkGateway(payloads)
    extractor = PaperExtractor(gateway=gw, chunk_max_chars=3000, chunk_overlap_chars=300)
    items = extractor.extract_from_path(paper_path)

    assert len(gw.requests) == len(chunks)
    assert len(items) == 2

    merged_item = next(it for it in items if it.question == "What serial assay timing was used?")
    assert len(merged_item.citations) == 2
    assert {c.quote for c in merged_item.citations} == {shared_quote_a, shared_quote_b}

    late_item = next(it for it in items if it.item_id == "late-item")
    assert late_item.citations[0].quote == late_quote


def test_parse_gateway_items_fences_prose_traps_and_truncation_recovery(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Closed markdown fence + prose + [PAGE 1] bracket trap before JSON root
    fenced_with_trap = (
        "Here are the extracted items from [PAGE 1] of the clinical paper:\n"
        "```json\n"
        '{\n  "items": [\n'
        '    {"item_id": "i1", "question": "Q1?", "reference_answer": "A1", '
        '"citations": [{"page": 1, "section": "Results", "quote": "verbatim quote 1"}]}\n'
        "  ]\n}\n"
        "```\n"
        "Done."
    )
    items1 = _parse_gateway_items(fenced_with_trap)
    assert len(items1) == 1
    assert items1[0].item_id == "i1"

    # Unclosed markdown fence
    unclosed_fence = (
        "```json\n"
        '{"items": [{"item_id": "i2", "question": "Q2?", "reference_answer": "A2", '
        '"citations": [{"page": 1, "section": "Methods", "quote": "verbatim quote 2"}]}]}'
    )
    items2 = _parse_gateway_items(unclosed_fence)
    assert len(items2) == 1
    assert items2[0].item_id == "i2"

    # Truncated JSON causing Unterminated string mid-way through 3rd item
    truncated = (
        'Preamble [PAGE 2] note:\n{"items": [\n'
        '  {"item_id": "ok-1", "question": "Q1?", "reference_answer": "A1", '
        '"citations": [{"page": 1, "section": "Intro", "quote": "quote 1"}]},\n'
        '  {"item_id": "ok-2", "question": "Q2?", "reference_answer": "A2", '
        '"citations": []},\n'
        '  {"item_id": "cut-3", "question": "Q3 truncated string never closed'
    )
    with caplog.at_level(logging.WARNING):
        recovered = _parse_gateway_items(truncated)
    assert len(recovered) == 2
    assert recovered[0].item_id == "ok-1"
    assert len(recovered[0].citations) == 1
    assert recovered[1].item_id == "ok-2"
    assert recovered[1].citations == []
    assert any("Recovered 2 item(s)" in rec.message for rec in caplog.records)

    # Valid empty items list returns []
    assert _parse_gateway_items('{"items": []}') == []


def test_parse_gateway_items_empty_or_unrecoverable_raises_redacted_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-extract-secret-1122334455"
    monkeypatch.setenv("EXTRACTOR_API_KEY", secret)

    with pytest.raises(ValueError) as exc_empty:
        _parse_gateway_items("   ")
    assert "Failed to parse" in str(exc_empty.value)

    with pytest.raises(ValueError) as exc_bad:
        _parse_gateway_items(f"Garbage output leaking Bearer {secret} without JSON items")
    msg = str(exc_bad.value)
    assert secret not in msg
    assert "[REDACTED_SECRET]" in msg


def test_stage2_answerability_verifier_verbatim_quote_and_uncited_rejection() -> None:
    source = (
        "Section 1: Results\n"
        "The 0/1-hour protocol achieved a negative predictive value of 99.6% in chest pain."
    )
    verifier = AnswerabilityVerifier()

    grounded = ExtractedItem(
        item_id="g1",
        question="What negative predictive value did the 0/1-hour protocol achieve?",
        reference_answer="99.6%",
        citations=[
            Citation(
                page=1,
                section="Results",
                quote="achieved a negative predictive value of 99.6%",
            )
        ],
    )
    out_ok = verifier.verify_item(grounded, source_text=source)
    assert out_ok.status == VerificationStatus.APPROVED
    assert out_ok.reasons == []

    misquoted = ExtractedItem(
        item_id="m1",
        question="What negative predictive value did the 0/1-hour protocol achieve?",
        reference_answer="99.6%",
        citations=[
            Citation(
                page=1,
                section="Results",
                quote="achieved a negative predictive value of 98.0%",
            )
        ],
    )
    out_misquoted = verifier.verify_item(misquoted, source_text=source)
    assert out_misquoted.status == VerificationStatus.REJECTED
    assert any("not found verbatim" in r for r in out_misquoted.reasons)

    uncited = ExtractedItem.model_construct(
        item_id="u1",
        question="What protocol was evaluated?",
        reference_answer="0/1-hour protocol",
        citations=[],
        verification_status=VerificationStatus.PENDING,
        verification_notes="",
        item_sha256=None,
    )
    out_uncited = verifier.verify_item(uncited, source_text=source)
    assert out_uncited.status == VerificationStatus.REJECTED
    assert any("Missing mandatory page/section citation" in r for r in out_uncited.reasons)
