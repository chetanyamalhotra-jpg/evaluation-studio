"""Regression tests for live-API BYOP fixes and secret-scanner hygiene."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_studio.cli.app import app
from eval_studio.core.schema import EvalRequest, EvalResponse
from eval_studio.gateway.base import InferenceGateway
from eval_studio.gateway.secrets import contains_secret
from eval_studio.paper.extract import PaperExtractor
from eval_studio.paper.schema import Citation, ExtractedItem
from eval_studio.paper.verify import AnswerabilityVerifier


class _RecordingGateway(InferenceGateway):
    def __init__(self, responses: list[EvalResponse]) -> None:
        self._responses = responses
        self.requests: list[EvalRequest] = []

    def loglikelihood(self, requests: list[EvalRequest]) -> list[EvalResponse]:
        return []

    def generate_until(self, requests: list[EvalRequest]) -> list[EvalResponse]:
        self.requests.extend(requests)
        return self._responses[: len(requests)]

    def chat(self, requests: list[EvalRequest]) -> list[EvalResponse]:
        return self.generate_until(requests)


def test_byop_extractor_and_verifier_set_reasoning_and_token_budgets(tmp_path: Path) -> None:
    paper = tmp_path / "study.md"
    paper.write_text("# Trial\n\n## Results\nMortality was 5% in 100 patients.\n", encoding="utf-8")

    ext_gw = _RecordingGateway(
        [
            EvalResponse(
                request_id="r1",
                sample_id="s1",
                text='{"items": [{"item_id": "i1", "question": "What was mortality?", '
                '"reference_answer": "5%", "category": "claim_veracity", '
                '"citations": [{"page": 1, "section": "Results", '
                '"quote": "Mortality was 5% in 100 patients."}]}]}',
            )
        ]
    )
    extractor = PaperExtractor(gateway=ext_gw)
    items = extractor.extract_from_path(paper, extraction_mode="mode_b")
    assert len(items) == 1
    assert ext_gw.requests[0].generation_kwargs["max_tokens"] == 4096
    assert ext_gw.requests[0].generation_kwargs["reasoning_effort"] == "low"

    ver_gw = _RecordingGateway(
        [
            EvalResponse(
                request_id="v1",
                sample_id="i1",
                text='{"approved": true, "reasons": []}',
            )
        ]
    )
    verifier = AnswerabilityVerifier(gateway=ver_gw)
    item = ExtractedItem(
        item_id="i1",
        question="What was mortality?",
        reference_answer="5%",
        citations=[Citation(page=1, section="Results", quote="Mortality was 5% in 100 patients.")],
    )
    outcome = verifier.verify_item(item, source_text=paper.read_text(encoding="utf-8"))
    assert outcome.status.value == "approved"
    assert ver_gw.requests[0].generation_kwargs["max_tokens"] == 2048
    assert ver_gw.requests[0].generation_kwargs["reasoning_effort"] == "low"


def test_byop_extractor_raises_clear_error_on_thinking_truncated_empty_text(
    tmp_path: Path,
) -> None:
    paper = tmp_path / "study.md"
    paper.write_text("# Trial\n\n## Results\nSample size N=50.\n", encoding="utf-8")

    gw = _RecordingGateway(
        [
            EvalResponse(
                request_id="r1",
                sample_id="s1",
                text="",
                thinking_truncated=True,
                reasoning_trace="long thinking trace sk-secret1234567890",
            )
        ]
    )
    extractor = PaperExtractor(gateway=gw)
    with pytest.raises(ValueError, match="thinking_truncated=True"):
        extractor.extract_from_path(paper)


def test_cli_compile_paper_supports_paper_flag_model_id_cost_cap_and_dir_output(
    tmp_path: Path,
) -> None:
    paper = tmp_path / "note.md"
    paper.write_text(
        "# Note\n\n## Results\nIn 200 patients, response rate was 72% across all centers.\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "compiled_dir"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "compile-paper",
            "--paper",
            str(paper),
            "--model",
            "heuristic",
            "--model-id",
            "custom-extractor",
            "--max-cost-usd",
            "0.05",
            "--output",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "compiled_suite.yaml").is_file()


def test_contains_secret_ignores_benign_ui_bearer_placeholder() -> None:
    assert contains_secret("Authorization: Bearer (optional)") is False
    assert contains_secret("Authorization: Bearer") is False
    assert contains_secret("Authorization: Bearer [REDACTED_SECRET]") is False

    assert contains_secret("Authorization: Bearer sk-live-abc123456789") is True
    assert contains_secret("Authorization: Bearer tok_bearer_abcdef123456") is True
    assert contains_secret("api-subscription-key: some_token_value") is True
