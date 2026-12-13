"""Budgeted live-API smoke tests for DeepSeek Direct and Sarvam AI V2.

Automatically skipped unless DEEPSEEK_API_KEY or SARVAM_API_KEY is set.
Hard-capped at <= $0.05 total spend across the entire suite.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from eval_studio.cli.app import app
from eval_studio.receipts.verify import verify_receipt


def _has_live_key(var_name: str) -> bool:
    return bool((os.environ.get(var_name) or "").strip())


@pytest.mark.live_api
@pytest.mark.parametrize(
    ("env_var", "model_id", "base_url"),
    [
        ("DEEPSEEK_API_KEY", "deepseek-flash", "https://api.deepseek.com"),
        ("SARVAM_API_KEY", "glm5.3-flash", "https://api.sarvam.ai/v2"),
    ],
)
def test_live_api_budgeted_run_verify_score_and_compile_paper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    model_id: str,
    base_url: str,
) -> None:
    if not _has_live_key(env_var):
        pytest.skip(f"{env_var} is not set; skipping live API smoke test.")

    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    runner = CliRunner()

    ds = tmp_path / "live_smoke.jsonl"
    ds.write_text(
        "\n".join(
            [
                json.dumps({"id": "l1", "question": "Reply with only: OK", "answer": "OK"}),
                json.dumps({"id": "l2", "question": "Reply with only: YES", "answer": "YES"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    task_yaml = tmp_path / "live_smoke.yaml"
    task_yaml.write_text(
        "\n".join(
            [
                "name: live_api_smoke",
                f"dataset_path: {ds.as_posix()}",
                "output_type: generate_until",
                'doc_to_text: "{{ question }}"',
                'doc_to_target: "{{ answer }}"',
                "metrics:",
                "  - exact_match",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / f"receipt_{model_id}"
    run_res = runner.invoke(
        app,
        [
            "run",
            "--task",
            str(task_yaml),
            "--model",
            "http-byok",
            "--model-id",
            model_id,
            "--base-url",
            base_url,
            "--concurrency",
            "2",
            "--limit",
            "2",
            "--max-cost-usd",
            "0.02",
            "--output",
            str(out_dir),
        ],
    )
    assert run_res.exit_code == 0, run_res.output
    assert verify_receipt(out_dir, task_path=task_yaml).valid

    rescored_dir = tmp_path / f"rescored_{model_id}"
    score_res = runner.invoke(
        app,
        [
            "score",
            "--receipt",
            str(out_dir),
            "--task",
            str(task_yaml),
            "--filter",
            "clinical_normalize",
            "--output",
            str(rescored_dir),
        ],
    )
    assert score_res.exit_code == 0, score_res.output
    manifest_data = json.loads((rescored_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data.get("metric_diff") is not None
    assert verify_receipt(rescored_dir, task_path=task_yaml).valid

    paper_md = tmp_path / "mini_paper.md"
    paper_md.write_text(
        "# Mini Clinical Note\n\n"
        "## Results\n\n"
        "In a 100-patient cohort, systolic blood pressure decreased by 12 mmHg (p=0.01).\n",
        encoding="utf-8",
    )
    compiled_dir = tmp_path / f"compiled_{model_id}"
    compile_res = runner.invoke(
        app,
        [
            "compile-paper",
            "--paper",
            str(paper_md),
            "--output",
            str(compiled_dir),
            "--model",
            "http-byok",
            "--model-id",
            model_id,
            "--base-url",
            base_url,
            "--verifier-model",
            model_id,
            "--max-cost-usd",
            "0.02",
        ],
    )
    assert compile_res.exit_code == 0, compile_res.output
