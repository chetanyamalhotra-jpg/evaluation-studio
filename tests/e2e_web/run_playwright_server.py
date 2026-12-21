"""Deterministic isolated FastAPI launcher for Playwright E2E browser tests."""

from __future__ import annotations

import argparse
import atexit
import hashlib
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import uvicorn

from eval_studio.core.schema import EvalResponse, ScoredSample, TokenUsage
from eval_studio.receipts.manifest import MetricSummary, ReceiptManifest, compute_manifest_digest
from eval_studio.stats.ablation import build_harness_config
from eval_studio.web.server import create_app


def _seed_receipt(
    rdir: Path,
    *,
    run_id: str,
    model_id: str,
    scores: list[float],
    judge_scores: list[float],
    cost_usd: float,
    latency_ms: float,
    system_prompt: str,
    filter_preset: str,
    enable_thinking: bool,
    task_path: Path,
) -> None:
    rdir.mkdir(parents=True, exist_ok=True)
    categories = ["cardiology", "pharmacology", "cardiology", "pharmacology"]
    samples: list[ScoredSample] = []
    for i, (sc, jsc, cat) in enumerate(zip(scores, judge_scores, categories, strict=True)):
        is_rescue = i == 1 and filter_preset == "clinical_normalize"
        em_val = 0.0 if is_rescue else sc
        metrics_dict: dict[str, float] = {"exact_match": em_val, "llm_judge": jsc}
        if is_rescue:
            metrics_dict["clinical_normalized_match"] = 1.0
        samples.append(
            ScoredSample(
                sample_id=f"s-{i + 1}",
                task_name="clinical_e2e",
                input_text=f"Clinical case {i + 1}: assess dose 500 mg.",
                target="500 mg",
                raw_responses=[
                    EvalResponse(
                        request_id=f"{run_id}-{i + 1}",
                        sample_id=f"s-{i + 1}",
                        text="500 mg" if sc >= 0.5 else "500 mcg",
                        reasoning_trace="Stepwise clinical check." if enable_thinking else None,
                        usage=TokenUsage(prompt_tokens=20, completion_tokens=10, cost_usd=0.005),
                        latency_ms=latency_ms,
                    )
                ],
                filtered_responses={"default": ["500 mg" if sc >= 0.5 else "500 mcg"]},
                metrics={"default": metrics_dict},
                metadata={
                    "category": cat,
                    "needs_human_review": i == 2,
                    "judge_disagreement": i == 2,
                },
            )
        )

    samples_bytes = ("\n".join(s.model_dump_json() for s in samples) + "\n").encode("utf-8")
    (rdir / "samples.jsonl").write_bytes(samples_bytes)
    samples_sha = hashlib.sha256(samples_bytes).hexdigest()

    hcfg = build_harness_config(
        model_id=model_id,
        enable_thinking=enable_thinking,
        filter_preset=filter_preset,
        system_prompt=system_prompt,
        prompt_template="Question: {{input_text}}",
        judge_rubric="Verify exact dosing unit and clinical accuracy.",
    )
    mean_em = sum(s.metrics["default"]["exact_match"] for s in samples) / len(samples)
    manifest = ReceiptManifest(
        run_id=run_id,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        backend="mock",
        model_id=model_id,
        task_name="clinical_e2e",
        task_path=str(task_path),
        task_sha256="a" * 64,
        samples_sha256=samples_sha,
        total_prompt_tokens=80,
        total_completion_tokens=40,
        total_cost_usd=cost_usd,
        reproduce_command=f"eval-studio run --task {task_path} --model mock",
        redacted_config={"ablation_group_id": "e2e-clinical-sweep"},
        metrics={
            "exact_match": MetricSummary(
                value=mean_em,
                stderr=0.05,
                n_samples=len(samples),
                bootstrap_iters=200,
                unresolved=False,
            )
        },
        harness_config=hcfg,
    )
    digest = compute_manifest_digest(manifest)
    manifest = manifest.model_copy(update={"manifest_sha256": digest})
    (rdir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    (rdir / "report.md").write_text("# Evaluation Studio E2E Report\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Boot Evaluation Studio for Playwright E2E.")
    parser.add_argument("--port", type=int, default=8499)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    static_dir = (repo_root / "src" / "eval_studio" / "web" / "static").resolve()
    ws_dir = Path(tempfile.mkdtemp(prefix="eval-studio-e2e-"))
    atexit.register(lambda: shutil.rmtree(ws_dir, ignore_errors=True))

    tasks_dir = ws_dir / "tasks"
    tasks_dir.mkdir(parents=True, exist_ok=True)
    (tasks_dir / "clinical_e2e_data.jsonl").write_text(
        '{"sample_id": "s-1", "input_text": "Dose for patient?", '
        '"target": "500 mg", "category": "cardiology"}\n'
        '{"sample_id": "s-2", "input_text": "Heart rate range?", '
        '"target": "60-100", "category": "pharmacology"}\n',
        encoding="utf-8",
    )
    task_path = tasks_dir / "clinical_e2e.yaml"
    task_path.write_text(
        "name: clinical_e2e\n"
        "dataset_path: clinical_e2e_data.jsonl\n"
        "output_type: generate_until\n"
        "doc_to_text: '{{input_text}}'\n"
        "metrics: [exact_match]\n",
        encoding="utf-8",
    )

    _seed_receipt(
        ws_dir / "receipts" / "arm_base",
        run_id="e2e-base",
        model_id="deepseek-flash",
        scores=[1.0, 0.0, 0.0, 1.0],
        judge_scores=[1.0, 0.0, 1.0, 1.0],
        cost_usd=0.05,
        latency_ms=120.0,
        system_prompt="Line 1\nBaseline clinical prompt.",
        filter_preset="none",
        enable_thinking=False,
        task_path=task_path,
    )
    _seed_receipt(
        ws_dir / "receipts" / "arm_cand",
        run_id="e2e-cand",
        model_id="glm5.3-flash",
        scores=[1.0, 1.0, 1.0, 1.0],
        judge_scores=[1.0, 1.0, 1.0, 1.0],
        cost_usd=0.02,
        latency_ms=40.0,
        system_prompt="Line 1\nVerify dosing units strictly.",
        filter_preset="clinical_normalize",
        enable_thinking=True,
        task_path=task_path,
    )

    app = create_app(
        workspace_dir=ws_dir,
        cache_dir=ws_dir / "cache",
        static_dir=static_dir,
    )
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
