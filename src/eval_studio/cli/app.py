"""Typer CLI registering all Evaluation Studio subcommands."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

import typer
from rich.console import Console
from rich.markup import escape

from eval_studio import __version__
from eval_studio.cache.fingerprint import resolve_cache_dir
from eval_studio.cache.run_state import RunStateStore
from eval_studio.core.config import EvalRunConfig, RuntimeLimits, load_run_config
from eval_studio.core.execution import FailedMode, load_resume_samples
from eval_studio.core.registry import ENTRY_POINT_GROUPS, PluginLoadError, get_registry
from eval_studio.core.runner import (
    build_judge_from_args,
    build_judge_jury_from_args,
    estimate_run_cost,
    rescore_receipt,
    run_evaluation,
)
from eval_studio.core.schema import ScoredSample
from eval_studio.gateway.base import InferenceGateway
from eval_studio.gateway.cost import CostBudgetExceededError, CostGuard
from eval_studio.gateway.http import HttpBYOKGateway
from eval_studio.gateway.mock import MockGateway
from eval_studio.gateway.secrets import SecretRole, redact_secrets
from eval_studio.paper.compiler import compile_paper, write_compiled_pack
from eval_studio.paper.extract import PaperExtractor
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.receipts.verify import verify_receipt
from eval_studio.scoring.calibrate import calibrate_judge_file
from eval_studio.stats.noise_floor import measure_noise_floor
from eval_studio.tasks.loader import TaskLoadError, load_task_spec
from eval_studio.tasks.validator import validate_task_spec

app = typer.Typer(
    name="eval-studio",
    help=(
        "Evaluation Studio — local-first BYOK/BYOT/BYOP evaluation "
        "with Portable Eval Receipts."
    ),
    no_args_is_help=True,
)
console = Console()


def _is_cli_set(ctx: typer.Context, param_name: str) -> bool:
    source = ctx.get_parameter_source(param_name)
    return bool(getattr(source, "name", "") == "COMMANDLINE")


@app.callback(invoke_without_command=True)
def _root_callback(
    version: Annotated[
        bool,
        typer.Option("--version", help="Print harness version and exit."),
    ] = False,
) -> None:
    if version:
        console.print(f"eval-studio {__version__}")
        raise typer.Exit(code=0)


@app.command("run")
def cmd_run(
    ctx: typer.Context,
    task: Annotated[
        Path | None, typer.Option("--task", help="Path to a Tier 1/2/3 task YAML.")
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", help="Path to YAML run configuration file.")
    ] = None,
    model: Annotated[str, typer.Option("--model", help="Model backend name.")] = "mock",
    model_id: Annotated[
        str | None, typer.Option("--model-id", help="Model identifier passed to backend.")
    ] = None,
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="Optional HTTP base URL for BYOK gateway.")
    ] = None,
    dtype: Annotated[
        str | None, typer.Option("--dtype", help="Pinned model dtype recorded in receipt.")
    ] = None,
    quantization: Annotated[
        str | None,
        typer.Option("--quantization", help="Pinned quantization recipe recorded in receipt."),
    ] = None,
    judge_model: Annotated[
        str | None, typer.Option("--judge-model", help="Optional LLM-as-a-judge model ID.")
    ] = None,
    judge_base_url: Annotated[
        str | None, typer.Option("--judge-base-url", help="Optional HTTP base URL for judge.")
    ] = None,
    fallback_judge_model: Annotated[
        str | None,
        typer.Option("--fallback-judge-model", help="Optional fallback judge model ID."),
    ] = None,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Output directory for Portable Eval Receipt.")
    ] = Path("receipts"),
    limit: Annotated[
        int | None, typer.Option("--limit", help="Maximum number of samples to evaluate.")
    ] = None,
    batch_size: Annotated[int, typer.Option("--batch-size", help="Inference batch size.")] = 1,
    concurrency: Annotated[
        int,
        typer.Option(
            "--concurrency",
            min=1,
            max=64,
            help="Maximum concurrent sample dispatches.",
        ),
    ] = 1,
    repeats: Annotated[
        int,
        typer.Option(
            "--repeats",
            min=1,
            max=32,
            help="Number of generation repeats per sample.",
        ),
    ] = 1,
    reasoning_effort: Annotated[
        str | None,
        typer.Option(
            "--reasoning-effort",
            help="Optional reasoning_effort parameter forwarded to model API.",
        ),
    ] = None,
    filter_names: Annotated[
        list[str] | None,
        typer.Option("--filter", help="Post-processing filter preset(s) to apply."),
    ] = None,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help="Resume an interrupted run from a receipt directory or run_id.",
        ),
    ] = None,
    rerun_failed: Annotated[
        Path | None,
        typer.Option(
            "--rerun-failed",
            help="Re-run only failed/truncated items from a receipt directory.",
        ),
    ] = None,
    failed_mode: Annotated[
        str,
        typer.Option(
            "--failed-mode",
            help="Failure detection mode for --rerun-failed: errors or metric.",
        ),
    ] = "errors",
    continue_on_error: Annotated[
        bool,
        typer.Option(
            "--continue-on-error",
            help="Record per-sample gateway/judge errors into receipt instead of aborting.",
        ),
    ] = False,
    max_cost_usd: Annotated[
        float | None,
        typer.Option("--max-cost-usd", help="Hard USD spend cap circuit breaker."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate and estimate cost without dispatching requests."),
    ] = False,
    estimate_cost: Annotated[
        bool,
        typer.Option("--estimate-cost", help="Print pre-flight target + judge USD cost estimate."),
    ] = False,
    trust_remote_code: Annotated[
        bool,
        typer.Option("--trust-remote-code", help="Opt in to Tier 3 Python plugins."),
    ] = False,
    plugins: Annotated[
        list[str] | None,
        typer.Option("--plugins", help="Local plugin module or .py file to load."),
    ] = None,
    apply_chat_template: Annotated[
        bool, typer.Option("--apply-chat-template", help="Apply tokenizer chat template.")
    ] = False,
    add_bos_token: Annotated[
        bool | None, typer.Option("--add-bos-token", help="Explicitly toggle BOS token.")
    ] = None,
    enable_thinking: Annotated[
        bool, typer.Option("--enable-thinking", help="Strip reasoning traces before scoring.")
    ] = False,
    think_end_token: Annotated[
        str | None, typer.Option("--think-end-token", help="Reasoning end delimiter.")
    ] = None,
    use_cache: Annotated[
        bool, typer.Option("--use-cache/--no-cache", help="Enable/disable WAL+SQLite cache.")
    ] = True,
    cache_dir: Annotated[
        Path | None, typer.Option("--cache-dir", help="Override user cache directory.")
    ] = None,
    bootstrap_iters: Annotated[
        int, typer.Option("--bootstrap-iters", help="Exact bootstrap resample iterations.")
    ] = 1000,
    do_sample: Annotated[
        bool, typer.Option("--do-sample", help="Stochastic decoding (bypasses cache).")
    ] = False,
    judge_models: Annotated[
        list[str] | None,
        typer.Option(
            "--judge-models",
            help="2-3 independent judge model IDs (repeatable or comma-separated) for a jury.",
        ),
    ] = None,
    jury_aggregation: Annotated[
        str,
        typer.Option("--jury-aggregation", help="Multi-judge consensus: majority or mean."),
    ] = "majority",
) -> None:
    """Execute an evaluation run and emit a Portable Eval Receipt."""
    try:
        if failed_mode not in {"errors", "metric"}:
            raise ValueError(f"--failed-mode must be 'errors' or 'metric', got '{failed_mode}'.")
        if resume is not None and rerun_failed is not None:
            raise ValueError("Cannot combine --resume and --rerun-failed in the same invocation.")
        eff_failed_mode: FailedMode = "metric" if failed_mode == "metric" else "errors"

        saved_cfg: dict[str, Any] = {}
        inferred_task: Path | None = None
        inferred_output: Path | None = None
        if resume is not None:
            run_state = RunStateStore(resolve_cache_dir(cache_dir))
            resume_ctx = load_resume_samples(resume, run_state=run_state)
            if resume_ctx.run_record is not None:
                saved_cfg = dict(resume_ctx.run_record.config_json)
                if resume_ctx.run_record.task_path:
                    inferred_task = Path(resume_ctx.run_record.task_path)
                if resume_ctx.run_record.output_dir:
                    inferred_output = Path(resume_ctx.run_record.output_dir)
            if resume_ctx.source_manifest is not None:
                if not saved_cfg:
                    saved_cfg = dict(resume_ctx.source_manifest.redacted_config)
                if inferred_task is None and resume_ctx.source_manifest.task_path:
                    inferred_task = Path(resume_ctx.source_manifest.task_path)
            if resume_ctx.source_dir is not None:
                inferred_output = resume_ctx.source_dir
        elif rerun_failed is not None:
            orig_manifest_path = rerun_failed / "manifest.json"
            if not orig_manifest_path.is_file():
                raise FileNotFoundError(
                    f"Receipt directory for --rerun-failed is missing manifest.json: "
                    f"{rerun_failed}"
                )
            orig_manifest = ReceiptManifest.model_validate_json(
                orig_manifest_path.read_text(encoding="utf-8")
            )
            saved_cfg = dict(orig_manifest.redacted_config)
            if orig_manifest.task_path:
                inferred_task = Path(orig_manifest.task_path)
            ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            inferred_output = Path(f"{rerun_failed}-rerun-{ts}")

        eff_base_url = (
            base_url
            if _is_cli_set(ctx, "base_url")
            else (str(saved_cfg["base_url"]) if saved_cfg.get("base_url") else base_url)
        )
        eff_judge_model = (
            judge_model
            if _is_cli_set(ctx, "judge_model")
            else (str(saved_cfg["judge_model"]) if saved_cfg.get("judge_model") else judge_model)
        )
        eff_judge_base_url = (
            judge_base_url
            if _is_cli_set(ctx, "judge_base_url")
            else (
                str(saved_cfg["judge_base_url"])
                if saved_cfg.get("judge_base_url")
                else judge_base_url
            )
        )
        eff_fallback_judge_model = (
            fallback_judge_model
            if _is_cli_set(ctx, "fallback_judge_model")
            else (
                str(saved_cfg["fallback_judge_model"])
                if saved_cfg.get("fallback_judge_model")
                else fallback_judge_model
            )
        )
        eff_filters: list[str] | None = (
            filter_names
            if _is_cli_set(ctx, "filter_names")
            else (
                [str(f) for f in saved_cfg["filters"]]
                if isinstance(saved_cfg.get("filters"), list) and saved_cfg["filters"]
                else filter_names
            )
        )
        eff_continue_on_error = (
            continue_on_error
            if _is_cli_set(ctx, "continue_on_error")
            else bool(saved_cfg.get("continue_on_error", continue_on_error))
        )

        if config is not None:
            overrides: dict[str, Any] = {}
            if task is not None:
                overrides["tasks"] = [str(task)]
            elif inferred_task is not None:
                overrides["tasks"] = [str(inferred_task)]
            if _is_cli_set(ctx, "model"):
                overrides["model_backend"] = model
            if _is_cli_set(ctx, "model_id") and model_id is not None:
                overrides["model_id"] = model_id
            if _is_cli_set(ctx, "limit") and limit is not None:
                overrides["limit"] = limit
            if _is_cli_set(ctx, "batch_size"):
                overrides["batch_size"] = batch_size
            if _is_cli_set(ctx, "concurrency"):
                overrides["concurrency"] = concurrency
            if _is_cli_set(ctx, "repeats"):
                overrides["repeats"] = repeats
            if _is_cli_set(ctx, "reasoning_effort") and reasoning_effort is not None:
                overrides["reasoning_effort"] = reasoning_effort
            if _is_cli_set(ctx, "dtype") and dtype is not None:
                overrides["dtype"] = dtype
            if _is_cli_set(ctx, "quantization") and quantization is not None:
                overrides["quantization"] = quantization
            if _is_cli_set(ctx, "apply_chat_template"):
                overrides["apply_chat_template"] = apply_chat_template
            if _is_cli_set(ctx, "add_bos_token"):
                overrides["add_bos_token"] = add_bos_token
            if _is_cli_set(ctx, "enable_thinking"):
                overrides["enable_thinking"] = enable_thinking
            if _is_cli_set(ctx, "think_end_token") and think_end_token is not None:
                overrides["think_end_token"] = think_end_token
            if _is_cli_set(ctx, "trust_remote_code"):
                overrides["trust_remote_code"] = trust_remote_code
            if _is_cli_set(ctx, "plugins") and plugins is not None:
                overrides["plugins"] = plugins
            if _is_cli_set(ctx, "use_cache"):
                overrides["use_cache"] = use_cache
            if _is_cli_set(ctx, "cache_dir") and cache_dir is not None:
                overrides["cache_dir"] = str(cache_dir)
            if _is_cli_set(ctx, "output"):
                overrides["output_dir"] = str(output)
            elif inferred_output is not None:
                overrides["output_dir"] = str(inferred_output)
            if _is_cli_set(ctx, "bootstrap_iters"):
                overrides["bootstrap_iters"] = bootstrap_iters
            if _is_cli_set(ctx, "max_cost_usd") and max_cost_usd is not None:
                overrides["limits"] = {"max_cost_usd": max_cost_usd}
            cfg = load_run_config(config, cli_overrides=overrides)
        else:
            eff_task = task if task is not None else inferred_task
            if eff_task is None:
                raise ValueError("Provide either --task <path.yaml> or --config <run_config.yaml>.")
            eff_model = (
                model
                if _is_cli_set(ctx, "model")
                else str(saved_cfg.get("model_backend") or model)
            )
            if _is_cli_set(ctx, "model_id") and model_id is not None:
                eff_model_id = model_id
            elif saved_cfg.get("model_id"):
                eff_model_id = str(saved_cfg["model_id"])
            else:
                eff_model_id = "mock-deterministic" if eff_model == "mock" else eff_model
            eff_output = output if _is_cli_set(ctx, "output") else (inferred_output or output)
            eff_concurrency = (
                concurrency
                if _is_cli_set(ctx, "concurrency")
                else int(saved_cfg.get("concurrency") or concurrency)
            )
            eff_repeats = (
                repeats
                if _is_cli_set(ctx, "repeats")
                else int(saved_cfg.get("repeats") or repeats)
            )
            eff_reasoning_effort = (
                reasoning_effort
                if _is_cli_set(ctx, "reasoning_effort")
                else (
                    str(saved_cfg["reasoning_effort"])
                    if saved_cfg.get("reasoning_effort")
                    else reasoning_effort
                )
            )
            eff_enable_thinking = (
                enable_thinking
                if _is_cli_set(ctx, "enable_thinking")
                else bool(saved_cfg.get("enable_thinking", enable_thinking))
            )
            eff_think_end_token = (
                think_end_token
                if _is_cli_set(ctx, "think_end_token")
                else (
                    str(saved_cfg["think_end_token"])
                    if saved_cfg.get("think_end_token")
                    else think_end_token
                )
            )
            eff_apply_chat = (
                apply_chat_template
                if _is_cli_set(ctx, "apply_chat_template")
                else bool(saved_cfg.get("apply_chat_template", apply_chat_template))
            )
            eff_add_bos = (
                add_bos_token
                if _is_cli_set(ctx, "add_bos_token")
                else saved_cfg.get("add_bos_token", add_bos_token)
            )
            eff_trust_remote = (
                trust_remote_code
                if _is_cli_set(ctx, "trust_remote_code")
                else bool(saved_cfg.get("trust_remote_code", trust_remote_code))
            )
            eff_bootstrap_iters = (
                bootstrap_iters
                if _is_cli_set(ctx, "bootstrap_iters")
                else int(
                    saved_cfg["bootstrap_iters"]
                    if saved_cfg.get("bootstrap_iters") is not None
                    else bootstrap_iters
                )
            )
            eff_max_cost = (
                max_cost_usd
                if _is_cli_set(ctx, "max_cost_usd")
                else (
                    float(saved_cfg["max_cost_usd"])
                    if saved_cfg.get("max_cost_usd") is not None
                    else max_cost_usd
                )
            )
            eff_limit = (
                limit
                if _is_cli_set(ctx, "limit")
                else (int(saved_cfg["limit"]) if saved_cfg.get("limit") is not None else limit)
            )
            eff_dtype = (
                dtype
                if _is_cli_set(ctx, "dtype")
                else (str(saved_cfg["dtype"]) if saved_cfg.get("dtype") else dtype)
            )
            eff_quant = (
                quantization
                if _is_cli_set(ctx, "quantization")
                else (
                    str(saved_cfg["quantization"])
                    if saved_cfg.get("quantization")
                    else quantization
                )
            )
            cfg = EvalRunConfig(
                model_backend=eff_model,
                model_id=eff_model_id,
                tasks=[str(eff_task)],
                plugins=plugins or [],
                limit=eff_limit,
                batch_size=batch_size,
                concurrency=eff_concurrency,
                repeats=eff_repeats,
                reasoning_effort=eff_reasoning_effort,
                dtype=eff_dtype,
                quantization=eff_quant,
                apply_chat_template=eff_apply_chat,
                add_bos_token=eff_add_bos,
                enable_thinking=eff_enable_thinking,
                think_end_token=eff_think_end_token,
                trust_remote_code=eff_trust_remote,
                use_cache=use_cache,
                cache_dir=cache_dir,
                output_dir=eff_output,
                bootstrap_iters=eff_bootstrap_iters,
                limits=RuntimeLimits(max_cost_usd=eff_max_cost),
            )

        resolved_task = task if task is not None else (Path(cfg.tasks[0]) if cfg.tasks else None)
        if resolved_task is None:
            raise ValueError("No task path specified in --task or --config.")

        if jury_aggregation not in {"majority", "mean"}:
            raise ValueError(
                f"--jury-aggregation must be 'majority' or 'mean', got '{jury_aggregation}'."
            )
        eff_jury_agg: Literal["majority", "mean"] = (
            "mean" if jury_aggregation == "mean" else "majority"
        )
        parsed_jury_models: list[str] = []
        for raw_jm in judge_models or []:
            parsed_jury_models.extend(part.strip() for part in raw_jm.split(",") if part.strip())

        if dry_run or estimate_cost:
            est = estimate_run_cost(
                resolved_task,
                limit=cfg.limit,
                trust_remote_code=cfg.trust_remote_code,
                judge_count=max(1, len(parsed_jury_models)),
            )
            console.print(
                f"Pre-flight Cost Estimate (samples={est.n_samples}, repeats={est.repeats}):\n"
                f"  Target: ${est.target_usd:.6f} USD "
                f"({est.target_prompt_tokens} in / {est.target_completion_tokens} out)\n"
                f"  Judge:  ${est.judge_usd:.6f} USD (enabled={est.judge_enabled})\n"
                f"  Total:  ${est.total_usd:.6f} USD"
            )
            if dry_run:
                return

        if len(parsed_jury_models) >= 2:
            judge: Any = build_judge_jury_from_args(
                parsed_jury_models,
                judge_base_urls=[eff_judge_base_url] * len(parsed_jury_models),
                aggregation=eff_jury_agg,
            )
        elif len(parsed_jury_models) == 1:
            judge = build_judge_from_args(
                parsed_jury_models[0],
                judge_base_url=eff_judge_base_url,
                fallback_judge_model=eff_fallback_judge_model,
            )
        elif eff_judge_model:
            judge = build_judge_from_args(
                eff_judge_model,
                judge_base_url=eff_judge_base_url,
                fallback_judge_model=eff_fallback_judge_model,
            )
        else:
            judge = None
        manifest = run_evaluation(
            resolved_task,
            config=cfg,
            output_dir=cfg.output_dir,
            base_url=eff_base_url,
            plugins=cfg.plugins or None,
            judge=judge,
            do_sample=do_sample,
            resume_from=resume,
            rerun_failed_from=rerun_failed,
            failed_mode=eff_failed_mode,
            filter_names=eff_filters,
            continue_on_error=eff_continue_on_error,
        )
        console.print(
            f"[bold green]COMPLETED:[/bold green] {manifest.task_name} "
            f"({manifest.run_id}) -> {cfg.output_dir}"
        )
    except (TaskLoadError, PluginLoadError, CostBudgetExceededError, ValueError) as exc:
        console.print(f"[bold red]ERROR:[/bold red] {redact_secrets(str(exc))}")
        raise typer.Exit(code=1) from None
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@app.command("ls")
def cmd_ls() -> None:
    """List registered plugin groups and lazily discovered entry points."""
    for group in ENTRY_POINT_GROUPS:
        names = get_registry(group).list_names()
        joined = ", ".join(names) if names else "(none)"
        console.print(f"[bold]{group}[/bold]: {joined}")


@app.command("validate")
def cmd_validate(
    task: Annotated[Path, typer.Option("--task", help="Path to a task YAML to validate.")],
    snapshot: Annotated[
        Path | None, typer.Option("--snapshot", help="Optional golden prompt snapshot file.")
    ] = None,
    plugins: Annotated[
        list[str] | None,
        typer.Option("--plugins", help="Local plugin module or .py file to load."),
    ] = None,
    trust_remote_code: Annotated[
        bool,
        typer.Option("--trust-remote-code", help="Allow loading Tier 3 plugin specs."),
    ] = False,
    apply_chat_template: Annotated[
        bool, typer.Option("--apply-chat-template", help="Check chat-template compatibility.")
    ] = False,
    add_bos_token: Annotated[
        bool | None, typer.Option("--add-bos-token", help="Check BOS token compatibility.")
    ] = None,
    enable_thinking: Annotated[
        bool, typer.Option("--enable-thinking", help="Check thinking-mode compatibility.")
    ] = False,
) -> None:
    """Validate a task YAML schema, secret hygiene, template safety, and golden snapshots."""
    try:
        if plugins:
            from eval_studio.core.registry import load_plugins

            load_plugins(plugins, trust_remote_code=trust_remote_code)
        spec = load_task_spec(task, trust_remote_code=trust_remote_code)
    except (TaskLoadError, PluginLoadError, ValueError) as exc:
        console.print(f"[bold red]ERROR:[/bold red] {redact_secrets(str(exc))}")
        raise typer.Exit(code=1) from None

    result = validate_task_spec(
        spec,
        enable_thinking=enable_thinking,
        apply_chat_template=apply_chat_template,
        add_bos_token=add_bos_token,
        base_dir=task.parent,
        snapshot_path=snapshot,
    )
    for warn in result.warnings:
        console.print(f"[bold yellow]WARNING:[/bold yellow] {warn}")
    if not result.valid:
        for err in result.errors:
            console.print(f"[bold red]ERROR:[/bold red] {redact_secrets(err)}")
        raise typer.Exit(code=1)
    console.print(f"[bold green]VALID:[/bold green] {result.task_name}")


@app.command("calibrate")
def cmd_calibrate(
    judge_file: Annotated[Path, typer.Argument(help="Path to judge vs. human labels JSONL.")],
    threshold: Annotated[
        float, typer.Option("--threshold", help="Minimum Cohen's kappa alignment threshold.")
    ] = 0.40,
) -> None:
    """Compute Cohen's kappa calibration between an LLM judge and human gold labels."""
    try:
        report = calibrate_judge_file(judge_file, threshold=threshold)
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None

    console.print(
        f"Calibration ({report.n_samples} samples): "
        f"Cohen's kappa = {report.cohens_kappa:.4f}, "
        f"raw_agreement = {report.raw_agreement:.4f}"
    )
    if not report.passed_threshold:
        console.print(
            f"[bold yellow]WARNING: UNALIGNED[/bold yellow] "
            f"(kappa={report.cohens_kappa:.4f} < {report.threshold:.2f})"
        )


@app.command("compile-paper")
def cmd_compile_paper(
    paper: Annotated[
        Path | None, typer.Argument(help="Path to a PDF or Markdown scientific paper.")
    ] = None,
    paper_opt: Annotated[
        Path | None,
        typer.Option("--paper", help="Optional flag alias for paper path."),
    ] = None,
    source: Annotated[
        str | None,
        typer.Option(
            "--source",
            help="Paper path or identifier (arxiv:<id>, pmid:<id>, pmcid:<id>).",
        ),
    ] = None,
    mode: Annotated[
        str,
        typer.Option(
            "--mode",
            help="Extraction mode: mode_a (comprehension) or mode_b (claims/tables).",
        ),
    ] = "mode_a",
    output: Annotated[
        Path,
        typer.Option("--out", "--output", "-o", help="Output compiled suite (.yaml or .json)."),
    ] = Path("compiled_suite.json"),
    model: Annotated[
        str,
        typer.Option("--model", help="Extraction backend: heuristic, mock, or http-byok."),
    ] = "heuristic",
    model_id: Annotated[
        str | None,
        typer.Option("--model-id", help="Optional alias for --extractor-model."),
    ] = None,
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="Optional HTTP base URL for extractor.")
    ] = None,
    provider: Annotated[
        str | None, typer.Option("--provider", help="Optional HTTP provider dialect.")
    ] = None,
    verifier_base_url: Annotated[
        str | None,
        typer.Option("--verifier-base-url", help="Optional HTTP base URL for verifier."),
    ] = None,
    extractor_model: Annotated[
        str, typer.Option("--extractor-model", help="Stage 1 extractor model ID.")
    ] = "mock-extractor",
    verifier_model: Annotated[
        str, typer.Option("--verifier-model", help="Stage 2 answerability verifier model ID.")
    ] = "mock-verifier",
    max_cost_usd: Annotated[
        float | None,
        typer.Option(
            "--max-cost-usd",
            help="Optional hard USD spend cap for extraction + verification.",
        ),
    ] = None,
) -> None:
    """Run two-stage BYOP extraction, answerability verification, and SHA-256 locking."""
    try:
        from eval_studio.paper.fetch import fetch_paper_by_id

        mode_norm = mode.strip().lower()
        if mode_norm not in {"mode_a", "mode_b"}:
            console.print(
                f"[bold red]ERROR:[/bold red] Invalid --mode {mode!r}; expected mode_a or mode_b."
            )
            raise typer.Exit(code=2)

        resolved_paper_id: str | None = None
        source_spec = source.strip() if source else None
        if source_spec and (
            source_spec.lower().startswith("arxiv:")
            or source_spec.lower().startswith("pmid:")
            or source_spec.lower().startswith("pmcid:")
        ):
            fetched = fetch_paper_by_id(source_spec)
            resolved_paper_id = fetched.paper_id
            output.parent.mkdir(parents=True, exist_ok=True)
            safe_stem = fetched.paper_id.replace(":", "_").replace("/", "_")
            paper_path = output.parent / f"{safe_stem}.md"
            paper_path.write_text(fetched.markdown, encoding="utf-8")
            if fetched.abstract_only:
                console.print(
                    "[bold yellow]NOTICE:[/bold yellow] Remote source returned abstract only "
                    f"({fetched.paper_id})."
                )
        elif source_spec:
            paper_path = Path(source_spec)
        elif paper_opt is not None:
            paper_path = paper_opt
        elif paper is not None:
            paper_path = paper
        else:
            console.print(
                "[bold red]ERROR:[/bold red] Provide a paper file path or --source identifier."
            )
            raise typer.Exit(code=2)

        eff_extractor_model = (
            model_id if (model_id and extractor_model == "mock-extractor") else extractor_model
        )
        compile_guard = CostGuard(max_cost_usd=max_cost_usd) if max_cost_usd is not None else None
        out_path = output / "compiled_suite.yaml" if not output.suffix else output

        extractor_gw: InferenceGateway | None = None
        verifier_gw: InferenceGateway | None = None

        if model == "mock":
            extractor_gw = MockGateway(model_id=eff_extractor_model, compiler_mode="mixed")
        elif model == "http-byok" or base_url is not None or provider is not None:
            extractor_gw = HttpBYOKGateway(
                model_id=eff_extractor_model,
                base_url=base_url,
                provider=provider,
                role=SecretRole.EXTRACTOR,
                cost_guard=compile_guard,
            )
            if verifier_model != "mock-verifier" or verifier_base_url is not None:
                verifier_gw = HttpBYOKGateway(
                    model_id=verifier_model,
                    base_url=verifier_base_url or base_url,
                    provider=provider,
                    role=SecretRole.JUDGE,
                    cost_guard=compile_guard,
                )

        extractor = PaperExtractor(extractor_model=eff_extractor_model, gateway=extractor_gw)
        extraction_mode_lit: Literal["mode_a", "mode_b"] = (
            "mode_b" if mode_norm == "mode_b" else "mode_a"
        )
        candidates = extractor.extract_from_path(
            paper_path,
            extraction_mode=extraction_mode_lit,
            paper_id=resolved_paper_id,
        )
        suite = compile_paper(
            paper_path,
            items=candidates,
            suite_name=f"byop_{paper_path.stem}",
            extractor_model=eff_extractor_model,
            verifier_model=verifier_model,
            extraction_mode=mode_norm,
            verifier_gateway=verifier_gw,
        )
        if not suite.items:
            console.print(
                "[bold red]ERROR:[/bold red] All candidate items were rejected by Stage 2 "
                "answerability verification gate."
            )
            raise typer.Exit(code=1)
        write_compiled_pack(suite, out_path)
        spend_note = (
            f", spent_usd=${compile_guard.spent_usd:.6f}"
            if compile_guard is not None
            else ""
        )
        console.print(
            f"[bold green]COMPILED:[/bold green] {len(suite.items)} approved items -> {out_path} "
            f"(suite_sha256={suite.suite_sha256[:12]}...{spend_note})"
        )
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@app.command("score")
def cmd_score(
    receipt: Annotated[
        Path, typer.Option("--receipt", help="Path to a Portable Eval Receipt dir.")
    ],
    task: Annotated[
        Path | None, typer.Option("--task", help="Optional updated task YAML for re-scoring.")
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Output dir for rescored receipt.")
    ] = None,
    trust_remote_code: Annotated[
        bool, typer.Option("--trust-remote-code", help="Allow Tier 3 task specs.")
    ] = False,
    judge_model: Annotated[
        str | None, typer.Option("--judge-model", help="Optional LLM-as-a-judge model ID.")
    ] = None,
    judge_base_url: Annotated[
        str | None, typer.Option("--judge-base-url", help="Optional HTTP base URL for judge.")
    ] = None,
    fallback_judge_model: Annotated[
        str | None,
        typer.Option("--fallback-judge-model", help="Optional fallback judge model ID."),
    ] = None,
    filter_names: Annotated[
        list[str] | None,
        typer.Option("--filter", help="Post-processing filter preset(s) to apply."),
    ] = None,
    judge_models: Annotated[
        list[str] | None,
        typer.Option(
            "--judge-models",
            help="2-3 independent judge model IDs (repeatable or comma-separated) for a jury.",
        ),
    ] = None,
    jury_aggregation: Annotated[
        str,
        typer.Option("--jury-aggregation", help="Multi-judge consensus: majority or mean."),
    ] = "majority",
) -> None:
    """Re-score saved raw responses offline without calling any model backend."""
    try:
        if jury_aggregation not in {"majority", "mean"}:
            raise ValueError(
                f"--jury-aggregation must be 'majority' or 'mean', got '{jury_aggregation}'."
            )
        eff_jury_agg: Literal["majority", "mean"] = (
            "mean" if jury_aggregation == "mean" else "majority"
        )
        parsed_jury_models: list[str] = []
        for raw_jm in judge_models or []:
            parsed_jury_models.extend(part.strip() for part in raw_jm.split(",") if part.strip())

        if len(parsed_jury_models) >= 2:
            judge: Any = build_judge_jury_from_args(
                parsed_jury_models,
                judge_base_urls=[judge_base_url] * len(parsed_jury_models),
                aggregation=eff_jury_agg,
            )
        elif len(parsed_jury_models) == 1:
            judge = build_judge_from_args(
                parsed_jury_models[0],
                judge_base_url=judge_base_url,
                fallback_judge_model=fallback_judge_model,
            )
        elif judge_model:
            judge = build_judge_from_args(
                judge_model,
                judge_base_url=judge_base_url,
                fallback_judge_model=fallback_judge_model,
            )
        else:
            judge = None
        manifest = rescore_receipt(
            receipt,
            output_dir=output,
            task_path=task,
            trust_remote_code=trust_remote_code,
            judge=judge,
            filter_names=filter_names,
        )
        metrics_str = ", ".join(
            f"{k}={v.value:.4f}" for k, v in sorted(manifest.metrics.items())
        )
        console.print(
            f"[bold green]SCORED OFFLINE:[/bold green] {manifest.task_name} "
            f"({metrics_str}) -> {output or receipt}"
        )
        if manifest.metric_diff is not None:
            diff = manifest.metric_diff
            if diff.omitted:
                console.print(
                    f"[bold yellow]WARNING: Omitted metrics from source receipt: "
                    f"{', '.join(diff.omitted)}[/bold yellow]"
                )
            retained_s = ", ".join(diff.retained) if diff.retained else "none"
            added_s = ", ".join(diff.added) if diff.added else "none"
            omitted_s = ", ".join(diff.omitted) if diff.omitted else "none"
            console.print(
                f"Metric Diff: retained=[{retained_s}], added=[{added_s}], omitted=[{omitted_s}]"
            )
            for d in diff.deltas:
                sign = "+" if d.delta > 0 else ""
                console.print(
                    f"  {d.metric}: {d.previous_value:.4f} -> {d.new_value:.4f} "
                    f"({sign}{d.delta:.4f})"
                )
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@app.command("verify-receipt")
def cmd_verify_receipt(
    receipt: Annotated[Path, typer.Argument(help="Path to a Portable Eval Receipt directory.")],
    task: Annotated[
        Path | None, typer.Option("--task", help="Optional task YAML to cross-check SHA-256.")
    ] = None,
    source_paper: Annotated[
        Path | None,
        typer.Option("--source-paper", help="Optional source paper to cross-check SHA-256."),
    ] = None,
) -> None:
    """Verify SHA-256 integrity hashes and secret redaction for an Eval Receipt."""
    result = verify_receipt(receipt, task_path=task, source_paper_path=source_paper)
    if not result.valid:
        for err in result.errors:
            console.print(f"[bold red]FAILED:[/bold red] {redact_secrets(err)}")
        raise typer.Exit(code=1)
    console.print(f"[bold green]VERIFIED:[/bold green] {receipt}")


def _extract_receipt_decisions(receipt_dir: Path) -> list[str]:
    samples_path = receipt_dir / "samples.jsonl"
    if not samples_path.is_file():
        raise FileNotFoundError(f"Missing samples.jsonl in {receipt_dir}")
    decisions: list[str] = []
    for raw_line in samples_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        rec = ScoredSample.model_validate_json(line)
        if rec.filtered_responses:
            first_pipe = next(iter(rec.filtered_responses.values()))
            decisions.append(first_pipe[0] if first_pipe else "")
        elif rec.raw_responses:
            decisions.append(rec.raw_responses[0].text or "")
        else:
            decisions.append("")
    return decisions


@app.command("noise-floor")
def cmd_noise_floor(
    baseline: Annotated[Path, typer.Option("--baseline", help="Baseline Eval Receipt dir.")],
    perturbed: Annotated[Path, typer.Option("--perturbed", help="Perturbed Eval Receipt dir.")],
    perturbation: Annotated[
        str, typer.Option("--perturbation", help="Label for perturbation type.")
    ] = "restart",
) -> None:
    """Measure item-level flip rate across restarts, batch sizes, or engines."""
    try:
        base_dec = _extract_receipt_decisions(baseline)
        pert_dec = _extract_receipt_decisions(perturbed)
        report = measure_noise_floor(base_dec, pert_dec, perturbation=perturbation)
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None

    console.print(
        f"Noise Floor ({report.perturbation}): "
        f"n_decisions={report.n_decisions}, n_flips={report.n_flips}, "
        f"flip_rate={report.flip_rate:.4f} ({report.flip_rate * 100:.1f}%)"
    )


@app.command("ui")
def cmd_ui(
    host: Annotated[
        str, typer.Option("--host", help="Host interface to bind the Web Studio server.")
    ] = "127.0.0.1",
    port: Annotated[
        int, typer.Option("--port", help="Port for the Web Studio server.")
    ] = 8420,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Open Web Studio in your default browser."),
    ] = True,
    reload: Annotated[
        bool, typer.Option("--reload", help="Enable auto-reload for backend development.")
    ] = False,
    allow_unsafe_plugins: Annotated[
        bool,
        typer.Option(
            "--allow-unsafe-plugins",
            help="Allow Tier 3 Python plugins in Web Studio (unsafe for untrusted tasks).",
        ),
    ] = False,
) -> None:
    """Launch the local-first Evaluation Studio server and SPA."""
    import contextlib
    import importlib
    import webbrowser

    try:
        importlib.import_module("fastapi")
        uvicorn = importlib.import_module("uvicorn")
        try:
            importlib.import_module("python_multipart")
        except ImportError:
            importlib.import_module("multipart")
    except ImportError as exc:
        msg = redact_secrets(
            "Web Studio requires optional dependencies `evaluation-studio[web]` "
            f"(missing: {exc.name or exc}). "
            "Install with: pip install 'evaluation-studio[web]'."
        )
        console.print(f"[bold red]ERROR:[/bold red] {escape(msg)}")
        raise typer.Exit(code=1) from None

    try:
        server_mod = importlib.import_module("eval_studio.web.server")
    except ModuleNotFoundError as exc:
        if exc.name in {"eval_studio.web", "eval_studio.web.server"}:
            msg = redact_secrets(
                "Web Studio backend module 'eval_studio.web.server' is not available yet."
            )
        else:
            msg = redact_secrets(
                f"Web Studio failed to import '{exc.name}': {exc}. "
                "Install with: pip install 'evaluation-studio[web]'."
            )
        console.print(f"[bold red]ERROR:[/bold red] {escape(msg)}")
        raise typer.Exit(code=1) from None
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None

    create_app = getattr(server_mod, "create_app", None)
    if create_app is None or not callable(create_app):
        console.print(
            "[bold red]ERROR:[/bold red] "
            + escape(
                redact_secrets("eval_studio.web.server does not expose a callable create_app().")
            )
        )
        raise typer.Exit(code=1) from None

    browse_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    url = f"http://{browse_host}:{port}"
    console.print(f"[bold cyan]Evaluation Studio[/bold cyan] -> {url}")

    if open_browser:
        with contextlib.suppress(Exception):
            webbrowser.open(url)

    try:
        if reload:
            uvicorn.run(
                "eval_studio.web.server:create_app",
                host=host,
                port=port,
                reload=True,
                factory=True,
            )
        else:
            web_app = (
                create_app(allow_unsafe_plugins=True)
                if allow_unsafe_plugins
                else create_app()
            )
            uvicorn.run(web_app, host=host, port=port)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@app.command("import")
def cmd_import(
    source: Annotated[
        str,
        typer.Argument(help="Hugging Face ref (hf:<org>/<dataset>) or starter:<id>."),
    ],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Target tasks directory.")
    ] = Path("tasks"),
    config: Annotated[
        str | None, typer.Option("--config", help="Optional Hugging Face dataset config.")
    ] = None,
    split: Annotated[str, typer.Option("--split", help="Dataset split.")] = "test",
    limit: Annotated[int, typer.Option("--limit", help="Maximum rows to import.")] = 50,
    question_col: Annotated[
        str | None, typer.Option("--question-col", help="Question/prompt column name.")
    ] = None,
    target_col: Annotated[
        str | None, typer.Option("--target-col", help="Answer/target column name.")
    ] = None,
    choices_col: Annotated[
        str | None, typer.Option("--choices-col", help="Optional MCQA choices column name.")
    ] = None,
    task_name: Annotated[
        str | None, typer.Option("--name", help="Override generated task name.")
    ] = None,
    filename: Annotated[
        str | None, typer.Option("--filename", help="Output task YAML filename.")
    ] = None,
) -> None:
    """Import a Hugging Face dataset or offline clinical starter pack into tasks/."""
    from eval_studio.tasks.importers import import_hf_dataset, materialize_starter_template

    try:
        cleaned = source.strip()
        if cleaned.startswith("starter:"):
            res = materialize_starter_template(
                cleaned[len("starter:") :].strip(),
                tasks_dir=output_dir,
                filename=filename,
            )
        else:
            res = import_hf_dataset(
                cleaned,
                tasks_dir=output_dir,
                config=config,
                split=split,
                limit=limit,
                question_col=question_col,
                target_col=target_col,
                choices_col=choices_col,
                task_name=task_name,
                filename=filename,
            )
        console.print(
            f"[bold green]IMPORTED:[/bold green] {res.task_name} "
            f"({res.num_samples} samples, {res.output_type}) -> {res.task_path}"
        )
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@app.command("discover")
def cmd_discover(
    timeout: Annotated[
        float, typer.Option("--timeout", help="Per-endpoint probe timeout in seconds (<= 1.0).")
    ] = 0.8,
) -> None:
    """Discover local Ollama, LM Studio, vLLM, and llama.cpp inference servers."""
    from eval_studio.gateway.discovery import discover_local_endpoints

    endpoints = discover_local_endpoints(timeout_seconds=timeout)
    reachable_count = 0
    for ep in endpoints:
        if ep.reachable:
            reachable_count += 1
            model_list = ", ".join(m.id for m in ep.models) if ep.models else "(no models listed)"
            console.print(
                f"[bold green]ONLINE[/bold green] {ep.name} @ {ep.base_url} "
                f"({ep.latency_ms} ms): {model_list}"
            )
        else:
            console.print(f"[dim]OFFLINE[/dim] {ep.name} @ {ep.base_url}")
    console.print(f"Discovered {reachable_count}/{len(endpoints)} local inference server(s).")


@app.command("export")
def cmd_export(
    receipts: Annotated[
        list[Path],
        typer.Option("--receipts", help="One or more Portable Eval Receipt directories."),
    ],
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Export format: html | latex | markdown | zip."),
    ] = "html",
    out: Annotated[
        Path,
        typer.Option("--out", "-o", help="Destination file path for the deliverable."),
    ] = Path("evaluation-studio-report.html"),
    baseline: Annotated[
        str | None,
        typer.Option("--baseline", help="Optional baseline receipt ID or run_id."),
    ] = None,
    include_unreportable: Annotated[
        bool,
        typer.Option(
            "--include-unreportable",
            help="Include selection-biased metric-rerun receipts (marked exploratory).",
        ),
    ] = False,
) -> None:
    """Export publication tables, offline HTML report, or OSF reproducibility ZIP bundle."""
    from eval_studio.exports import (
        build_comparison_tables,
        build_reproducibility_bundle,
        build_standalone_html_report,
    )

    cleaned_fmt = fmt.strip().lower()
    if cleaned_fmt not in {"html", "latex", "markdown", "zip"}:
        console.print(
            f"[bold red]ERROR:[/bold red] Invalid --format '{fmt}'. "
            "Expected one of: html, latex, markdown, zip."
        )
        raise typer.Exit(code=2)

    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        if cleaned_fmt == "html":
            html_str = build_standalone_html_report(
                receipts,
                baseline_id=baseline,
                include_unreportable=include_unreportable,
            )
            out.write_text(html_str, encoding="utf-8")
        elif cleaned_fmt in {"latex", "markdown"}:
            res = build_comparison_tables(
                receipts,
                baseline_id=baseline,
                include_unreportable=include_unreportable,
            )
            content = res.latex if cleaned_fmt == "latex" else res.markdown
            out.write_text(content, encoding="utf-8")
            for w in res.warnings:
                console.print(f"[bold yellow]WARNING:[/bold yellow] {escape(w)}")
        else:
            build_reproducibility_bundle(
                receipts,
                out_zip_path=out,
                baseline_id=baseline,
                include_unreportable=include_unreportable,
            )
        console.print(f"[bold green]EXPORTED ({cleaned_fmt}):[/bold green] {out}")
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


triage_app = typer.Typer(
    name="triage",
    help="Annotate failed samples and export filtered triage slices as BYOT packs.",
    no_args_is_help=True,
)
app.add_typer(triage_app, name="triage")


@triage_app.command("tag")
def cmd_triage_tag(
    receipt: Annotated[Path, typer.Option("--receipt", help="Receipt directory or receipt ID.")],
    sample_id: Annotated[str, typer.Option("--sample-id", help="Target sample ID.")],
    tag: Annotated[
        list[str] | None,
        typer.Option("--tag", help="Failure tag(s) to assign (pass multiple times)."),
    ] = None,
    note: Annotated[str, typer.Option("--note", help="Optional reviewer note.")] = "",
) -> None:
    """Assign or clear failure triage tags and notes for a sample."""
    from eval_studio.cache.triage_store import TriageStore

    try:
        store = TriageStore()
        rid = receipt.name if receipt.exists() else str(receipt)
        rec = store.set_sample_triage(rid, sample_id, tags=tag or [], note=note)
        if rec is None:
            console.print(f"[bold yellow]CLEARED:[/bold yellow] {rid} / {sample_id}")
        else:
            console.print(
                f"[bold green]TAGGED:[/bold green] {rid} / {sample_id} -> "
                f"{', '.join(rec.tags) or '(note only)'}"
            )
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@triage_app.command("list")
def cmd_triage_list(
    receipt: Annotated[Path, typer.Option("--receipt", help="Receipt directory or receipt ID.")],
) -> None:
    """List saved failure triage annotations for a receipt."""
    from eval_studio.cache.triage_store import TriageStore

    store = TriageStore()
    rid = receipt.name if receipt.exists() else str(receipt)
    records = store.get_tags_for_receipt(rid)
    if not records:
        console.print(f"No triage annotations found for {rid}.")
        return
    for sid, rec in records.items():
        console.print(
            f"[cyan]{escape(sid)}[/cyan]: tags=\\[{escape(', '.join(rec.tags))}\\] "
            f"note={escape(rec.note)}"
        )


@triage_app.command("export-slice")
def cmd_triage_export_slice(
    receipt: Annotated[Path, typer.Option("--receipt", help="Source receipt directory.")],
    slug: Annotated[str, typer.Option("--slug", help="Output task slug under --tasks-dir.")],
    triage_filter: Annotated[
        str,
        typer.Option(
            "--filter",
            help=(
                "Triage filter: all|judge_pass_exact_fail|clinical_norm_rescue|"
                "truncated_thinking|latency_outlier|errors_only|tagged"
            ),
        ),
    ] = "all",
    tag: Annotated[
        str | None, typer.Option("--tag", help="Optional tag filter when --filter tagged.")
    ] = None,
    tasks_dir: Annotated[
        Path, typer.Option("--tasks-dir", help="Target tasks workspace directory.")
    ] = Path("tasks"),
) -> None:
    """Export a triage-filtered receipt slice as a runnable Tier 1 BYOT task pack."""
    from eval_studio.cache.triage_store import TriageStore
    from eval_studio.receipts.triage import SingleTriageFilter, stream_filtered_samples
    from eval_studio.tasks.slice_export import export_slice_as_byot_task

    try:
        samples_path = receipt / "samples.jsonl"
        if not samples_path.is_file():
            raise FileNotFoundError(f"Missing samples.jsonl in {receipt}")
        store = TriageStore()
        tmap = store.get_tags_for_receipt(receipt.name)
        valid_filters = {
            "all",
            "judge_pass_exact_fail",
            "clinical_norm_rescue",
            "truncated_thinking",
            "latency_outlier",
            "errors_only",
            "tagged",
        }
        if triage_filter not in valid_filters:
            raise ValueError(f"Invalid triage filter '{triage_filter}'.")
        tf_lit: SingleTriageFilter = triage_filter  # type: ignore[assignment]
        page = stream_filtered_samples(
            samples_path,
            offset=0,
            limit=None,
            triage_filter=tf_lit,
            tag=tag,
            triage_map=tmap,
        )
        res = export_slice_as_byot_task(
            samples=page.samples,
            tasks_dir=tasks_dir,
            slug=slug,
            source_receipt_ids=[receipt.name],
            triage_filter=triage_filter,
            failure_tags=[tag] if tag else (),
        )
        console.print(
            f"[bold green]SLICE EXPORTED:[/bold green] {res.task_name} "
            f"({res.num_samples} samples) -> {res.task_path}"
        )
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@app.command("ablate")
def cmd_ablate(
    task: Annotated[Path, typer.Option("--task", help="Path to BYOT task YAML.")],
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Root directory for ablation arm receipts.")
    ] = Path("receipts/ablation"),
    model: Annotated[
        str, typer.Option("--model", help="Locked target model backend (mock, http-byok).")
    ] = "mock",
    model_id: Annotated[
        str | None, typer.Option("--model-id", help="Locked target model ID.")
    ] = None,
    base_url: Annotated[
        str | None, typer.Option("--base-url", help="Optional HTTP base URL.")
    ] = None,
    thinking: Annotated[
        str, typer.Option("--thinking", help="Comma-separated enable_thinking values (false,true).")
    ] = "false",
    reasoning_effort: Annotated[
        str | None,
        typer.Option("--reasoning-effort", help="Comma-separated reasoning_effort values."),
    ] = None,
    filters: Annotated[
        str,
        typer.Option(
            "--filters",
            help="Comma-separated filter presets (e.g. none,clinical_normalize).",
        ),
    ] = "none",
    few_shot: Annotated[
        str, typer.Option("--few-shot", help="Comma-separated few-shot counts (e.g. 0,3).")
    ] = "0",
    max_cost_usd: Annotated[
        float, typer.Option("--max-cost-usd", help="Shared USD budget cap across all arms.")
    ] = 5.0,
    metric: Annotated[
        str | None, typer.Option("--metric", help="Primary metric for ablation comparison.")
    ] = None,
) -> None:
    """Run a controlled harness ablation sweep under a single locked model and budget cap."""
    import itertools
    import json

    from eval_studio.receipts.manifest import ReceiptManifest
    from eval_studio.stats.ablation import AblationArmInput, compute_harness_ablation

    try:
        thinking_vals = [
            v.strip().lower() in {"1", "true", "yes"}
            for v in thinking.split(",")
            if v.strip()
        ]
        effort_vals: list[str | None] = (
            [v.strip() for v in reasoning_effort.split(",") if v.strip()]
            if reasoning_effort
            else [None]
        )
        filter_vals = [v.strip() for v in filters.split(",") if v.strip()] or ["none"]
        few_shot_vals = [int(v.strip()) for v in few_shot.split(",") if v.strip()] or [0]

        combos = list(itertools.product(thinking_vals, effort_vals, filter_vals, few_shot_vals))
        remaining_budget = float(max_cost_usd)
        ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        ablation_group_id = f"ablate-{output.name}-{ts_tag}"
        arms: list[AblationArmInput] = []

        for idx, (thk, eff, flt, fs) in enumerate(combos, start=1):
            if remaining_budget <= 0:
                console.print(
                    "[bold yellow]BUDGET CAP:[/bold yellow] Stopping ablation sweep; "
                    "shared --max-cost-usd exhausted."
                )
                break
            arm_dir = output / f"arm_{idx:02d}"
            cfg = EvalRunConfig(
                model_backend=model,
                model_id=model_id or ("mock-deterministic" if model == "mock" else "gpt-4o-mini"),
                enable_thinking=thk,
                think_end_token="</think>" if thk else None,
                reasoning_effort=eff,
                limits=RuntimeLimits(max_cost_usd=remaining_budget),
            )
            eff_filters = [] if flt == "none" else [flt]
            manifest = run_evaluation(
                task,
                config=cfg,
                output_dir=arm_dir,
                base_url=base_url,
                filter_names=eff_filters or None,
                num_fewshot_override=fs,
                ablation_group_id=ablation_group_id,
            )
            remaining_budget = max(0.0, remaining_budget - float(manifest.total_cost_usd))
            samples_path = arm_dir / "samples.jsonl"
            scored = [
                ScoredSample.model_validate_json(line)
                for line in samples_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            arms.append(
                AblationArmInput(
                    receipt_id=arm_dir.name,
                    manifest=ReceiptManifest.model_validate(
                        json.loads((arm_dir / "manifest.json").read_text(encoding="utf-8"))
                    ),
                    samples=scored,
                )
            )

        if not arms:
            raise typer.Exit(code=1)
        res = compute_harness_ablation(arms, metric=metric)
        console.print(
            f"[bold cyan]Ablation Summary[/bold cyan] "
            f"(metric={res.metric}, model_locked={res.model_locked}, "
            f"varying={', '.join(res.varying_factors) or 'none'})"
        )
        for row in res.rows:
            delta_s = (
                f"{row.delta_vs_baseline:+.4f}"
                if row.delta_vs_baseline is not None
                else "base"
            )
            p_s = f"{row.p_adj_bh:.4f}" if row.p_adj_bh is not None else "--"
            console.print(
                f"  {row.receipt_id}: score={row.score * 100:.2f}% "
                f"delta={delta_s} p_adj={p_s} cost=${row.total_cost_usd:.4f} "
                f"factors={row.varying_values}"
            )
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[bold red]ERROR:[/bold red] {escape(redact_secrets(str(exc)))}")
        raise typer.Exit(code=1) from None


@app.command("gate")
def cmd_gate(
    candidate: Annotated[
        Path, typer.Option("--candidate", help="Candidate Portable Eval Receipt dir.")
    ],
    baseline: Annotated[
        Path | None,
        typer.Option("--baseline", help="Optional baseline receipt dir for delta check."),
    ] = None,
    metric: Annotated[
        str | None, typer.Option("--metric", help="Metric to gate (defaults to candidate primary).")
    ] = None,
    min_score: Annotated[
        float | None, typer.Option("--min-score", help="Minimum absolute score floor.")
    ] = None,
    max_regression: Annotated[
        float, typer.Option("--max-regression", help="Maximum allowed drop below baseline.")
    ] = 0.02,
    alpha: Annotated[float, typer.Option("--alpha", help="Significance alpha threshold.")] = 0.05,
    require_stat_sig: Annotated[
        bool,
        typer.Option(
            "--require-stat-sig/--no-require-stat-sig",
            help="Require statistical significance outside noise floor before failing regression.",
        ),
    ] = True,
    cluster_by: Annotated[
        str, typer.Option("--cluster-by", help="Cluster field: auto, none, or metadata key.")
    ] = "auto",
    max_critical_harm: Annotated[
        int, typer.Option("--max-critical-harm", help="Maximum allowed critical harm failures.")
    ] = 0,
    max_cost_usd: Annotated[
        float | None, typer.Option("--max-cost-usd", help="Maximum allowed total USD spend.")
    ] = None,
    max_p95_latency_ms: Annotated[
        float | None, typer.Option("--max-p95-latency-ms", help="Maximum allowed p95 latency (ms).")
    ] = None,
    allow_unreportable: Annotated[
        bool,
        typer.Option("--allow-unreportable", help="Allow selection-biased metric-mode reruns."),
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Emit JSON report to stdout.")
    ] = False,
    junit_xml: Annotated[
        Path | None, typer.Option("--junit-xml", help="Write JUnit XML report to path.")
    ] = None,
) -> None:
    """Evaluate cryptographic, safety, reportability, cost, and regression CI gates."""
    import json

    from eval_studio.core.gate import GatePolicy, evaluate_gate, render_gate_junit_xml

    policy = GatePolicy(
        metric=metric,
        min_score=min_score,
        max_regression=max_regression,
        alpha=alpha,
        require_stat_sig=require_stat_sig,
        cluster_by=cluster_by,
        max_critical_harm=max_critical_harm,
        max_cost_usd=max_cost_usd,
        max_p95_latency_ms=max_p95_latency_ms,
        allow_unreportable=allow_unreportable,
    )
    report = evaluate_gate(candidate, baseline_dir=baseline, policy=policy)
    if junit_xml is not None:
        junit_xml.parent.mkdir(parents=True, exist_ok=True)
        junit_xml.write_text(render_gate_junit_xml(report), encoding="utf-8")

    if json_output:
        payload = {
            "passed": report.passed,
            "exit_code": report.exit_code,
            "candidate_id": report.candidate_id,
            "baseline_id": report.baseline_id,
            "metric": report.metric,
            "summary": report.summary,
            "checks": [
                {
                    "name": c.name,
                    "passed": c.passed,
                    "severity": c.severity,
                    "message": redact_secrets(c.message),
                    "details": c.details,
                }
                for c in report.checks
            ],
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        status_tag = (
            "[bold green]GATE PASSED[/bold green]"
            if report.passed
            else "[bold red]GATE FAILED[/bold red]"
        )
        console.print(f"{status_tag} (candidate={report.candidate_id}, metric={report.metric})")
        for c in report.checks:
            mark = "[green]PASS[/green]" if c.passed else "[red]FAIL[/red]"
            console.print(f"  [{mark}] {c.name}: {escape(redact_secrets(c.message))}")

    raise typer.Exit(code=report.exit_code)


def main() -> None:
    """Console script entry point."""
    app()
