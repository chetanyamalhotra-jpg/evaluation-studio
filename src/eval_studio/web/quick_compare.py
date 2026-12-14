"""Quick Compare Scratchpad backend orchestration, SSE streaming, and export helpers."""

from __future__ import annotations

import asyncio
import csv
import re
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from fastapi import HTTPException

from eval_studio import __version__
from eval_studio.core.execution import (
    compose_filter_ensembles,
    validate_filter_names,
)
from eval_studio.core.runner import (
    _aggregate_scored_samples,
    _apply_thinking_strip,
    _instantiate_gateway,
    _score_sample,
    _write_receipt_bundle,
    build_judge_from_args,
    build_judge_jury_from_args,
)
from eval_studio.core.schema import (
    EvalRequest,
    EvalResponse,
    FilterConfig,
    FilterEnsembleSpec,
    OutputType,
    Sample,
    ScoredSample,
    TaskSpec,
    TrustTier,
)
from eval_studio.gateway.base import InferenceGateway
from eval_studio.gateway.cost import CostBudgetExceededError, CostGuard
from eval_studio.gateway.http import HttpBYOKGateway
from eval_studio.gateway.secrets import contains_secret, redact_object, redact_secrets
from eval_studio.paper.compiler import sha256_file
from eval_studio.receipts.manifest import ReceiptManifest, build_reproduce_command
from eval_studio.receipts.verify import verify_receipt
from eval_studio.scoring.judge import LLMJudge, MultiJudgeJury
from eval_studio.tasks.validator import validate_task_spec
from eval_studio.web.routes_byok import _PROVIDER_PRESETS
from eval_studio.web.schemas import (
    QuickCompareCellResult,
    QuickCompareEstimateResponse,
    QuickComparePromptItem,
    QuickCompareRequest,
    QuickCompareSaveReceiptsResponse,
    QuickCompareSaveTaskRequest,
    QuickCompareSaveTaskResponse,
    QuickCompareTargetEstimate,
    QuickCompareTargetSpec,
    RunStatusLiteral,
)
from eval_studio.web.server import AppState

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ALLOWED_TASK_SUFFIXES: frozenset[str] = frozenset({".yaml", ".yml"})


@dataclass
class QuickCompareRecord:
    """In-memory runtime state and SSE event stream for a Quick Compare session."""

    compare_id: str
    request: QuickCompareRequest
    prompts: list[QuickComparePromptItem]
    targets: list[QuickCompareTargetSpec]
    status: RunStatusLiteral = "queued"
    cells: list[QuickCompareCellResult] = field(default_factory=list)
    scored_by_target: dict[int, list[ScoredSample]] = field(default_factory=dict)
    spent_usd: float = 0.0
    max_cost_usd: float | None = None
    saved_receipt_ids: list[str] = field(default_factory=list)
    error: str | None = None
    events: deque[tuple[int, dict[str, Any]]] = field(
        default_factory=lambda: deque(maxlen=1000)
    )
    next_event_id: int = 1
    done: bool = False
    task: asyncio.Task[None] | None = None
    notify: asyncio.Event = field(default_factory=asyncio.Event)

    def push_event(self, event_name: str, payload: dict[str, Any]) -> None:
        safe_payload = redact_object({"event": event_name, **payload})
        ev_id = self.next_event_id
        self.next_event_id += 1
        self.events.append((ev_id, safe_payload))
        self.notify.set()


def _lookup_target_pricing(
    target: QuickCompareTargetSpec,
) -> tuple[float, float]:
    in_price = 0.0
    out_price = 0.0
    lowered = target.model_id.strip().lower()
    for preset in _PROVIDER_PRESETS:
        for model in preset.models:
            if model.id.lower() == lowered:
                in_price = model.input_usd_per_1m
                out_price = model.output_usd_per_1m
                break
    if target.pricing_override is not None:
        if target.pricing_override.input_usd_per_1m is not None:
            in_price = target.pricing_override.input_usd_per_1m
        if target.pricing_override.output_usd_per_1m is not None:
            out_price = target.pricing_override.output_usd_per_1m
    return in_price, out_price


def estimate_quick_compare(req: QuickCompareRequest) -> QuickCompareEstimateResponse:
    """Compute per-target and judge pre-flight USD cost estimate for Quick Compare."""
    n_prompts = len(req.prompts)
    avg_prompt_tokens = max(
        1,
        sum(len(p.prompt.split()) for p in req.prompts) // max(1, n_prompts),
    )
    max_gen_toks = 512

    judge_in_price = 0.0
    judge_out_price = 0.0
    jury_members = list(req.judge_jury)
    judge_enabled = bool(jury_members) or bool(req.judge_model)
    if jury_members:
        for jm in jury_members:
            j_lower = jm.model_id.strip().lower()
            for preset in _PROVIDER_PRESETS:
                for m in preset.models:
                    if m.id.lower() == j_lower:
                        judge_in_price += m.input_usd_per_1m
                        judge_out_price += m.output_usd_per_1m
                        break
    elif req.judge_model:
        j_lower = req.judge_model.strip().lower()
        for preset in _PROVIDER_PRESETS:
            for m in preset.models:
                if m.id.lower() == j_lower:
                    judge_in_price = m.input_usd_per_1m
                    judge_out_price = m.output_usd_per_1m
                    break

    guard = CostGuard(max_cost_usd=req.max_cost_usd)
    per_target: list[QuickCompareTargetEstimate] = []
    total_target_usd = 0.0
    total_judge_usd = 0.0

    for idx, target in enumerate(req.targets):
        in_price, out_price = _lookup_target_pricing(target)
        est = guard.estimate_run(
            n_samples=n_prompts,
            avg_prompt_tokens=avg_prompt_tokens,
            max_gen_toks=max_gen_toks,
            repeats=1,
            input_usd_per_1m=in_price,
            output_usd_per_1m=out_price,
            judge_enabled=judge_enabled,
            judge_input_usd_per_1m=judge_in_price,
            judge_output_usd_per_1m=judge_out_price,
        )
        per_target.append(
            QuickCompareTargetEstimate(
                target_index=idx,
                model_id=target.model_id,
                backend=target.model_backend,
                prompt_tokens=est.target_prompt_tokens,
                completion_tokens=est.target_completion_tokens,
                estimated_usd=est.target_usd,
            )
        )
        total_target_usd += est.target_usd
        total_judge_usd += est.judge_usd

    total_usd = total_target_usd + total_judge_usd
    exceeds = req.max_cost_usd is not None and total_usd > req.max_cost_usd
    return QuickCompareEstimateResponse(
        n_prompts=n_prompts,
        n_targets=len(req.targets),
        per_target=per_target,
        target_usd=total_target_usd,
        judge_usd=total_judge_usd,
        total_usd=total_usd,
        exceeds_max_cost=exceeds,
    )


def _build_qc_ensembles(
    filter_names: list[str],
    *,
    enable_thinking: bool,
    think_end_token: str | None,
) -> list[FilterEnsembleSpec]:
    steps: list[FilterConfig] = []
    if enable_thinking and think_end_token:
        steps.append(
            FilterConfig(name="think_strip", params={"think_end_token": think_end_token})
        )
    for name in filter_names:
        steps.append(FilterConfig(name=name))
    ens_name = "+".join(filter_names) if filter_names else "default"
    return [FilterEnsembleSpec(name=ens_name, steps=steps)]


def _score_quick_compare_cell(
    *,
    sample_id: str,
    prompt_text: str,
    reference_answer: str | None,
    raw_resp: EvalResponse,
    target: QuickCompareTargetSpec,
    filter_names: list[str],
    metrics_list: list[str],
    judge: LLMJudge | MultiJudgeJury | None,
) -> tuple[ScoredSample, dict[str, float], str]:
    ensembles = _build_qc_ensembles(
        filter_names,
        enable_thinking=target.enable_thinking,
        think_end_token=target.think_end_token,
    )
    ens_name = ensembles[0].name
    stripped_resp = _apply_thinking_strip(
        raw_resp,
        enable_thinking=target.enable_thinking,
        think_end_token=target.think_end_token,
    )
    has_ref = bool(reference_answer and reference_answer.strip())
    spec = TaskSpec(
        name="quick_compare",
        output_type=OutputType.GENERATE_UNTIL,
        metrics=list(metrics_list) if has_ref else [],
        filter_ensembles=ensembles,
    )
    sample = Sample(
        sample_id=sample_id,
        input_text=prompt_text,
        target=reference_answer.strip() if has_ref and reference_answer is not None else "",
    )
    scored = _score_sample(
        spec,
        sample,
        [stripped_resp],
        enable_thinking=target.enable_thinking,
        think_end_token=target.think_end_token,
        judge=judge,
    )
    cell_metrics = dict(scored.metrics.get(ens_name, {}))
    filtered_list = scored.filtered_responses.get(ens_name, [])
    pred_text = filtered_list[0] if filtered_list else (stripped_resp.text or "")
    return scored, cell_metrics, pred_text


def launch_quick_compare(
    req: QuickCompareRequest,
    state: AppState,
) -> QuickCompareRecord:
    """Validate Quick Compare filters and start async multi-target SSE execution."""
    try:
        cleaned_filters = validate_filter_names(req.filters) if req.filters else []
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=redact_secrets(f"Unknown filter in Quick Compare request: {exc}"),
        ) from exc

    compare_id = f"qc-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    normalized_prompts = [
        QuickComparePromptItem(
            sample_id=(
                p.sample_id.strip() if p.sample_id and p.sample_id.strip() else f"qc-{i + 1:02d}"
            ),
            prompt=p.prompt,
            reference_answer=p.reference_answer,
        )
        for i, p in enumerate(req.prompts)
    ]

    record = QuickCompareRecord(
        compare_id=compare_id,
        request=req,
        prompts=normalized_prompts,
        targets=list(req.targets),
        status="queued",
        max_cost_usd=req.max_cost_usd,
    )
    with state.lock:
        state.runs_state[f"qc:{compare_id}"] = record

    async def _execute() -> None:
        record.status = "running"
        total_cells = len(normalized_prompts) * len(record.targets)
        record.push_event(
            "qc_started",
            {
                "compare_id": compare_id,
                "n_prompts": len(normalized_prompts),
                "n_targets": len(record.targets),
                "total_cells": total_cells,
            },
        )
        cost_guard = CostGuard(max_cost_usd=req.max_cost_usd)
        gateways: list[InferenceGateway] = []
        for target in record.targets:
            in_price, out_price = _lookup_target_pricing(target)
            token_pricing = {
                "input_usd_per_1m": in_price,
                "output_usd_per_1m": out_price,
            }
            gw = _instantiate_gateway(
                target.model_backend,
                target.model_id,
                base_url=target.base_url,
                cost_guard=cost_guard,
                token_pricing=token_pricing,
                max_concurrent=req.concurrency,
            )
            gateways.append(gw)

        if len(req.judge_jury) >= 2:
            judge: LLMJudge | MultiJudgeJury | None = build_judge_jury_from_args(
                [jm.model_id for jm in req.judge_jury],
                judge_base_urls=[jm.base_url for jm in req.judge_jury],
                aggregation=req.jury_aggregation,
                cost_guard=cost_guard,
            )
        elif len(req.judge_jury) == 1:
            judge = build_judge_from_args(
                req.judge_jury[0].model_id,
                judge_base_url=req.judge_jury[0].base_url,
                fallback_judge_model=req.fallback_judge_model,
                cost_guard=cost_guard,
            )
        elif req.judge_model:
            judge = build_judge_from_args(
                req.judge_model,
                judge_base_url=req.judge_base_url,
                fallback_judge_model=req.fallback_judge_model,
                cost_guard=cost_guard,
            )
        else:
            judge = None

        sem = asyncio.Semaphore(max(1, req.concurrency))
        stop_event = asyncio.Event()
        budget_err: CostBudgetExceededError | None = None
        cell_lock = asyncio.Lock()

        async def _run_cell(p_idx: int, prompt_item: QuickComparePromptItem, t_idx: int) -> None:
            nonlocal budget_err
            if stop_event.is_set():
                return
            target = record.targets[t_idx]
            gw = gateways[t_idx]
            sid = prompt_item.sample_id or f"qc-{p_idx + 1:02d}"
            eval_req = EvalRequest(
                request_id=f"{compare_id}-t{t_idx}-{sid}",
                sample_id=sid,
                task_name="quick_compare",
                output_type=OutputType.GENERATE_UNTIL,
                context=prompt_item.prompt,
                generation_kwargs={"max_gen_toks": 512},
            )
            async with sem:
                if stop_event.is_set():
                    return
                try:
                    if isinstance(gw, HttpBYOKGateway):
                        resps = await gw.agenerate_until([eval_req])
                    else:
                        resps = await asyncio.to_thread(gw.generate_until, [eval_req])
                    raw_resp = resps[0]
                    scored, cell_metrics, pred_text = await asyncio.to_thread(
                        _score_quick_compare_cell,
                        sample_id=sid,
                        prompt_text=prompt_item.prompt,
                        reference_answer=prompt_item.reference_answer,
                        raw_resp=raw_resp,
                        target=target,
                        filter_names=cleaned_filters,
                        metrics_list=list(req.metrics),
                        judge=judge,
                    )
                    cost_usd = float(raw_resp.metadata.get("cost_usd", 0.0))
                    cell = QuickCompareCellResult(
                        sample_id=sid,
                        target_index=t_idx,
                        model_id=gw.model_id,
                        backend=gw.backend_name,
                        response_text=raw_resp.text or "",
                        filtered_text=pred_text,
                        reasoning_trace=raw_resp.reasoning_trace,
                        thinking_truncated=raw_resp.thinking_truncated,
                        latency_ms=raw_resp.latency_ms,
                        prompt_tokens=raw_resp.usage.prompt_tokens,
                        completion_tokens=raw_resp.usage.completion_tokens,
                        cost_usd=cost_usd,
                        metrics=cell_metrics,
                    )
                    async with cell_lock:
                        record.cells.append(cell)
                        record.scored_by_target.setdefault(t_idx, []).append(scored)
                        record.spent_usd = cost_guard.spent_usd
                        record.push_event(
                            "qc_cell_completed",
                            {
                                "compare_id": compare_id,
                                "cell": cell.model_dump(mode="json"),
                                "spent_usd": record.spent_usd,
                                "completed_cells": len(record.cells),
                                "total_cells": total_cells,
                            },
                        )
                except CostBudgetExceededError as exc:
                    if budget_err is None:
                        budget_err = exc
                    stop_event.set()
                except Exception as exc:
                    redacted = redact_secrets(str(exc))
                    err_resp = EvalResponse(
                        request_id=eval_req.request_id,
                        sample_id=sid,
                        text=None,
                        backend=gw.backend_name,
                        model_id=gw.model_id,
                        metadata={"error": redacted},
                    )
                    scored = ScoredSample(
                        sample_id=sid,
                        task_name="quick_compare",
                        input_text=prompt_item.prompt,
                        target=prompt_item.reference_answer or "",
                        raw_responses=[err_resp],
                        filtered_responses={},
                        metrics={"default": {}},
                    )
                    cell = QuickCompareCellResult(
                        sample_id=sid,
                        target_index=t_idx,
                        model_id=gw.model_id,
                        backend=gw.backend_name,
                        response_text="",
                        filtered_text="",
                        error=redacted,
                    )
                    async with cell_lock:
                        record.cells.append(cell)
                        record.scored_by_target.setdefault(t_idx, []).append(scored)
                        record.push_event(
                            "qc_cell_completed",
                            {
                                "compare_id": compare_id,
                                "cell": cell.model_dump(mode="json"),
                                "spent_usd": record.spent_usd,
                                "completed_cells": len(record.cells),
                                "total_cells": total_cells,
                            },
                        )

        try:
            coros = [
                _run_cell(p_idx, p_item, t_idx)
                for p_idx, p_item in enumerate(normalized_prompts)
                for t_idx in range(len(record.targets))
            ]
            await asyncio.gather(*coros)
            record.spent_usd = cost_guard.spent_usd

            if budget_err is not None:
                redacted_err = redact_secrets(str(budget_err))
                record.status = "budget_exceeded"
                record.error = redacted_err
                record.done = True
                record.push_event(
                    "budget_exceeded",
                    {
                        "compare_id": compare_id,
                        "spent_usd": record.spent_usd,
                        "max_cost_usd": record.max_cost_usd,
                        "error": redacted_err,
                    },
                )
            else:
                record.status = "completed"
                record.done = True
                record.push_event(
                    "completed",
                    {
                        "compare_id": compare_id,
                        "spent_usd": record.spent_usd,
                        "total_cells": len(record.cells),
                    },
                )
        except Exception as exc:
            redacted = redact_secrets(str(exc))
            record.status = "failed"
            record.error = redacted
            record.done = True
            record.push_event("error", {"compare_id": compare_id, "error": redacted})

    record.task = asyncio.create_task(_execute())
    return record


def save_quick_compare_receipts(
    record: QuickCompareRecord,
    state: AppState,
) -> QuickCompareSaveReceiptsResponse:
    """Persist each Quick Compare target's outputs as a verified Portable Eval Receipt."""
    if not record.scored_by_target:
        raise HTTPException(
            status_code=422,
            detail="No scored cells available to save as receipts.",
        )

    cleaned_filters = (
        validate_filter_names(record.request.filters) if record.request.filters else []
    )
    filter_ensembles = compose_filter_ensembles(cleaned_filters) if cleaned_filters else []
    prompt_order = {
        (p.sample_id or f"qc-{idx + 1:02d}"): idx
        for idx, p in enumerate(record.prompts)
    }

    receipt_ids: list[str] = []
    verified: list[bool] = []

    for t_idx, target in enumerate(record.targets):
        samples_list = list(record.scored_by_target.get(t_idx, []))
        if not samples_list:
            continue
        samples_list.sort(key=lambda s: prompt_order.get(s.sample_id, 9999))

        safe_model = _SAFE_ID_RE.sub("_", target.model_id).strip("._") or f"target_{t_idx}"
        dir_name = f"quick_compare__{safe_model}__{record.compare_id[-6:]}-t{t_idx}"
        out_dir = (state.config.receipts_dir / dir_name).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        task_yaml_path = out_dir / "task.yaml"
        task_spec = TaskSpec(
            name=f"quick_compare_{record.compare_id}",
            trust_tier=TrustTier.TIER1_ZERO_CODE,
            output_type=OutputType.GENERATE_UNTIL,
            doc_to_text="{{ input_text }}",
            doc_to_target="{{ target }}",
            metrics=list(record.request.metrics) or ["exact_match"],
            filter_ensembles=filter_ensembles,
        )
        task_yaml_path.write_text(
            yaml.safe_dump(task_spec.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        task_sha256 = sha256_file(task_yaml_path)

        total_pt = sum(
            r.usage.prompt_tokens for s in samples_list for r in s.raw_responses
        )
        total_ct = sum(
            r.usage.completion_tokens for s in samples_list for r in s.raw_responses
        )
        total_cost = sum(
            float(r.metadata.get("cost_usd", 0.0))
            for s in samples_list
            for r in s.raw_responses
        )
        metrics = _aggregate_scored_samples(
            samples_list,
            bootstrap_iters=200,
            bootstrap_seed=1234,
        )
        repro = build_reproduce_command(
            task_path=str(task_yaml_path),
            model_backend=target.model_backend,
            output_dir=str(out_dir),
            model_id=target.model_id,
            base_url=target.base_url,
            judge_model=record.request.judge_model,
            judge_base_url=record.request.judge_base_url,
            fallback_judge_model=record.request.fallback_judge_model,
            concurrency=record.request.concurrency,
            max_cost_usd=record.request.max_cost_usd,
            enable_thinking=target.enable_thinking,
            think_end_token=target.think_end_token,
            filters=cleaned_filters or None,
        )
        manifest = ReceiptManifest(
            harness_version=__version__,
            run_id=f"{record.compare_id}-t{t_idx}",
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            backend=target.model_backend,
            model_id=target.model_id,
            task_name=task_spec.name,
            task_sha256=task_sha256,
            samples_sha256="",
            task_path=str(task_yaml_path),
            total_prompt_tokens=total_pt,
            total_completion_tokens=total_ct,
            total_cost_usd=total_cost,
            reproduce_command=repro,
            redacted_config={
                "model_backend": target.model_backend,
                "model_id": target.model_id,
                "base_url": target.base_url,
                "filter_ensembles": [fe.model_dump(mode="json") for fe in filter_ensembles],
                "filters": cleaned_filters,
                "enable_thinking": target.enable_thinking,
                "think_end_token": target.think_end_token,
            },
            metrics=metrics,
        )
        _write_receipt_bundle(out_dir, manifest, samples_list)
        ver = verify_receipt(out_dir)
        receipt_ids.append(dir_name)
        verified.append(ver.valid)

    record.saved_receipt_ids = receipt_ids
    return QuickCompareSaveReceiptsResponse(
        compare_id=record.compare_id,
        receipt_ids=receipt_ids,
        verified=verified,
    )


def save_quick_compare_task(
    record: QuickCompareRecord,
    req: QuickCompareSaveTaskRequest,
    state: AppState,
) -> QuickCompareSaveTaskResponse:
    """Save Quick Compare prompts as a validated Tier 1 CSV + YAML task under tasks/."""
    raw_filename = req.filename.strip()
    if not raw_filename or "\x00" in raw_filename:
        raise HTTPException(status_code=422, detail="Task filename must be non-empty.")

    tasks_root = state.config.tasks_dir.resolve()
    if Path(raw_filename).is_absolute() or "/" in raw_filename or "\\" in raw_filename:
        raise HTTPException(
            status_code=403,
            detail="Task filename must be a plain filename inside tasks/.",
        )
    if raw_filename in {".", ".."} or ".." in Path(raw_filename).parts:
        raise HTTPException(status_code=403, detail="Path traversal is not allowed.")

    candidate_name = raw_filename
    if Path(candidate_name).suffix == "":
        candidate_name = f"{candidate_name}.yaml"
    elif Path(candidate_name).suffix.lower() not in _ALLOWED_TASK_SUFFIXES:
        raise HTTPException(
            status_code=422,
            detail="Task filename must end with .yaml or .yml.",
        )

    dest_path = (tasks_root / candidate_name).resolve()
    if not dest_path.is_relative_to(tasks_root):
        raise HTTPException(status_code=403, detail="Task destination escapes tasks_dir.")

    for item in record.prompts:
        if contains_secret(item.prompt) or (
            item.reference_answer and contains_secret(item.reference_answer)
        ):
            raise HTTPException(
                status_code=422,
                detail="Quick Compare prompt or reference contains an embedded secret.",
            )

    task_stem = _SAFE_ID_RE.sub("_", Path(candidate_name).stem).strip("._") or "quick_compare"
    task_name = (req.task_name.strip() if req.task_name and req.task_name.strip() else task_stem)
    datasets_dir = (tasks_root / "datasets").resolve()
    datasets_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (datasets_dir / f"{task_stem}.csv").resolve()
    if not csv_path.is_relative_to(datasets_dir):
        raise HTTPException(status_code=403, detail="Dataset path escapes tasks/datasets/.")

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sample_id", "input_text", "target"])
        writer.writeheader()
        for idx, item in enumerate(record.prompts):
            writer.writerow(
                {
                    "sample_id": item.sample_id or f"qc-{idx + 1:02d}",
                    "input_text": item.prompt,
                    "target": item.reference_answer or "",
                }
            )

    raw_filters = req.filters if req.filters else list(record.request.filters)
    try:
        cleaned_filters = validate_filter_names(raw_filters) if raw_filters else []
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=redact_secrets(f"Invalid filter in save-task request: {exc}"),
        ) from exc

    filter_ensembles = (
        [
            FilterEnsembleSpec(
                name="+".join(cleaned_filters),
                steps=[FilterConfig(name=f) for f in cleaned_filters],
            ).model_dump(mode="json")
        ]
        if cleaned_filters
        else []
    )
    task_payload: dict[str, Any] = {
        "name": task_name,
        "version": "1.0.0",
        "trust_tier": TrustTier.TIER1_ZERO_CODE.value,
        "output_type": OutputType.GENERATE_UNTIL.value,
        "dataset_path": f"datasets/{csv_path.name}",
        "doc_to_text": "{{ input_text }}",
        "doc_to_target": "{{ target }}",
        "metrics": list(req.metrics) or ["exact_match"],
    }
    if filter_ensembles:
        task_payload["filter_ensembles"] = filter_ensembles

    spec = TaskSpec.model_validate(task_payload)
    val = validate_task_spec(spec, base_dir=tasks_root)
    if not val.valid:
        raise HTTPException(status_code=422, detail="; ".join(val.errors))

    tasks_root.mkdir(parents=True, exist_ok=True)
    dest_path.write_text(
        yaml.safe_dump(task_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    ws = state.config.workspace_dir.resolve()
    rel_task = (
        dest_path.relative_to(ws).as_posix()
        if dest_path.is_relative_to(ws)
        else dest_path.as_posix()
    )
    rel_ds = (
        csv_path.relative_to(ws).as_posix()
        if csv_path.is_relative_to(ws)
        else csv_path.as_posix()
    )
    return QuickCompareSaveTaskResponse(
        task_path=rel_task,
        dataset_path=rel_ds,
        task_name=task_name,
    )
