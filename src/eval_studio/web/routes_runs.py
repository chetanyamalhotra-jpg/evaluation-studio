"""Run Launcher, Pre-Flight Cost Estimation, Resume, Quick Compare, and SSE Telemetry."""

from __future__ import annotations

import asyncio
import itertools
import json
import re
import uuid
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, cast

import yaml
from fastapi import APIRouter, Depends, Header, HTTPException, Query
from fastapi.responses import StreamingResponse

from eval_studio.cache.run_state import RunStateStore
from eval_studio.core.config import EvalRunConfig, RuntimeLimits
from eval_studio.core.execution import validate_filter_names
from eval_studio.core.runner import (
    build_judge_from_args,
    build_judge_jury_from_args,
    run_evaluation,
)
from eval_studio.core.schema import OlmesConfig, validate_thinking_output_type
from eval_studio.gateway.cost import BudgetLedger, CostBudgetExceededError, CostGuard
from eval_studio.gateway.secrets import redact_object, redact_secrets
from eval_studio.paper.compiler import sha256_file
from eval_studio.tasks.loader import load_samples, load_task_spec
from eval_studio.web.quick_compare import (
    QuickCompareRecord,
    estimate_quick_compare,
    launch_quick_compare,
    save_quick_compare_receipts,
    save_quick_compare_task,
)
from eval_studio.web.routes_byok import _PROVIDER_PRESETS
from eval_studio.web.schemas import (
    AblationSweepArmPreview,
    AblationSweepEstimateResponse,
    AblationSweepLaunchResponse,
    AblationSweepRequest,
    CostEstimateResponse,
    QuickCompareEstimateResponse,
    QuickCompareLaunchResponse,
    QuickCompareRequest,
    QuickCompareSaveReceiptsResponse,
    QuickCompareSaveTaskRequest,
    QuickCompareSaveTaskResponse,
    QuickCompareStatusResponse,
    RunHistoryItem,
    RunLaunchRequest,
    RunLaunchResponse,
    RunsListResponse,
    RunStatusLiteral,
    RunStatusResponse,
)
from eval_studio.web.server import (
    AppState,
    assert_unsafe_plugins_allowed,
    get_studio_state,
)

router = APIRouter(prefix="/api/runs", tags=["runs"])

StateDep = Annotated[AppState, Depends(get_studio_state)]

_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
_RESUMABLE_STATUSES = frozenset({"budget_exceeded", "failed", "running", "queued"})


@dataclass
class ActiveRunRecord:
    """In-memory telemetry state and SSE event log for a launched run."""

    run_id: str
    output_dir: Path
    status: RunStatusLiteral = "queued"
    total_samples: int = 0
    completed_samples: int = 0
    spent_usd: float = 0.0
    max_cost_usd: float | None = None
    manifest: dict[str, Any] | None = None
    error: str | None = None
    receipt_ids: list[str] = field(default_factory=list)
    ablation_group_id: str | None = None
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


def resolve_task_path(raw_path: str, state: AppState) -> Path:
    """Resolve a workspace/examples/tasks task YAML path safely."""
    cleaned = raw_path.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="task_path must be non-empty.")

    candidate = Path(cleaned)
    ws = state.config.workspace_dir.resolve()
    ex = state.config.examples_dir.resolve()
    tsk = state.config.tasks_dir.resolve()
    allowed_roots = [ws, ex, tsk]

    resolved_candidates: list[Path] = []
    if candidate.is_absolute():
        resolved_candidates.append(candidate.resolve())
    else:
        resolved_candidates.append((ws / candidate).resolve())
        resolved_candidates.append((tsk / candidate).resolve())
        if cleaned.startswith("examples/"):
            rel = cleaned[len("examples/") :]
            resolved_candidates.append((ex / rel).resolve())
        else:
            resolved_candidates.append((ex / candidate).resolve())

    for resolved in resolved_candidates:
        if any(resolved.is_relative_to(root) for root in allowed_roots) and resolved.is_file():
            return resolved

    for resolved in resolved_candidates:
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise HTTPException(
                status_code=400,
                detail="Access denied: task_path must reside inside the workspace.",
            )
    raise HTTPException(status_code=404, detail=f"Task YAML not found: {raw_path}")


def _lookup_preset_pricing(model_id: str) -> tuple[float, float]:
    lowered = model_id.strip().lower()
    for preset in _PROVIDER_PRESETS:
        for model in preset.models:
            if model.id.lower() == lowered:
                return model.input_usd_per_1m, model.output_usd_per_1m
    return 0.0, 0.0


def _compute_cost_estimate(req: RunLaunchRequest, state: AppState) -> CostEstimateResponse:
    assert_unsafe_plugins_allowed(state, trust_remote_code=req.trust_remote_code)
    task_path = resolve_task_path(req.task_path, state)
    try:
        spec = load_task_spec(task_path, trust_remote_code=req.trust_remote_code)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=redact_secrets(f"Failed to load task spec: {exc}"),
        ) from exc

    if spec.subtasks:
        all_samples_count = 0
        word_counts: list[int] = []
        for sub_ref in spec.subtasks:
            sub_path = (task_path.parent / sub_ref).resolve()
            if sub_path.is_file():
                sub_spec = load_task_spec(sub_path, trust_remote_code=req.trust_remote_code)
                sub_samples = load_samples(sub_spec, base_dir=sub_path.parent)
                if req.limit is not None:
                    sub_samples = sub_samples[: req.limit]
                all_samples_count += len(sub_samples)
                word_counts.extend(len(s.input_text.split()) for s in sub_samples)
        n_samples = all_samples_count
        avg_prompt_tokens = (
            max(1, sum(word_counts) // max(1, len(word_counts))) if word_counts else 32
        )
    else:
        samples = load_samples(spec, base_dir=task_path.parent)
        if req.limit is not None:
            samples = samples[: req.limit]
        n_samples = len(samples)
        avg_prompt_tokens = (
            max(1, sum(len(s.input_text.split()) for s in samples) // max(1, len(samples)))
            if samples
            else 32
        )

    raw_pricing = spec.metadata.get("pricing")
    spec_pricing: dict[str, float] = {}
    if isinstance(raw_pricing, dict):
        for k, v in raw_pricing.items():
            if isinstance(v, (int, float)):
                spec_pricing[str(k)] = float(v)

    preset_in, preset_out = _lookup_preset_pricing(req.model_id)
    in_price = spec_pricing.get("input_usd_per_1m", preset_in)
    out_price = spec_pricing.get("output_usd_per_1m", preset_out)
    judge_in_price = spec_pricing.get("judge_input_usd_per_1m", 0.0)
    judge_out_price = spec_pricing.get("judge_output_usd_per_1m", 0.0)

    jury_members = list(req.judge_jury)
    if jury_members:
        judge_in_price = 0.0
        judge_out_price = 0.0
        for jm in jury_members:
            j_in, j_out = _lookup_preset_pricing(jm.model_id)
            judge_in_price += j_in
            judge_out_price += j_out
    elif req.judge_model:
        j_in, j_out = _lookup_preset_pricing(req.judge_model)
        if judge_in_price == 0.0:
            judge_in_price = j_in
        if judge_out_price == 0.0:
            judge_out_price = j_out

    if req.pricing_override is not None:
        if req.pricing_override.input_usd_per_1m is not None:
            in_price = req.pricing_override.input_usd_per_1m
        if req.pricing_override.output_usd_per_1m is not None:
            out_price = req.pricing_override.output_usd_per_1m
        if req.pricing_override.judge_input_usd_per_1m is not None:
            judge_in_price = req.pricing_override.judge_input_usd_per_1m
        if req.pricing_override.judge_output_usd_per_1m is not None:
            judge_out_price = req.pricing_override.judge_output_usd_per_1m

    repeats = max(req.repeats, int(spec.generation_kwargs.get("repeats", 1)))
    max_gen_toks = int(spec.generation_kwargs.get("max_gen_toks", 128))
    judge_enabled = (
        bool(jury_members)
        or bool(req.judge_model)
        or bool(spec.metadata.get("judge_enabled", False))
    )

    guard = CostGuard(max_cost_usd=req.max_cost_usd)
    est = guard.estimate_run(
        n_samples=n_samples,
        avg_prompt_tokens=avg_prompt_tokens,
        max_gen_toks=max_gen_toks,
        repeats=repeats,
        input_usd_per_1m=in_price,
        output_usd_per_1m=out_price,
        judge_enabled=judge_enabled,
        judge_input_usd_per_1m=judge_in_price,
        judge_output_usd_per_1m=judge_out_price,
    )
    judge_breakdown: list[dict[str, Any]] = []
    if jury_members:
        for jm in jury_members:
            j_in, j_out = _lookup_preset_pricing(jm.model_id)
            j_est = guard.estimate_run(
                n_samples=n_samples,
                avg_prompt_tokens=avg_prompt_tokens,
                max_gen_toks=max_gen_toks,
                repeats=1,
                judge_enabled=True,
                judge_input_usd_per_1m=j_in,
                judge_output_usd_per_1m=j_out,
            )
            judge_breakdown.append(
                {
                    "model_id": jm.model_id,
                    "base_url": jm.base_url,
                    "estimated_usd": j_est.judge_usd,
                }
            )
    elif req.judge_model:
        judge_breakdown.append(
            {
                "model_id": req.judge_model,
                "base_url": req.judge_base_url,
                "estimated_usd": est.judge_usd,
            }
        )

    exceeds = req.max_cost_usd is not None and est.total_usd > req.max_cost_usd
    return CostEstimateResponse(
        n_samples=est.n_samples,
        repeats=est.repeats,
        target_prompt_tokens=est.target_prompt_tokens,
        target_completion_tokens=est.target_completion_tokens,
        target_usd=est.target_usd,
        judge_enabled=judge_enabled,
        judge_prompt_tokens=est.judge_prompt_tokens,
        judge_completion_tokens=est.judge_completion_tokens,
        judge_usd=est.judge_usd,
        total_usd=est.total_usd,
        exceeds_max_cost=exceeds,
        judge_breakdown=judge_breakdown,
    )


async def launch_background_run(
    payload: RunLaunchRequest,
    state: AppState,
    *,
    output_dir_override: Path | None = None,
    parent_run_id: str | None = None,
) -> RunLaunchResponse:
    """Validate and launch an evaluation run (normal, resume, or rerun-failed) asynchronously."""
    assert_unsafe_plugins_allowed(state, trust_remote_code=payload.trust_remote_code)
    task_path = resolve_task_path(payload.task_path, state)

    try:
        spec = load_task_spec(task_path, trust_remote_code=payload.trust_remote_code)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=redact_secrets(f"Invalid task spec: {exc}"),
        ) from exc
    assert_unsafe_plugins_allowed(
        state,
        trust_remote_code=payload.trust_remote_code or spec.unsafe_code,
        trust_tier=spec.trust_tier.value,
    )

    try:
        cleaned_filters = validate_filter_names(payload.filters) if payload.filters else []
        validate_thinking_output_type(spec.output_type, payload.enable_thinking)
        config = EvalRunConfig(
            model_backend=payload.model_backend,
            model_id=payload.model_id,
            apply_chat_template=payload.apply_chat_template,
            add_bos_token=payload.add_bos_token,
            enable_thinking=payload.enable_thinking,
            think_end_token=payload.think_end_token,
            trust_remote_code=payload.trust_remote_code,
            bootstrap_iters=payload.bootstrap_iters,
            limit=payload.limit,
            concurrency=payload.concurrency,
            repeats=payload.repeats,
            reasoning_effort=payload.reasoning_effort,
            cache_dir=state.effective_cache_dir(),
            limits=RuntimeLimits(max_cost_usd=payload.max_cost_usd),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=redact_secrets(f"Invalid run configuration: {exc}"),
        ) from exc

    run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    safe_task = _SAFE_ID_RE.sub("_", spec.name).strip("._") or "task"
    safe_model = _SAFE_ID_RE.sub("_", payload.model_id).strip("._") or "model"
    if output_dir_override is not None:
        output_dir = output_dir_override.resolve()
        dir_name = output_dir.name
    else:
        dir_name = f"{safe_task}__{safe_model}__{run_id[-6:]}"
        output_dir = (state.config.receipts_dir / dir_name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    run_store = RunStateStore(state.effective_cache_dir())
    run_store.upsert_run(
        run_id=run_id,
        output_dir=output_dir,
        task_path=task_path,
        task_sha256=sha256_file(task_path),
        status="queued",
        config_json=payload.model_dump(mode="json"),
        parent_run_id=parent_run_id,
    )

    record = ActiveRunRecord(
        run_id=run_id,
        output_dir=output_dir,
        status="queued",
        max_cost_usd=payload.max_cost_usd,
    )
    with state.lock:
        state.runs_state[run_id] = record

    loop = asyncio.get_running_loop()

    def _on_progress(event: dict[str, Any]) -> None:
        ev_type = str(event.get("event", ""))

        def _apply() -> None:
            if ev_type == "run_started":
                record.status = "running"
                record.total_samples = int(event.get("total_samples", 0))
                record.push_event(
                    "run_started",
                    {
                        "run_id": run_id,
                        "task_name": str(event.get("task_name", spec.name)),
                        "total_samples": record.total_samples,
                    },
                )
            elif ev_type == "subtask_started":
                record.push_event("subtask_started", {"run_id": run_id, **event})
            elif ev_type == "sample_scored":
                raw_idx = int(event.get("index", record.completed_samples))
                record.completed_samples = max(record.completed_samples + 1, raw_idx + 1)
                record.total_samples = max(
                    record.total_samples,
                    int(event.get("total", record.total_samples)),
                    record.completed_samples,
                )
                record.spent_usd = float(event.get("spent_usd", record.spent_usd))
                record.push_event(
                    "sample_scored",
                    {
                        "run_id": run_id,
                        "index": raw_idx,
                        "total": record.total_samples,
                        "sample": event.get("sample", {}),
                        "spent_usd": record.spent_usd,
                        "prompt_tokens": event.get("prompt_tokens"),
                        "completion_tokens": event.get("completion_tokens"),
                    },
                )
            elif ev_type == "completed":
                record.spent_usd = float(event.get("spent_usd", record.spent_usd))

        loop.call_soon_threadsafe(_apply)

    async def _execute() -> None:
        record.status = "running"
        run_store.update_run_status(run_id, status="running")
        try:
            if len(payload.judge_jury) >= 2:
                judge: Any = build_judge_jury_from_args(
                    [jm.model_id for jm in payload.judge_jury],
                    judge_base_urls=[jm.base_url for jm in payload.judge_jury],
                    aggregation=payload.jury_aggregation,
                )
            elif len(payload.judge_jury) == 1:
                judge = build_judge_from_args(
                    payload.judge_jury[0].model_id,
                    judge_base_url=payload.judge_jury[0].base_url,
                    fallback_judge_model=payload.fallback_judge_model,
                )
            elif payload.judge_model:
                judge = build_judge_from_args(
                    payload.judge_model,
                    judge_base_url=payload.judge_base_url,
                    fallback_judge_model=payload.fallback_judge_model,
                )
            else:
                judge = None

            effective_task_path = task_path
            temp_override_path: Path | None = None
            if payload.repeats > 1 or payload.olmes_enabled:
                spec_copy = spec.model_copy(deep=True)
                if payload.repeats > 1:
                    spec_copy.generation_kwargs["repeats"] = payload.repeats
                if payload.olmes_enabled:
                    spec_copy.olmes = (
                        spec_copy.olmes.model_copy(update={"enabled": True})
                        if spec_copy.olmes is not None
                        else OlmesConfig(enabled=True)
                    )
                temp_override_path = output_dir / "_effective_task.yaml"
                temp_override_path.write_text(
                    yaml.safe_dump(spec_copy.model_dump(mode="json"), sort_keys=False),
                    encoding="utf-8",
                )
                effective_task_path = temp_override_path

            try:
                manifest = await asyncio.to_thread(
                    run_evaluation,
                    effective_task_path,
                    config=config,
                    output_dir=output_dir,
                    base_url=payload.base_url,
                    judge=judge,
                    on_progress=_on_progress,
                    resume_from=payload.resume_from,
                    rerun_failed_from=(
                        Path(payload.rerun_failed_from)
                        if payload.rerun_failed_from
                        else None
                    ),
                    failed_mode=payload.failed_mode,
                    filter_names=cleaned_filters or None,
                    continue_on_error=payload.continue_on_error,
                )
            finally:
                if temp_override_path is not None:
                    temp_override_path.unlink(missing_ok=True)

            manifest_dict = manifest.model_dump(mode="json")
            record.manifest = manifest_dict
            record.spent_usd = float(manifest.total_cost_usd)
            record.status = "completed"
            record.done = True
            run_store.update_run_status(
                run_id,
                status="completed",
                completed_samples=record.completed_samples or record.total_samples,
                spent_usd=record.spent_usd,
            )
            record.push_event(
                "completed",
                {
                    "run_id": run_id,
                    "task_name": manifest.task_name,
                    "spent_usd": record.spent_usd,
                    "total_samples": record.total_samples or record.completed_samples,
                    "manifest_sha256": manifest.manifest_sha256,
                    "receipt_dir": dir_name,
                },
            )
        except CostBudgetExceededError as exc:
            redacted = redact_secrets(str(exc))
            record.status = "budget_exceeded"
            record.error = redacted
            record.done = True
            run_store.update_run_status(
                run_id,
                status="budget_exceeded",
                completed_samples=record.completed_samples,
                spent_usd=record.spent_usd,
                error=redacted,
            )
            record.push_event(
                "budget_exceeded",
                {
                    "run_id": run_id,
                    "task_name": spec.name,
                    "index": record.completed_samples,
                    "total": record.total_samples,
                    "spent_usd": record.spent_usd,
                    "max_cost_usd": record.max_cost_usd,
                    "error": redacted,
                },
            )
        except Exception as exc:
            redacted = redact_secrets(str(exc))
            record.status = "failed"
            record.error = redacted
            record.done = True
            run_store.update_run_status(
                run_id,
                status="failed",
                completed_samples=record.completed_samples,
                spent_usd=record.spent_usd,
                error=redacted,
            )
            record.push_event(
                "error",
                {
                    "run_id": run_id,
                    "error": redacted,
                },
            )

    record.task = asyncio.create_task(_execute())

    return RunLaunchResponse(
        run_id=run_id,
        status=record.status,
        output_dir=dir_name,
    )


@router.get("", response_model=RunsListResponse)
def list_runs_endpoint(state: StateDep) -> RunsListResponse:
    """List persisted and active evaluation runs from RunStateStore + memory."""
    run_store = RunStateStore(state.effective_cache_dir())
    persisted = run_store.list_runs(limit=100)

    by_id: dict[str, RunHistoryItem] = {}
    for rec in persisted:
        raw_cap = rec.config_json.get("max_cost_usd")
        cap_val = float(raw_cap) if isinstance(raw_cap, (int, float)) else None
        by_id[rec.run_id] = RunHistoryItem(
            run_id=rec.run_id,
            output_dir=rec.output_dir,
            task_path=rec.task_path,
            status=rec.status,
            total_samples=rec.total_samples,
            completed_samples=rec.completed_samples,
            spent_usd=rec.spent_usd,
            max_cost_usd=cap_val,
            parent_run_id=rec.parent_run_id,
            error=rec.error,
            created_at_utc=rec.created_at_utc,
            updated_at_utc=rec.updated_at_utc,
            resumable=rec.status in _RESUMABLE_STATUSES,
        )

    with state.lock:
        active_items = [
            rec for rec in state.runs_state.values() if isinstance(rec, ActiveRunRecord)
        ]

    now_iso = datetime.now(timezone.utc).isoformat()
    for active in active_items:
        existing = by_id.get(active.run_id)
        if existing is not None:
            by_id[active.run_id] = existing.model_copy(
                update={
                    "status": active.status,
                    "total_samples": max(existing.total_samples, active.total_samples),
                    "completed_samples": max(
                        existing.completed_samples, active.completed_samples
                    ),
                    "spent_usd": max(existing.spent_usd, active.spent_usd),
                    "error": active.error or existing.error,
                    "resumable": active.status in _RESUMABLE_STATUSES,
                }
            )
        else:
            by_id[active.run_id] = RunHistoryItem(
                run_id=active.run_id,
                output_dir=str(active.output_dir),
                task_path="",
                status=active.status,
                total_samples=active.total_samples,
                completed_samples=active.completed_samples,
                spent_usd=active.spent_usd,
                max_cost_usd=active.max_cost_usd,
                error=active.error,
                created_at_utc=now_iso,
                updated_at_utc=now_iso,
                resumable=active.status in _RESUMABLE_STATUSES,
            )

    items = sorted(by_id.values(), key=lambda item: item.updated_at_utc, reverse=True)
    return RunsListResponse(runs=items)


@router.post("/estimate", response_model=CostEstimateResponse)
def estimate_run_endpoint(
    payload: RunLaunchRequest,
    state: StateDep,
) -> CostEstimateResponse:
    """Compute pre-flight USD cost breakdown without calling any inference gateway."""
    return _compute_cost_estimate(payload, state)


@router.post("", response_model=RunLaunchResponse)
async def launch_run_endpoint(
    payload: RunLaunchRequest,
    state: StateDep,
) -> RunLaunchResponse:
    """Launch an evaluation run asynchronously and stream progress via SSE."""
    return await launch_background_run(payload, state)


# Static /quick-compare* routes MUST be registered before /{run_id} to avoid shadowing.


def _get_quick_compare_record(compare_id: str, state: AppState) -> QuickCompareRecord:
    with state.lock:
        rec = state.runs_state.get(f"qc:{compare_id}")
    if not isinstance(rec, QuickCompareRecord):
        raise HTTPException(
            status_code=404, detail=f"Quick Compare session not found: {compare_id}"
        )
    return rec


@router.post("/quick-compare/estimate", response_model=QuickCompareEstimateResponse)
def estimate_quick_compare_endpoint(
    payload: QuickCompareRequest,
) -> QuickCompareEstimateResponse:
    """Estimate pre-flight USD cost for an ad-hoc Quick Compare session."""
    return estimate_quick_compare(payload)


@router.post("/quick-compare", response_model=QuickCompareLaunchResponse)
async def launch_quick_compare_endpoint(
    payload: QuickCompareRequest,
    state: StateDep,
) -> QuickCompareLaunchResponse:
    """Launch a bounded concurrent Quick Compare scratchpad run across 2-3 targets."""
    record = launch_quick_compare(payload, state)
    return QuickCompareLaunchResponse(
        compare_id=record.compare_id,
        status=record.status,
        n_prompts=len(record.prompts),
        n_targets=len(record.targets),
    )


@router.get("/quick-compare/{compare_id}", response_model=QuickCompareStatusResponse)
def get_quick_compare_status(
    compare_id: str,
    state: StateDep,
) -> QuickCompareStatusResponse:
    """Return current Quick Compare cells, spend, and saved receipt IDs."""
    rec = _get_quick_compare_record(compare_id, state)
    return QuickCompareStatusResponse(
        compare_id=rec.compare_id,
        status=rec.status,
        prompts=rec.prompts,
        targets=rec.targets,
        cells=rec.cells,
        spent_usd=rec.spent_usd,
        max_cost_usd=rec.max_cost_usd,
        saved_receipt_ids=rec.saved_receipt_ids,
        error=rec.error,
    )


@router.get("/quick-compare/{compare_id}/events")
async def stream_quick_compare_events(
    compare_id: str,
    state: StateDep,
    last_event_id_header: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    last_event_id: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    """Stream bounded SSE with Last-Event-ID replay for a Quick Compare session."""
    rec = _get_quick_compare_record(compare_id, state)
    start_after = last_event_id
    if last_event_id_header and last_event_id_header.isdigit():
        start_after = max(start_after, int(last_event_id_header))

    async def _event_generator() -> AsyncIterator[str]:
        last_sent = start_after
        while True:
            pending = [(eid, ev) for eid, ev in list(rec.events) if eid > last_sent]
            for eid, ev in pending:
                last_sent = eid
                ev_name = str(ev.get("event", "message"))
                data = json.dumps(ev, ensure_ascii=False)
                yield f"id: {eid}\nevent: {ev_name}\ndata: {data}\n\n"
                if ev_name in ("completed", "budget_exceeded", "error"):
                    return

            if rec.done and not any(eid > last_sent for eid, _ in rec.events):
                return

            rec.notify.clear()
            try:
                await asyncio.wait_for(rec.notify.wait(), timeout=15.0)
            except TimeoutError:
                yield ": keepalive\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post(
    "/quick-compare/{compare_id}/save-receipts",
    response_model=QuickCompareSaveReceiptsResponse,
)
def save_quick_compare_receipts_endpoint(
    compare_id: str,
    state: StateDep,
) -> QuickCompareSaveReceiptsResponse:
    """Save Quick Compare target results as cryptographically verified Eval Receipts."""
    rec = _get_quick_compare_record(compare_id, state)
    return save_quick_compare_receipts(rec, state)


@router.post(
    "/quick-compare/{compare_id}/save-task",
    response_model=QuickCompareSaveTaskResponse,
)
def save_quick_compare_task_endpoint(
    compare_id: str,
    payload: QuickCompareSaveTaskRequest,
    state: StateDep,
) -> QuickCompareSaveTaskResponse:
    """Save Quick Compare prompts as a validated Tier 1 BYOT task + CSV dataset."""
    rec = _get_quick_compare_record(compare_id, state)
    return save_quick_compare_task(rec, payload, state)


def _expand_ablation_arms(req: AblationSweepRequest) -> list[AblationSweepArmPreview]:
    thinking_vals = list(dict.fromkeys(req.thinking_values or [False]))
    effort_vals = list(dict.fromkeys(req.reasoning_efforts or [None]))
    filter_vals = list(dict.fromkeys(req.filter_presets or ["none"]))
    few_shot_vals = list(dict.fromkeys(req.few_shot_values or [0]))
    combos = list(itertools.product(thinking_vals, effort_vals, filter_vals, few_shot_vals))
    if not combos or len(combos) > 16:
        raise HTTPException(
            status_code=422,
            detail=f"Ablation sweep produces {len(combos)} arms; must be between 1 and 16 arms.",
        )
    return [
        AblationSweepArmPreview(
            arm_index=idx,
            enable_thinking=bool(thk),
            reasoning_effort=eff,
            filter_preset=str(flt or "none"),
            few_shot_k=int(fs),
        )
        for idx, (thk, eff, flt, fs) in enumerate(combos, start=1)
    ]


@router.post("/ablate/estimate", response_model=AblationSweepEstimateResponse)
def estimate_ablation_sweep_endpoint(
    payload: AblationSweepRequest,
    state: StateDep,
) -> AblationSweepEstimateResponse:
    """Estimate pre-flight USD cost and arm count across a Web Studio ablation sweep."""
    assert_unsafe_plugins_allowed(state, trust_remote_code=False)
    arms = _expand_ablation_arms(payload)
    first_arm = arms[0]
    base_req = RunLaunchRequest(
        task_path=payload.task_path,
        model_backend=payload.model_backend,
        model_id=payload.model_id,
        base_url=payload.base_url,
        limit=payload.limit,
        concurrency=payload.concurrency,
        filters=[] if first_arm.filter_preset == "none" else [first_arm.filter_preset],
        enable_thinking=first_arm.enable_thinking,
        think_end_token="</think>" if first_arm.enable_thinking else None,
        reasoning_effort=first_arm.reasoning_effort,
        max_cost_usd=payload.max_cost_usd,
    )
    per_arm = _compute_cost_estimate(base_req, state)
    total_usd = round(per_arm.total_usd * len(arms), 6)
    exceeds = payload.max_cost_usd is not None and total_usd > payload.max_cost_usd
    return AblationSweepEstimateResponse(
        n_arms=len(arms),
        arms_preview=arms,
        per_arm_usd=per_arm.total_usd,
        total_usd=total_usd,
        exceeds_max_cost=exceeds,
        max_cost_usd=payload.max_cost_usd,
    )


@router.post("/ablate", response_model=AblationSweepLaunchResponse)
async def launch_ablation_sweep_endpoint(
    payload: AblationSweepRequest,
    state: StateDep,
) -> AblationSweepLaunchResponse:
    """Launch a controlled multi-arm ablation sweep sharing an atomic BudgetLedger and SSE."""
    assert_unsafe_plugins_allowed(state, trust_remote_code=False)
    task_path = resolve_task_path(payload.task_path, state)
    try:
        spec = load_task_spec(task_path, trust_remote_code=False)
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=redact_secrets(f"Invalid task spec: {exc}"),
        ) from exc
    assert_unsafe_plugins_allowed(
        state,
        trust_remote_code=spec.unsafe_code,
        trust_tier=spec.trust_tier.value,
    )

    arms = _expand_ablation_arms(payload)
    samples = load_samples(spec, base_dir=task_path.parent)
    per_arm_samples = (
        min(len(samples), payload.limit) if payload.limit is not None else len(samples)
    )
    total_sweep_samples = per_arm_samples * len(arms)

    sweep_run_id = f"ablate-{uuid.uuid4().hex[:8]}"
    ablation_group_id = (payload.ablation_group_id or sweep_run_id).strip()
    safe_group = _SAFE_ID_RE.sub("_", ablation_group_id).strip("._") or sweep_run_id
    sweep_root = (state.config.receipts_dir / safe_group).resolve()
    sweep_root.mkdir(parents=True, exist_ok=True)

    record = ActiveRunRecord(
        run_id=sweep_run_id,
        output_dir=sweep_root,
        status="queued",
        total_samples=total_sweep_samples,
        max_cost_usd=payload.max_cost_usd,
        ablation_group_id=ablation_group_id,
    )
    with state.lock:
        state.runs_state[sweep_run_id] = record

    loop = asyncio.get_running_loop()
    ledger = BudgetLedger(max_cost_usd=payload.max_cost_usd)

    async def _runner() -> None:
        record.status = "running"
        record.push_event(
            "run_started",
            {
                "run_id": sweep_run_id,
                "ablation_group_id": ablation_group_id,
                "n_arms": len(arms),
                "total_samples": total_sweep_samples,
            },
        )
        completed_receipt_ids: list[str] = []
        cum_completed = 0
        try:
            for arm in arms:
                rem_budget = (
                    max(0.0, ledger.max_cost_usd - ledger.committed_usd - ledger.reserved_usd)
                    if ledger.max_cost_usd is not None
                    else None
                )
                if rem_budget is not None and rem_budget <= 0.0:
                    record.status = "budget_exceeded"
                    record.error = "Ablation sweep budget cap reached."
                    record.push_event(
                        "budget_exceeded",
                        {
                            "run_id": sweep_run_id,
                            "spent_usd": ledger.committed_usd,
                            "max_cost_usd": payload.max_cost_usd,
                            "receipt_ids": list(completed_receipt_ids),
                            "error": record.error,
                        },
                    )
                    return

                arm_dir_name = f"{safe_group}__arm_{arm.arm_index:02d}"
                arm_dir = (state.config.receipts_dir / arm_dir_name).resolve()
                arm_dir.mkdir(parents=True, exist_ok=True)
                eff_filters = [] if arm.filter_preset == "none" else [arm.filter_preset]
                cfg = EvalRunConfig(
                    model_backend=payload.model_backend,
                    model_id=payload.model_id,
                    enable_thinking=arm.enable_thinking,
                    think_end_token="</think>" if arm.enable_thinking else None,
                    reasoning_effort=arm.reasoning_effort,
                    limit=payload.limit,
                    concurrency=payload.concurrency,
                    cache_dir=state.effective_cache_dir(),
                    limits=RuntimeLimits(max_cost_usd=rem_budget),
                )
                record.push_event(
                    "arm_started",
                    {
                        "run_id": sweep_run_id,
                        "arm_index": arm.arm_index,
                        "total_arms": len(arms),
                        "receipt_id": arm_dir_name,
                        "enable_thinking": arm.enable_thinking,
                        "reasoning_effort": arm.reasoning_effort,
                        "filter_preset": arm.filter_preset,
                        "few_shot_k": arm.few_shot_k,
                    },
                )

                arm_base_completed = cum_completed
                arm_base_spent = ledger.committed_usd

                def _arm_progress(
                    ev: dict[str, Any],
                    *,
                    _base_idx: int = arm_base_completed,
                    _base_spent: float = arm_base_spent,
                ) -> None:
                    if ev.get("event") == "sample_scored":
                        idx_local = int(ev.get("index", 0))
                        total_done = _base_idx + idx_local + 1
                        spent_now = _base_spent + float(ev.get("spent_usd", 0.0))

                        def _apply() -> None:
                            record.completed_samples = max(record.completed_samples, total_done)
                            record.spent_usd = max(record.spent_usd, spent_now)
                            record.push_event(
                                "sample_scored",
                                {
                                    "run_id": sweep_run_id,
                                    "index": total_done - 1,
                                    "total": total_sweep_samples,
                                    "spent_usd": spent_now,
                                    "latency_ms": ev.get("latency_ms"),
                                },
                            )

                        loop.call_soon_threadsafe(_apply)

                manifest = await asyncio.to_thread(
                    run_evaluation,
                    task_path,
                    config=cfg,
                    output_dir=arm_dir,
                    base_url=payload.base_url,
                    on_progress=_arm_progress,
                    filter_names=eff_filters or None,
                    num_fewshot_override=arm.few_shot_k,
                    ablation_group_id=ablation_group_id,
                )
                res_id = await ledger.reserve(float(manifest.total_cost_usd))
                await ledger.reconcile(res_id, float(manifest.total_cost_usd))
                cum_completed += per_arm_samples
                completed_receipt_ids.append(arm_dir_name)
                record.receipt_ids = list(completed_receipt_ids)
                record.completed_samples = cum_completed
                record.spent_usd = ledger.committed_usd
                record.push_event(
                    "arm_completed",
                    {
                        "run_id": sweep_run_id,
                        "arm_index": arm.arm_index,
                        "receipt_id": arm_dir_name,
                        "receipt_ids": list(completed_receipt_ids),
                        "spent_usd": ledger.committed_usd,
                    },
                )

            record.status = "completed"
            record.push_event(
                "completed",
                {
                    "run_id": sweep_run_id,
                    "ablation_group_id": ablation_group_id,
                    "receipt_ids": list(completed_receipt_ids),
                    "spent_usd": ledger.committed_usd,
                    "total_samples": total_sweep_samples,
                },
            )
        except CostBudgetExceededError as exc:
            record.status = "budget_exceeded"
            record.error = redact_secrets(str(exc))
            record.push_event(
                "budget_exceeded",
                {
                    "run_id": sweep_run_id,
                    "spent_usd": max(record.spent_usd, ledger.committed_usd),
                    "max_cost_usd": payload.max_cost_usd,
                    "receipt_ids": list(completed_receipt_ids),
                    "error": record.error,
                },
            )
        except Exception as exc:
            record.status = "failed"
            record.error = redact_secrets(str(exc))
            record.push_event(
                "error",
                {
                    "run_id": sweep_run_id,
                    "message": record.error,
                    "receipt_ids": list(completed_receipt_ids),
                },
            )
        finally:
            record.done = True
            record.notify.set()

    record.task = asyncio.create_task(_runner())
    return AblationSweepLaunchResponse(
        run_id=sweep_run_id,
        ablation_group_id=ablation_group_id,
        n_arms=len(arms),
        status="queued",
    )


@router.get("/{run_id}", response_model=RunStatusResponse)
def get_run_status(run_id: str, state: StateDep) -> RunStatusResponse:
    """Return current status, progress counters, spend, and manifest (with SQLite fallback)."""
    with state.lock:
        record = state.runs_state.get(run_id)
    if isinstance(record, ActiveRunRecord):
        return RunStatusResponse(
            run_id=record.run_id,
            status=record.status,
            total_samples=record.total_samples,
            completed_samples=record.completed_samples,
            spent_usd=record.spent_usd,
            max_cost_usd=record.max_cost_usd,
            receipt_dir=str(record.output_dir) if record.status == "completed" else None,
            manifest=record.manifest,
            error=record.error,
            receipt_ids=list(record.receipt_ids),
            ablation_group_id=record.ablation_group_id,
        )

    run_store = RunStateStore(state.effective_cache_dir())
    persisted = run_store.load_run(run_id)
    if persisted is None:
        raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

    status_lit: RunStatusLiteral = (
        cast(RunStatusLiteral, persisted.status)
        if persisted.status in ("queued", "running", "completed", "budget_exceeded", "failed")
        else "failed"
    )
    manifest_dict: dict[str, Any] | None = None
    out_dir = Path(persisted.output_dir) if persisted.output_dir else None
    if status_lit == "completed" and out_dir is not None and (out_dir / "manifest.json").is_file():
        try:
            manifest_dict = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        except Exception:
            manifest_dict = None

    raw_cap = persisted.config_json.get("max_cost_usd")
    cap_val = float(raw_cap) if isinstance(raw_cap, (int, float)) else None
    return RunStatusResponse(
        run_id=persisted.run_id,
        status=status_lit,
        total_samples=persisted.total_samples,
        completed_samples=persisted.completed_samples,
        spent_usd=persisted.spent_usd,
        max_cost_usd=cap_val,
        receipt_dir=str(out_dir) if status_lit == "completed" and out_dir is not None else None,
        manifest=manifest_dict,
        error=persisted.error,
    )


@router.post("/{run_id}/resume", response_model=RunLaunchResponse)
async def resume_run_endpoint(
    run_id: str,
    state: StateDep,
) -> RunLaunchResponse:
    """Resume an interrupted or budget-capped run from SQLite checkpoints / samples.jsonl."""
    run_store = RunStateStore(state.effective_cache_dir())
    persisted = run_store.load_run(run_id)
    resume_ref: str | None = None
    cfg_dict: dict[str, Any] = {}
    task_path_str: str | None = None
    parent_id: str | None = None

    if persisted is not None:
        resume_ref = persisted.run_id
        cfg_dict = dict(persisted.config_json)
        task_path_str = persisted.task_path or cfg_dict.get("task_path")
        parent_id = persisted.run_id
    else:
        candidate = (state.config.receipts_dir / run_id).resolve()
        if candidate.is_relative_to(state.config.receipts_dir.resolve()) and candidate.is_dir():
            resume_ref = str(candidate)
            manifest_path = candidate / "manifest.json"
            if manifest_path.is_file():
                m_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                task_path_str = m_data.get("task_path")
                cfg_dict = dict(m_data.get("redacted_config") or {})
                parent_id = m_data.get("run_id") or run_id

    if resume_ref is None or not task_path_str:
        raise HTTPException(
            status_code=404,
            detail=f"Resumable run or task_path not found for: {run_id}",
        )

    launch_req = RunLaunchRequest(
        task_path=str(task_path_str),
        model_backend=str(cfg_dict.get("model_backend") or "mock"),
        model_id=str(cfg_dict.get("model_id") or "mock-deterministic"),
        base_url=cfg_dict.get("base_url"),
        judge_model=cfg_dict.get("judge_model"),
        judge_base_url=cfg_dict.get("judge_base_url"),
        fallback_judge_model=cfg_dict.get("fallback_judge_model"),
        limit=cfg_dict.get("limit"),
        repeats=int(cfg_dict.get("repeats") or 1),
        concurrency=int(cfg_dict.get("concurrency") or 1),
        olmes_enabled=bool(cfg_dict.get("olmes_enabled", False)),
        enable_thinking=bool(cfg_dict.get("enable_thinking", False)),
        think_end_token=cfg_dict.get("think_end_token"),
        apply_chat_template=bool(cfg_dict.get("apply_chat_template", False)),
        add_bos_token=cfg_dict.get("add_bos_token"),
        bootstrap_iters=int(cfg_dict.get("bootstrap_iters") or 1000),
        max_cost_usd=None,  # Clear exhausted budget cap on explicit resume unless re-configured
        trust_remote_code=bool(cfg_dict.get("trust_remote_code", False)),
        filters=[str(f) for f in (cfg_dict.get("filters") or [])],
        reasoning_effort=cfg_dict.get("reasoning_effort"),
        resume_from=resume_ref,
        continue_on_error=bool(cfg_dict.get("continue_on_error", False)),
    )
    return await launch_background_run(launch_req, state, parent_run_id=parent_id)


@router.get("/{run_id}/events")
async def stream_run_events(
    run_id: str,
    state: StateDep,
    last_event_id_header: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    last_event_id: Annotated[int, Query(ge=0)] = 0,
) -> StreamingResponse:
    """Stream bounded SSE with Last-Event-ID replay and RunStateStore fallback."""
    with state.lock:
        record = state.runs_state.get(run_id)
    start_after = last_event_id
    if last_event_id_header and last_event_id_header.isdigit():
        start_after = max(start_after, int(last_event_id_header))

    if not isinstance(record, ActiveRunRecord):
        run_store = RunStateStore(state.effective_cache_dir())
        persisted = run_store.load_run(run_id)
        if persisted is None:
            raise HTTPException(status_code=404, detail=f"Run not found: {run_id}")

        async def _persisted_snapshot_stream() -> AsyncIterator[str]:
            ev_name = (
                "completed"
                if persisted.status == "completed"
                else ("budget_exceeded" if persisted.status == "budget_exceeded" else "error")
            )
            payload = redact_object(
                {
                    "event": ev_name,
                    "run_id": persisted.run_id,
                    "status": persisted.status,
                    "completed_samples": persisted.completed_samples,
                    "total_samples": persisted.total_samples,
                    "spent_usd": persisted.spent_usd,
                    "error": persisted.error,
                }
            )
            yield f"id: 1\nevent: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _persisted_snapshot_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def _event_generator() -> AsyncIterator[str]:
        last_sent = start_after
        while True:
            pending = [(eid, ev) for eid, ev in list(record.events) if eid > last_sent]
            for eid, ev in pending:
                last_sent = eid
                ev_name = str(ev.get("event", "message"))
                data = json.dumps(ev, ensure_ascii=False)
                yield f"id: {eid}\nevent: {ev_name}\ndata: {data}\n\n"
                if ev_name in ("completed", "budget_exceeded", "error"):
                    return

            if record.done and not any(eid > last_sent for eid, _ in record.events):
                return

            record.notify.clear()
            try:
                await asyncio.wait_for(record.notify.wait(), timeout=15.0)
            except TimeoutError:
                yield ": keepalive\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
