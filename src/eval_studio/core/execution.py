"""Bounded async execution, SQLite checkpoint resume, and failed-sample re-run helpers."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import ValidationError

from eval_studio.cache.fingerprint import compute_request_fingerprint
from eval_studio.cache.run_state import RunStateRecord, RunStateStore
from eval_studio.cache.sqlite_store import SQLiteCacheStore
from eval_studio.cache.wal import JsonlWriteAheadLog
from eval_studio.core.registry import get_registry
from eval_studio.core.schema import (
    EvalRequest,
    EvalResponse,
    FilterConfig,
    FilterEnsembleSpec,
    OutputType,
    Sample,
    ScoredSample,
    TaskSpec,
)
from eval_studio.gateway.base import InferenceGateway, transfer_trailing_whitespace
from eval_studio.gateway.cost import CostBudgetExceededError, CostGuard
from eval_studio.gateway.http import _run_coro_sync
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.scoring.filters import FilterEnsemble, build_olmes_dual_prompts
from eval_studio.scoring.judge import LLMJudge, MultiJudgeJury

FailedMode = Literal["errors", "metric"]
ProgressCallback = Callable[[dict[str, Any]], None]

_OLMES_CHECKPOINT_SEP = "::olmes::"
_PERPLEXITY_METRICS = frozenset(
    {"word_perplexity", "byte_perplexity", "weighted_perplexity", "bits_per_byte"}
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sample_usage_totals(sample: ScoredSample) -> tuple[int, int, float]:
    """Return `(prompt_tokens, completion_tokens, cost_usd)` across a sample's raw responses."""
    pt = sum(r.usage.prompt_tokens for r in sample.raw_responses) + int(
        sample.metadata.get("judge_prompt_tokens", 0) or 0
    )
    ct = sum(r.usage.completion_tokens for r in sample.raw_responses) + int(
        sample.metadata.get("judge_completion_tokens", 0) or 0
    )
    cost = sum(float(r.metadata.get("cost_usd", 0.0)) for r in sample.raw_responses) + float(
        sample.metadata.get("judge_cost_usd", 0.0) or 0.0
    )
    return pt, ct, cost


def validate_filter_names(filter_names: Sequence[str]) -> list[str]:
    """Normalize non-empty filter names and verify each exists in `eval_studio.filters`."""
    cleaned = [f.strip() for f in filter_names if f and f.strip()]
    registry = get_registry("eval_studio.filters")
    for name in cleaned:
        registry.get(name)
    return cleaned


def compose_filter_ensembles(filter_names: Sequence[str]) -> list[FilterEnsembleSpec]:
    """Compose CLI/API filter names into a single primary FilterEnsembleSpec."""
    cleaned = validate_filter_names(filter_names)
    if not cleaned:
        return []
    return [
        FilterEnsembleSpec(
            name="+".join(cleaned),
            steps=[FilterConfig(name=name) for name in cleaned],
        )
    ]


def apply_symmetric_target_steps(ens: FilterEnsemble, target_text: str) -> str:
    """Apply any `symmetric_target=True` steps in `ens` to the reference target string."""
    symmetric_steps = [
        step for step in ens.filters if getattr(step, "symmetric_target", False)
    ]
    if not symmetric_steps:
        return target_text
    current = [target_text]
    for step in symmetric_steps:
        current = step.apply(current)
    return current[0] if current else ""


def is_sample_failed(
    sample: ScoredSample,
    *,
    failed_mode: FailedMode = "errors",
    expect_judge: bool = False,
    primary_metric: str | None = None,
) -> bool:
    """Return True if a ScoredSample failed due to runtime/truncation errors or failing metric."""
    if not sample.raw_responses:
        return True
    for resp in sample.raw_responses:
        if resp.thinking_truncated is True:
            return True
        if bool(resp.metadata.get("error")):
            return True
        if resp.text is None and resp.loglikelihood is None:
            return True
    if not sample.metrics or any(not m_dict for m_dict in sample.metrics.values()):
        return True
    first_pipe = next(iter(sample.metrics.values()), {})
    if expect_judge and "llm_judge" not in first_pipe:
        return True
    if failed_mode == "metric":
        m_key = (
            primary_metric
            if (primary_metric and primary_metric in first_pipe)
            else next(iter(first_pipe), None)
        )
        if m_key is None:
            return True
        val = float(first_pipe[m_key])
        if m_key == "brier_score":
            return val > 0.5
        if m_key in _PERPLEXITY_METRICS:
            return not math.isfinite(val)
        return val < 1.0
    return False


def detect_failed_sample_ids(
    samples: Sequence[ScoredSample],
    *,
    failed_mode: FailedMode = "errors",
    expect_judge: bool = False,
    primary_metric: str | None = None,
) -> set[str]:
    """Return the set of `sample_id`s considered failed under `failed_mode`."""
    return {
        s.sample_id
        for s in samples
        if is_sample_failed(
            s,
            failed_mode=failed_mode,
            expect_judge=expect_judge,
            primary_metric=primary_metric,
        )
    }


def read_samples_jsonl_tolerant(samples_path: Path) -> list[ScoredSample]:
    """Read ScoredSamples from JSONL, tolerating a truncated trailing line from a crash."""
    if not samples_path.is_file():
        return []
    raw_lines = [
        line.strip()
        for line in samples_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    records: list[ScoredSample] = []
    last_idx = len(raw_lines) - 1
    for idx, raw_line in enumerate(raw_lines):
        try:
            records.append(ScoredSample.model_validate_json(raw_line))
        except (ValueError, ValidationError) as exc:
            if idx == last_idx:
                warnings.warn(
                    f"Skipping truncated trailing sample line in '{samples_path}': {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                break
            raise ValueError(
                f"Corrupted sample record at line {idx + 1} in '{samples_path}': {exc}"
            ) from exc
    return records


def flush_partial_samples(output_dir: Path, samples_in_order: Sequence[ScoredSample]) -> None:
    """Persist secret-redacted completed samples to `output_dir / 'samples.jsonl'`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [redact_secrets(s.model_dump_json()) for s in samples_in_order]
    content = ("\n".join(lines) + "\n") if lines else ""
    (output_dir / "samples.jsonl").write_bytes(content.encode("utf-8"))


@dataclass
class ResumeContext:
    """Reloaded state from an interrupted receipt directory and/or RunStateStore."""

    parent_run_id: str | None
    source_dir: Path | None
    completed_by_id: dict[str, ScoredSample] = field(default_factory=dict)
    olmes_completed_by_fmt: dict[str, dict[str, ScoredSample]] = field(default_factory=dict)
    run_record: RunStateRecord | None = None
    source_manifest: ReceiptManifest | None = None


def load_resume_samples(
    resume_ref: str | Path,
    *,
    run_state: RunStateStore,
    receipts_dir: Path | None = None,
) -> ResumeContext:
    """Resolve a receipt dir or run_id and reload all valid completed ScoredSamples."""
    ref_str = str(resume_ref).strip()
    if not ref_str:
        raise ValueError("resume_from reference must be non-empty.")

    run_record = run_state.load_run(ref_str)
    source_dir: Path | None = None
    candidate = Path(ref_str)
    if candidate.is_dir():
        source_dir = candidate
    elif receipts_dir is not None and (receipts_dir / ref_str).is_dir():
        source_dir = receipts_dir / ref_str
    elif run_record is not None and run_record.output_dir:
        rec_dir = Path(run_record.output_dir)
        if rec_dir.is_dir():
            source_dir = rec_dir

    if run_record is None and source_dir is None:
        raise FileNotFoundError(f"Could not locate resume run_id or receipt directory: {ref_str}")

    source_manifest: ReceiptManifest | None = None
    if source_dir is not None and (source_dir / "manifest.json").is_file():
        with contextlib.suppress(Exception):
            source_manifest = ReceiptManifest.model_validate_json(
                (source_dir / "manifest.json").read_text(encoding="utf-8")
            )

    parent_run_id: str | None = (
        source_manifest.run_id
        if source_manifest is not None
        else (run_record.run_id if run_record is not None else None)
    )
    if parent_run_id is None and source_dir is not None:
        parent_run_id = source_dir.name

    completed_by_id: dict[str, ScoredSample] = {}
    olmes_by_fmt: dict[str, dict[str, ScoredSample]] = {}

    if source_dir is not None:
        for sample in read_samples_jsonl_tolerant(source_dir / "samples.jsonl"):
            if not is_sample_failed(sample, failed_mode="errors"):
                completed_by_id[sample.sample_id] = sample

    lookup_ids: list[str] = []
    if run_record is not None:
        lookup_ids.append(run_record.run_id)
    if parent_run_id and parent_run_id not in lookup_ids:
        lookup_ids.append(parent_run_id)

    for rid in lookup_ids:
        for ck_key, sample in run_state.load_completed_samples(rid).items():
            if is_sample_failed(sample, failed_mode="errors"):
                continue
            if _OLMES_CHECKPOINT_SEP in ck_key:
                real_sid, _, fmt = ck_key.rpartition(_OLMES_CHECKPOINT_SEP)
                if real_sid and fmt:
                    olmes_by_fmt.setdefault(fmt, {})[real_sid] = sample
            else:
                completed_by_id[sample.sample_id] = sample

    return ResumeContext(
        parent_run_id=parent_run_id,
        source_dir=source_dir,
        completed_by_id=completed_by_id,
        olmes_completed_by_fmt=olmes_by_fmt,
        run_record=run_record,
        source_manifest=source_manifest,
    )


@dataclass
class RerunFailedContext:
    """Reloaded source receipt state for `--rerun-failed`."""

    orig_manifest: ReceiptManifest
    failed_ids: set[str]
    preserved_by_id: dict[str, ScoredSample] = field(default_factory=dict)
    olmes_preserved_by_fmt: dict[str, dict[str, ScoredSample]] = field(default_factory=dict)


def load_rerun_failed_context(
    rerun_failed_from: Path,
    *,
    run_state: RunStateStore,
    failed_mode: FailedMode = "errors",
    expect_judge: bool = False,
    primary_metric: str | None = None,
) -> RerunFailedContext:
    """Load source receipt manifest/samples and partition passing vs failed sample_ids."""
    manifest_path = rerun_failed_from / "manifest.json"
    samples_path = rerun_failed_from / "samples.jsonl"
    if not manifest_path.is_file() or not samples_path.is_file():
        raise FileNotFoundError(
            f"Receipt directory for --rerun-failed must contain manifest.json and "
            f"samples.jsonl: {rerun_failed_from}"
        )
    orig_manifest = ReceiptManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    orig_samples = read_samples_jsonl_tolerant(samples_path)
    failed_ids = detect_failed_sample_ids(
        orig_samples,
        failed_mode=failed_mode,
        expect_judge=expect_judge,
        primary_metric=primary_metric,
    )
    preserved_by_id = {
        s.sample_id: s for s in orig_samples if s.sample_id not in failed_ids
    }

    olmes_preserved_by_fmt: dict[str, dict[str, ScoredSample]] = {}
    for ck_key, sample in run_state.load_completed_samples(orig_manifest.run_id).items():
        if _OLMES_CHECKPOINT_SEP in ck_key:
            real_sid, _, fmt = ck_key.rpartition(_OLMES_CHECKPOINT_SEP)
            if real_sid and fmt and real_sid not in failed_ids:
                olmes_preserved_by_fmt.setdefault(fmt, {})[real_sid] = sample

    sel_meta = orig_manifest.redacted_config.get("olmes_selection")
    if isinstance(sel_meta, dict):
        selected_fmt = sel_meta.get("selected_format")
        if isinstance(selected_fmt, str) and selected_fmt:
            fmt_map = olmes_preserved_by_fmt.setdefault(selected_fmt, {})
            for sid, sample in preserved_by_id.items():
                fmt_map.setdefault(sid, sample)

    return RerunFailedContext(
        orig_manifest=orig_manifest,
        failed_ids=failed_ids,
        preserved_by_id=preserved_by_id,
        olmes_preserved_by_fmt=olmes_preserved_by_fmt,
    )


async def adisp_group(
    gw: InferenceGateway,
    output_type: OutputType,
    reqs: Sequence[EvalRequest],
) -> list[EvalResponse]:
    """Dispatch a homogeneous request batch using async gateway methods when available."""
    if output_type == OutputType.LOGLIKELIHOOD:
        async_fn = getattr(gw, "aloglikelihood", None)
        if callable(async_fn):
            return cast(list[EvalResponse], await async_fn(reqs))
        return await asyncio.to_thread(gw.loglikelihood, reqs)
    if output_type == OutputType.LOGLIKELIHOOD_ROLLING:
        async_fn = getattr(gw, "aloglikelihood_rolling", None)
        if callable(async_fn):
            return cast(list[EvalResponse], await async_fn(reqs))
        return await asyncio.to_thread(gw.loglikelihood_rolling, reqs)
    if output_type == OutputType.CHAT:
        async_fn = getattr(gw, "achat", None)
        if callable(async_fn):
            return cast(list[EvalResponse], await async_fn(reqs))
        return await asyncio.to_thread(gw.chat, reqs)
    async_fn = getattr(gw, "agenerate_until", None)
    if callable(async_fn):
        return cast(list[EvalResponse], await async_fn(reqs))
    return await asyncio.to_thread(gw.generate_until, reqs)


def _lookup_cached_batch(
    requests: Sequence[EvalRequest],
    *,
    gw: InferenceGateway,
    task_sha256: str,
    use_cache: bool,
    effective_do_sample: bool,
    bypass_cache_read: bool,
    wal_cache: Mapping[str, dict[str, Any]],
    sqlite_store: SQLiteCacheStore,
    dtype: str | None,
    quantization: str | None,
) -> tuple[list[EvalResponse | None], list[tuple[int, EvalRequest, str]]]:
    n = len(requests)
    results: list[EvalResponse | None] = [None] * n
    misses: list[tuple[int, EvalRequest, str]] = []
    allow_read = use_cache and not effective_do_sample and not bypass_cache_read

    for idx, req in enumerate(requests):
        fp = compute_request_fingerprint(
            task_hash=task_sha256,
            model_id=gw.model_id,
            backend=gw.backend_name,
            request_payload=req.model_dump(mode="json"),
            dtype=dtype,
            quantization=quantization,
        )
        cached: dict[str, Any] | None = None
        if allow_read:
            cached = wal_cache.get(fp) or sqlite_store.get(fp, do_sample=effective_do_sample)
        if cached is not None:
            parsed = EvalResponse.model_validate(cached)
            if not parsed.thinking_truncated and not parsed.metadata.get("error"):
                results[idx] = parsed
                continue
        misses.append((idx, req, fp))
    return results, misses


def _finalize_and_store_response(
    req: EvalRequest,
    fp: str,
    resp: EvalResponse,
    *,
    use_cache: bool,
    effective_do_sample: bool,
    wal: JsonlWriteAheadLog,
    sqlite_store: SQLiteCacheStore,
    wal_cache: dict[str, dict[str, Any]],
    enable_thinking: bool,
    think_end_token: str | None,
    apply_thinking_strip_fn: Callable[..., EvalResponse],
) -> EvalResponse:
    resp = apply_thinking_strip_fn(
        resp,
        enable_thinking=enable_thinking,
        think_end_token=think_end_token,
    )
    resp = resp.model_copy(
        update={
            "metadata": {
                **resp.metadata,
                "prompt_hash": req.prompt_hash or _sha256_text(req.context),
            }
        }
    )
    if (
        use_cache
        and not effective_do_sample
        and not resp.thinking_truncated
        and not resp.metadata.get("error")
    ):
        dumped = resp.model_dump(mode="json")
        wal.append({"fingerprint": fp, "response": dumped})
        sqlite_store.put(fp, dumped, do_sample=effective_do_sample)
        wal_cache[fp] = dumped
    return resp


async def _dispatch_with_cache_async(
    requests: Sequence[EvalRequest],
    *,
    gw: InferenceGateway,
    task_sha256: str,
    use_cache: bool,
    effective_do_sample: bool,
    bypass_cache_read: bool,
    wal: JsonlWriteAheadLog,
    sqlite_store: SQLiteCacheStore,
    wal_cache: dict[str, dict[str, Any]],
    enable_thinking: bool,
    think_end_token: str | None,
    dtype: str | None,
    quantization: str | None,
    io_lock: asyncio.Lock,
    stop_event: asyncio.Event,
    apply_thinking_strip_fn: Callable[..., EvalResponse],
) -> list[EvalResponse]:
    if not requests:
        return []
    async with io_lock:
        results, misses = _lookup_cached_batch(
            requests,
            gw=gw,
            task_sha256=task_sha256,
            use_cache=use_cache,
            effective_do_sample=effective_do_sample,
            bypass_cache_read=bypass_cache_read,
            wal_cache=wal_cache,
            sqlite_store=sqlite_store,
            dtype=dtype,
            quantization=quantization,
        )

    if misses:
        grouped: dict[OutputType, list[tuple[int, EvalRequest, str]]] = {}
        for item in misses:
            grouped.setdefault(item[1].output_type, []).append(item)
        dispatched: list[tuple[int, EvalRequest, str, EvalResponse]] = []
        for otype, group_items in grouped.items():
            if stop_event.is_set():
                raise CostBudgetExceededError("Cost budget cap reached; aborting sample request.")
            batch_reqs = [it[1] for it in group_items]
            batch_resps = await adisp_group(gw, otype, batch_reqs)
            for (r_idx, r_req, r_fp), r_resp in zip(group_items, batch_resps, strict=True):
                dispatched.append((r_idx, r_req, r_fp, r_resp))

        async with io_lock:
            for r_idx, r_req, r_fp, r_resp in dispatched:
                results[r_idx] = _finalize_and_store_response(
                    r_req,
                    r_fp,
                    r_resp,
                    use_cache=use_cache,
                    effective_do_sample=effective_do_sample,
                    wal=wal,
                    sqlite_store=sqlite_store,
                    wal_cache=wal_cache,
                    enable_thinking=enable_thinking,
                    think_end_token=think_end_token,
                    apply_thinking_strip_fn=apply_thinking_strip_fn,
                )

    return [r for r in results if r is not None]


def _make_error_scored_sample(
    spec: TaskSpec,
    sample: Sample,
    reqs: Sequence[EvalRequest],
    gw: InferenceGateway,
    partial_resps: Sequence[EvalResponse],
    redacted_error: str,
) -> ScoredSample:
    if partial_resps:
        err_resps = [
            partial_resps[0].model_copy(
                update={
                    "metadata": {
                        **partial_resps[0].metadata,
                        "error": redacted_error,
                    }
                }
            ),
            *partial_resps[1:],
        ]
    else:
        first_req_id = reqs[0].request_id if reqs else f"{sample.sample_id}-err"
        err_resps = [
            EvalResponse(
                request_id=first_req_id,
                sample_id=sample.sample_id,
                text=None,
                backend=gw.backend_name,
                model_id=gw.model_id,
                metadata={"error": redacted_error},
            )
        ]
    return ScoredSample(
        sample_id=sample.sample_id,
        task_name=spec.name,
        input_text=sample.input_text,
        target=sample.target,
        choices=list(sample.choices),
        raw_responses=err_resps,
        filtered_responses={},
        metrics={"default": {}},
        doc_hash=sample.doc_hash,
        prompt_hash=(
            partial_resps[0].metadata.get("prompt_hash") if partial_resps else None
        ),
        target_hash=_sha256_text(str(sample.target)),
    )


@dataclass
class SampleExecutionOutput:
    """Result of bounded sample execution."""

    scored_samples: list[ScoredSample]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float


def execute_samples_bounded(
    sample_plans: Sequence[tuple[int, Sample, list[EvalRequest], list[EvalRequest]]],
    *,
    spec: TaskSpec,
    gw: InferenceGateway,
    task_sha256: str,
    run_id: str,
    output_dir: Path,
    concurrency: int,
    use_cache: bool,
    effective_do_sample: bool,
    wal: JsonlWriteAheadLog,
    sqlite_store: SQLiteCacheStore,
    wal_cache: dict[str, dict[str, Any]],
    run_state: RunStateStore,
    cost_guard: CostGuard,
    enable_thinking: bool,
    think_end_token: str | None,
    dtype: str | None,
    quantization: str | None,
    judge: LLMJudge | MultiJudgeJury | None,
    preserved_by_id: Mapping[str, ScoredSample] | None,
    bypass_cache_sample_ids: AbstractSet[str],
    continue_on_error: bool,
    on_progress: ProgressCallback | None,
    score_sample_fn: Callable[..., ScoredSample],
    emit_progress_fn: Callable[[ProgressCallback | None, dict[str, Any]], None],
    apply_thinking_strip_fn: Callable[..., EvalResponse],
) -> SampleExecutionOutput:
    """Execute unfinished samples with bounded concurrency, checkpoints, and budget stops."""
    total_samples = len(sample_plans)
    results_by_idx: list[ScoredSample | None] = [None] * total_samples
    pending_plans: list[tuple[int, Sample, list[EvalRequest], list[EvalRequest]]] = []

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost_usd = 0.0
    completed_count = 0

    for idx, sample, reqs, ureqs in sample_plans:
        if preserved_by_id is not None and sample.sample_id in preserved_by_id:
            prev = preserved_by_id[sample.sample_id]
            results_by_idx[idx] = prev
            pt, ct, cost = sample_usage_totals(prev)
            total_prompt_tokens += pt
            total_completion_tokens += ct
            total_cost_usd += cost
            completed_count += 1
            run_state.save_sample_checkpoint(
                run_id,
                sample.sample_id,
                idx,
                prev,
                status="completed",
            )
            emit_progress_fn(
                on_progress,
                {
                    "event": "sample_scored",
                    "run_id": run_id,
                    "index": completed_count - 1,
                    "total": total_samples,
                    "sample": prev.model_dump(mode="json"),
                    "spent_usd": total_cost_usd,
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                },
            )
        else:
            pending_plans.append((idx, sample, reqs, ureqs))

    if not pending_plans:
        run_state.update_run_status(
            run_id,
            status="running",
            completed_samples=completed_count,
            spent_usd=total_cost_usd,
        )
        return SampleExecutionOutput(
            scored_samples=[s for s in results_by_idx if s is not None],
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_cost_usd=total_cost_usd,
        )

    eff_concurrency = max(1, concurrency)

    async def _run_all() -> None:
        nonlocal total_prompt_tokens, total_completion_tokens, total_cost_usd, completed_count
        sem = asyncio.Semaphore(eff_concurrency)
        io_lock = asyncio.Lock()
        stop_event = asyncio.Event()
        budget_exc: CostBudgetExceededError | None = None
        first_error: BaseException | None = None

        async def _process_one(
            idx: int,
            sample: Sample,
            reqs: list[EvalRequest],
            ureqs: list[EvalRequest],
        ) -> None:
            nonlocal total_prompt_tokens, total_completion_tokens, total_cost_usd, completed_count
            nonlocal budget_exc, first_error
            async with sem:
                if stop_event.is_set():
                    return
                if (
                    cost_guard.max_cost_usd is not None
                    and cost_guard.max_cost_usd > 0.0
                    and (cost_guard.ledger.committed_usd + cost_guard.ledger.reserved_usd)
                    >= cost_guard.max_cost_usd
                ):
                    stop_event.set()
                    async with io_lock:
                        if budget_exc is None:
                            budget_exc = CostBudgetExceededError(
                                f"Budget cap ${cost_guard.max_cost_usd:.6f} "
                                "reached before dispatch."
                            )
                    return
                bypass_read = sample.sample_id in bypass_cache_sample_ids
                main_resps: list[EvalResponse] = []
                try:
                    main_resps = await _dispatch_with_cache_async(
                        reqs,
                        gw=gw,
                        task_sha256=task_sha256,
                        use_cache=use_cache,
                        effective_do_sample=effective_do_sample,
                        bypass_cache_read=bypass_read,
                        wal=wal,
                        sqlite_store=sqlite_store,
                        wal_cache=wal_cache,
                        enable_thinking=enable_thinking,
                        think_end_token=think_end_token,
                        dtype=dtype,
                        quantization=quantization,
                        io_lock=io_lock,
                        stop_event=stop_event,
                        apply_thinking_strip_fn=apply_thinking_strip_fn,
                    )
                    uncond_lls: list[float] | None = None
                    if ureqs:
                        uncond_resps = await _dispatch_with_cache_async(
                            ureqs,
                            gw=gw,
                            task_sha256=task_sha256,
                            use_cache=use_cache,
                            effective_do_sample=effective_do_sample,
                            bypass_cache_read=bypass_read,
                            wal=wal,
                            sqlite_store=sqlite_store,
                            wal_cache=wal_cache,
                            enable_thinking=enable_thinking,
                            think_end_token=think_end_token,
                            dtype=dtype,
                            quantization=quantization,
                            io_lock=io_lock,
                            stop_event=stop_event,
                            apply_thinking_strip_fn=apply_thinking_strip_fn,
                        )
                        uncond_lls = [
                            r.loglikelihood if r.loglikelihood is not None else 0.0
                            for r in uncond_resps
                        ]

                    if judge is not None:
                        scored = await asyncio.to_thread(
                            score_sample_fn,
                            spec,
                            sample,
                            main_resps,
                            enable_thinking=enable_thinking,
                            think_end_token=think_end_token,
                            uncond_lls=uncond_lls,
                            judge=judge,
                        )
                    else:
                        scored = score_sample_fn(
                            spec,
                            sample,
                            main_resps,
                            enable_thinking=enable_thinking,
                            think_end_token=think_end_token,
                            uncond_lls=uncond_lls,
                            judge=None,
                        )

                    async with io_lock:
                        results_by_idx[idx] = scored
                        pt, ct, cost = sample_usage_totals(scored)
                        if ureqs:
                            # Include unconditional request token usage & cost
                            for u_req_resp in uncond_resps:
                                pt += u_req_resp.usage.prompt_tokens
                                ct += u_req_resp.usage.completion_tokens
                                cost += float(u_req_resp.metadata.get("cost_usd", 0.0))
                        total_prompt_tokens += pt
                        total_completion_tokens += ct
                        total_cost_usd += cost
                        completed_count += 1
                        run_state.save_sample_checkpoint(
                            run_id,
                            sample.sample_id,
                            idx,
                            scored,
                            status="completed",
                        )
                        run_state.update_run_status(
                            run_id,
                            status="running",
                            completed_samples=completed_count,
                            spent_usd=total_cost_usd,
                        )
                        emit_progress_fn(
                            on_progress,
                            {
                                "event": "sample_scored",
                                "run_id": run_id,
                                "index": idx if eff_concurrency == 1 else completed_count - 1,
                                "total": total_samples,
                                "sample": scored.model_dump(mode="json"),
                                "spent_usd": total_cost_usd,
                                "prompt_tokens": total_prompt_tokens,
                                "completion_tokens": total_completion_tokens,
                            },
                        )
                except CostBudgetExceededError as exc:
                    stop_event.set()
                    async with io_lock:
                        if budget_exc is None:
                            budget_exc = exc
                except Exception as exc:
                    if not continue_on_error:
                        stop_event.set()
                        async with io_lock:
                            if first_error is None:
                                first_error = exc
                        return
                    redacted_err = redact_secrets(str(exc))
                    err_scored = _make_error_scored_sample(
                        spec,
                        sample,
                        reqs,
                        gw,
                        main_resps,
                        redacted_err,
                    )
                    async with io_lock:
                        results_by_idx[idx] = err_scored
                        pt, ct, cost = sample_usage_totals(err_scored)
                        total_prompt_tokens += pt
                        total_completion_tokens += ct
                        total_cost_usd += cost
                        completed_count += 1
                        run_state.save_sample_checkpoint(
                            run_id,
                            sample.sample_id,
                            idx,
                            err_scored,
                            status="failed",
                            error=redacted_err,
                        )
                        run_state.update_run_status(
                            run_id,
                            status="running",
                            completed_samples=completed_count,
                            spent_usd=total_cost_usd,
                        )
                        emit_progress_fn(
                            on_progress,
                            {
                                "event": "sample_scored",
                                "run_id": run_id,
                                "index": idx if eff_concurrency == 1 else completed_count - 1,
                                "total": total_samples,
                                "sample": err_scored.model_dump(mode="json"),
                                "spent_usd": total_cost_usd,
                                "prompt_tokens": total_prompt_tokens,
                                "completion_tokens": total_completion_tokens,
                            },
                        )

        if eff_concurrency == 1:
            for idx, sample, reqs, ureqs in pending_plans:
                if stop_event.is_set():
                    break
                await _process_one(idx, sample, reqs, ureqs)
        else:
            await asyncio.gather(*(_process_one(i, s, r, u) for i, s, r, u in pending_plans))

        if budget_exc is not None:
            ordered_partial = [s for s in results_by_idx if s is not None]
            if ordered_partial:
                flush_partial_samples(output_dir, ordered_partial)
            spent = max(total_cost_usd, cost_guard.spent_usd)
            redacted_budget_err = redact_secrets(str(budget_exc))
            run_state.update_run_status(
                run_id,
                status="budget_exceeded",
                completed_samples=len(ordered_partial),
                spent_usd=spent,
                error=redacted_budget_err,
            )
            emit_progress_fn(
                on_progress,
                {
                    "event": "budget_exceeded",
                    "run_id": run_id,
                    "task_name": spec.name,
                    "index": len(ordered_partial),
                    "total": total_samples,
                    "spent_usd": spent,
                    "max_cost_usd": cost_guard.max_cost_usd,
                    "error": redacted_budget_err,
                },
            )
            raise budget_exc

        if first_error is not None:
            ordered_partial = [s for s in results_by_idx if s is not None]
            if ordered_partial:
                flush_partial_samples(output_dir, ordered_partial)
            run_state.update_run_status(
                run_id,
                status="failed",
                completed_samples=len(ordered_partial),
                spent_usd=max(total_cost_usd, cost_guard.spent_usd),
                error=redact_secrets(str(first_error)),
            )
            raise first_error

    _run_coro_sync(_run_all())
    return SampleExecutionOutput(
        scored_samples=[s for s in results_by_idx if s is not None],
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_cost_usd=total_cost_usd,
    )


@dataclass
class OlmesExecutionOutput:
    """Result of bounded OLMES dual-format execution."""

    scored_by_fmt: dict[str, list[ScoredSample]]
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float


def execute_olmes_bounded(
    samples: Sequence[Sample],
    *,
    spec: TaskSpec,
    olmes_formats: Sequence[str],
    build_base_prompt_fn: Callable[[int, Sample], str],
    build_uncond_fn: Callable[..., list[EvalRequest]],
    eff_gen_kwargs: dict[str, Any],
    need_pmi: bool,
    gw: InferenceGateway,
    task_sha256: str,
    run_id: str,
    output_dir: Path,
    concurrency: int,
    use_cache: bool,
    effective_do_sample: bool,
    wal: JsonlWriteAheadLog,
    sqlite_store: SQLiteCacheStore,
    wal_cache: dict[str, dict[str, Any]],
    run_state: RunStateStore,
    cost_guard: CostGuard,
    enable_thinking: bool,
    think_end_token: str | None,
    dtype: str | None,
    quantization: str | None,
    judge: LLMJudge | MultiJudgeJury | None,
    olmes_preserved_by_fmt: Mapping[str, Mapping[str, ScoredSample]] | None,
    bypass_cache_sample_ids: AbstractSet[str],
    continue_on_error: bool,
    on_progress: ProgressCallback | None,
    score_sample_fn: Callable[..., ScoredSample],
    emit_progress_fn: Callable[[ProgressCallback | None, dict[str, Any]], None],
    apply_thinking_strip_fn: Callable[..., EvalResponse],
) -> OlmesExecutionOutput:
    """Execute OLMES multi-format samples with bounded concurrency and RunStateStore resume."""
    choice_samples = [(idx, s) for idx, s in enumerate(samples) if s.choices]
    n_choice_samples = len(choice_samples)
    scored_slots: dict[str, list[ScoredSample | None]] = {
        fk: [None] * n_choice_samples for fk in olmes_formats
    }
    pending: list[tuple[int, int, Sample]] = []

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_cost_usd = 0.0
    completed_count = 0
    primary_fmt = olmes_formats[0]

    for slot_idx, (orig_idx, sample) in enumerate(choice_samples):
        all_preserved = olmes_preserved_by_fmt is not None and all(
            sample.sample_id in olmes_preserved_by_fmt.get(fk, {}) for fk in olmes_formats
        )
        if all_preserved and olmes_preserved_by_fmt is not None:
            for fk in olmes_formats:
                prev = olmes_preserved_by_fmt[fk][sample.sample_id]
                scored_slots[fk][slot_idx] = prev
                pt, ct, cost = sample_usage_totals(prev)
                total_prompt_tokens += pt
                total_completion_tokens += ct
                total_cost_usd += cost
                run_state.save_sample_checkpoint(
                    run_id,
                    f"{sample.sample_id}{_OLMES_CHECKPOINT_SEP}{fk}",
                    orig_idx,
                    prev,
                    status="completed",
                )
            completed_count += 1
            prim_prev = scored_slots[primary_fmt][slot_idx]
            if prim_prev is not None:
                emit_progress_fn(
                    on_progress,
                    {
                        "event": "sample_scored",
                        "run_id": run_id,
                        "index": completed_count - 1,
                        "total": len(samples),
                        "sample": prim_prev.model_dump(mode="json"),
                        "spent_usd": total_cost_usd,
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                    },
                )
        else:
            pending.append((slot_idx, orig_idx, sample))

    if not pending:
        run_state.update_run_status(
            run_id,
            status="running",
            completed_samples=completed_count,
            spent_usd=total_cost_usd,
        )
        return OlmesExecutionOutput(
            scored_by_fmt={
                fk: [s for s in scored_slots[fk] if s is not None] for fk in olmes_formats
            },
            total_prompt_tokens=total_prompt_tokens,
            total_completion_tokens=total_completion_tokens,
            total_cost_usd=total_cost_usd,
        )

    eff_concurrency = max(1, concurrency)

    async def _run_all_olmes() -> None:
        nonlocal total_prompt_tokens, total_completion_tokens, total_cost_usd, completed_count
        sem = asyncio.Semaphore(eff_concurrency)
        io_lock = asyncio.Lock()
        stop_event = asyncio.Event()
        budget_exc: CostBudgetExceededError | None = None
        first_error: BaseException | None = None

        async def _process_sample(slot_idx: int, orig_idx: int, sample: Sample) -> None:
            nonlocal total_prompt_tokens, total_completion_tokens, total_cost_usd, completed_count
            nonlocal budget_exc, first_error
            async with sem:
                if stop_event.is_set():
                    return
                if (
                    cost_guard.max_cost_usd is not None
                    and cost_guard.max_cost_usd > 0.0
                    and (cost_guard.ledger.committed_usd + cost_guard.ledger.reserved_usd)
                    >= cost_guard.max_cost_usd
                ):
                    stop_event.set()
                    async with io_lock:
                        if budget_exc is None:
                            budget_exc = CostBudgetExceededError(
                                f"Budget cap ${cost_guard.max_cost_usd:.6f} "
                                "reached before dispatch."
                            )
                    return
                bypass_read = sample.sample_id in bypass_cache_sample_ids
                base_prompt = build_base_prompt_fn(orig_idx, sample)
                bundles = build_olmes_dual_prompts(
                    base_prompt,
                    sample.choices,
                    labels=spec.olmes_option_labels,
                )
                fmt_scored: dict[str, ScoredSample] = {}
                fmt_pt = 0
                fmt_ct = 0
                fmt_cost = 0.0
                try:
                    for fk in olmes_formats:
                        bundle = bundles[fk]
                        prompt_hash = _sha256_text(bundle.context)
                        cond_reqs: list[EvalRequest] = []
                        for c_idx, cont in enumerate(bundle.continuations):
                            ctx_clean, cont_clean = transfer_trailing_whitespace(
                                bundle.context, cont
                            )
                            cond_reqs.append(
                                EvalRequest(
                                    request_id=f"{sample.sample_id}-{fk}-c{c_idx}",
                                    sample_id=sample.sample_id,
                                    task_name=spec.name,
                                    output_type=OutputType.LOGLIKELIHOOD,
                                    context=ctx_clean,
                                    continuation=cont_clean,
                                    generation_kwargs=dict(eff_gen_kwargs),
                                    do_sample=effective_do_sample,
                                    prompt_hash=prompt_hash,
                                )
                            )
                        cond_resps = await _dispatch_with_cache_async(
                            cond_reqs,
                            gw=gw,
                            task_sha256=task_sha256,
                            use_cache=use_cache,
                            effective_do_sample=effective_do_sample,
                            bypass_cache_read=bypass_read,
                            wal=wal,
                            sqlite_store=sqlite_store,
                            wal_cache=wal_cache,
                            enable_thinking=enable_thinking,
                            think_end_token=think_end_token,
                            dtype=dtype,
                            quantization=quantization,
                            io_lock=io_lock,
                            stop_event=stop_event,
                            apply_thinking_strip_fn=apply_thinking_strip_fn,
                        )
                        for r in cond_resps:
                            fmt_pt += r.usage.prompt_tokens
                            fmt_ct += r.usage.completion_tokens
                            fmt_cost += float(r.metadata.get("cost_usd", 0.0))

                        uncond_lls: list[float] | None = None
                        if need_pmi:
                            uncond_reqs = build_uncond_fn(
                                sample.sample_id,
                                spec.name,
                                bundle.continuations,
                                prefix_tag=f"{fk}-",
                                generation_kwargs=eff_gen_kwargs,
                                do_sample=effective_do_sample,
                            )
                            uncond_resps = await _dispatch_with_cache_async(
                                uncond_reqs,
                                gw=gw,
                                task_sha256=task_sha256,
                                use_cache=use_cache,
                                effective_do_sample=effective_do_sample,
                                bypass_cache_read=bypass_read,
                                wal=wal,
                                sqlite_store=sqlite_store,
                                wal_cache=wal_cache,
                                enable_thinking=enable_thinking,
                                think_end_token=think_end_token,
                                dtype=dtype,
                                quantization=quantization,
                                io_lock=io_lock,
                                stop_event=stop_event,
                                apply_thinking_strip_fn=apply_thinking_strip_fn,
                            )
                            for r in uncond_resps:
                                fmt_pt += r.usage.prompt_tokens
                                fmt_ct += r.usage.completion_tokens
                                fmt_cost += float(r.metadata.get("cost_usd", 0.0))
                            uncond_lls = [
                                r.loglikelihood if r.loglikelihood is not None else 0.0
                                for r in uncond_resps
                            ]

                        if judge is not None:
                            sc = await asyncio.to_thread(
                                score_sample_fn,
                                spec,
                                sample,
                                cond_resps,
                                enable_thinking=enable_thinking,
                                think_end_token=think_end_token,
                                continuations=bundle.continuations,
                                uncond_lls=uncond_lls,
                                judge=judge,
                            )
                        else:
                            sc = score_sample_fn(
                                spec,
                                sample,
                                cond_resps,
                                enable_thinking=enable_thinking,
                                think_end_token=think_end_token,
                                continuations=bundle.continuations,
                                uncond_lls=uncond_lls,
                                judge=None,
                            )
                        fmt_scored[fk] = sc

                    async with io_lock:
                        for fk, sc in fmt_scored.items():
                            scored_slots[fk][slot_idx] = sc
                            run_state.save_sample_checkpoint(
                                run_id,
                                f"{sample.sample_id}{_OLMES_CHECKPOINT_SEP}{fk}",
                                orig_idx,
                                sc,
                                status="completed",
                            )
                        total_prompt_tokens += fmt_pt
                        total_completion_tokens += fmt_ct
                        total_cost_usd += fmt_cost
                        completed_count += 1
                        run_state.update_run_status(
                            run_id,
                            status="running",
                            completed_samples=completed_count,
                            spent_usd=total_cost_usd,
                        )
                        emit_progress_fn(
                            on_progress,
                            {
                                "event": "sample_scored",
                                "run_id": run_id,
                                "index": orig_idx if eff_concurrency == 1 else completed_count - 1,
                                "total": len(samples),
                                "sample": fmt_scored[primary_fmt].model_dump(mode="json"),
                                "spent_usd": total_cost_usd,
                                "prompt_tokens": total_prompt_tokens,
                                "completion_tokens": total_completion_tokens,
                            },
                        )
                except CostBudgetExceededError as exc:
                    stop_event.set()
                    async with io_lock:
                        if budget_exc is None:
                            budget_exc = exc
                except Exception as exc:
                    if not continue_on_error:
                        stop_event.set()
                        async with io_lock:
                            if first_error is None:
                                first_error = exc
                        return
                    redacted_err = redact_secrets(str(exc))
                    async with io_lock:
                        for fk in olmes_formats:
                            err_sc = _make_error_scored_sample(
                                spec,
                                sample,
                                [],
                                gw,
                                [],
                                redacted_err,
                            )
                            scored_slots[fk][slot_idx] = err_sc
                            run_state.save_sample_checkpoint(
                                run_id,
                                f"{sample.sample_id}{_OLMES_CHECKPOINT_SEP}{fk}",
                                orig_idx,
                                err_sc,
                                status="failed",
                                error=redacted_err,
                            )
                        total_prompt_tokens += fmt_pt
                        total_completion_tokens += fmt_ct
                        total_cost_usd += fmt_cost
                        completed_count += 1
                        run_state.update_run_status(
                            run_id,
                            status="running",
                            completed_samples=completed_count,
                            spent_usd=total_cost_usd,
                        )

        if eff_concurrency == 1:
            for slot_idx, orig_idx, sample in pending:
                if stop_event.is_set():
                    break
                await _process_sample(slot_idx, orig_idx, sample)
        else:
            await asyncio.gather(*(_process_sample(s_i, o_i, s) for s_i, o_i, s in pending))

        if budget_exc is not None:
            partial_primary = [s for s in scored_slots[primary_fmt] if s is not None]
            if partial_primary:
                flush_partial_samples(output_dir, partial_primary)
            spent = max(total_cost_usd, cost_guard.spent_usd)
            redacted_budget_err = redact_secrets(str(budget_exc))
            run_state.update_run_status(
                run_id,
                status="budget_exceeded",
                completed_samples=len(partial_primary),
                spent_usd=spent,
                error=redacted_budget_err,
            )
            emit_progress_fn(
                on_progress,
                {
                    "event": "budget_exceeded",
                    "run_id": run_id,
                    "task_name": spec.name,
                    "index": len(partial_primary),
                    "total": len(samples),
                    "spent_usd": spent,
                    "max_cost_usd": cost_guard.max_cost_usd,
                    "error": redacted_budget_err,
                },
            )
            raise budget_exc

        if first_error is not None:
            partial_primary = [s for s in scored_slots[primary_fmt] if s is not None]
            if partial_primary:
                flush_partial_samples(output_dir, partial_primary)
            run_state.update_run_status(
                run_id,
                status="failed",
                completed_samples=len(partial_primary),
                spent_usd=max(total_cost_usd, cost_guard.spent_usd),
                error=redact_secrets(str(first_error)),
            )
            raise first_error

    _run_coro_sync(_run_all_olmes())
    return OlmesExecutionOutput(
        scored_by_fmt={
            fk: [s for s in scored_slots[fk] if s is not None] for fk in olmes_formats
        },
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_cost_usd=total_cost_usd,
    )
