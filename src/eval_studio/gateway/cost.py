"""Pre-flight USD cost estimator and --max-cost-usd circuit breaker."""

from __future__ import annotations

import asyncio
import threading
import uuid
from dataclasses import dataclass


class CostBudgetExceededError(RuntimeError):
    """Raised when estimated or actual API spend exceeds --max-cost-usd."""


@dataclass(frozen=True)
class CostEstimate:
    """Estimated token and USD cost for a batch or full evaluation run."""

    prompt_tokens: int
    completion_tokens: int
    estimated_usd: float


@dataclass(frozen=True)
class PreFlightCostEstimate:
    """Pre-flight cost breakdown across target passes and optional LLM judge grading."""

    n_samples: int
    repeats: int
    target_prompt_tokens: int
    target_completion_tokens: int
    target_usd: float
    judge_enabled: bool
    judge_prompt_tokens: int
    judge_completion_tokens: int
    judge_usd: float
    total_usd: float


class BudgetLedger:
    """Atomic pre-dispatch budget ledger guarded by asyncio.Lock and threading.RLock."""

    def __init__(self, max_cost_usd: float | None = None) -> None:
        if max_cost_usd is not None and max_cost_usd < 0.0:
            raise ValueError(f"--max-cost-usd must be >= 0.0, got {max_cost_usd}")
        self.max_cost_usd = max_cost_usd
        self.committed_usd: float = 0.0
        self._reservations: dict[str, float] = {}
        self._sync_lock = threading.RLock()
        self._async_locks: dict[int, asyncio.Lock] = {}

    def _get_async_lock(self) -> asyncio.Lock:
        loop_id = id(asyncio.get_running_loop())
        with self._sync_lock:
            lock = self._async_locks.get(loop_id)
            if lock is None:
                lock = asyncio.Lock()
                self._async_locks[loop_id] = lock
            return lock

    @property
    def reserved_usd(self) -> float:
        with self._sync_lock:
            return sum(self._reservations.values())

    def reserve_sync(self, estimated_max_usd: float) -> str:
        """Atomically reserve estimated_max_usd before dispatch."""
        if estimated_max_usd < 0.0:
            raise ValueError(f"estimated_max_usd must be >= 0.0, got {estimated_max_usd}")
        with self._sync_lock:
            current_reserved = sum(self._reservations.values())
            projected = self.committed_usd + current_reserved + estimated_max_usd
            if self.max_cost_usd is not None and projected > self.max_cost_usd:
                raise CostBudgetExceededError(
                    f"Projected spend ${projected:.6f} exceeds "
                    f"--max-cost-usd=${self.max_cost_usd:.6f}"
                )
            reservation_id = uuid.uuid4().hex
            self._reservations[reservation_id] = float(estimated_max_usd)
            return reservation_id

    def reconcile_sync(self, reservation_id: str, actual_usd: float) -> None:
        """Finalize a reservation with actual_usd upon completion."""
        if actual_usd < 0.0:
            raise ValueError(f"actual_usd must be >= 0.0, got {actual_usd}")
        with self._sync_lock:
            self._reservations.pop(reservation_id, None)
            projected = self.committed_usd + actual_usd
            if self.max_cost_usd is not None and projected > self.max_cost_usd:
                raise CostBudgetExceededError(
                    f"Projected spend ${projected:.6f} exceeds "
                    f"--max-cost-usd=${self.max_cost_usd:.6f}"
                )
            self.committed_usd = projected

    def release_sync(self, reservation_id: str) -> None:
        """Release an unused reservation after failure or cancellation."""
        with self._sync_lock:
            self._reservations.pop(reservation_id, None)

    async def reserve(self, estimated_max_usd: float) -> str:
        """Async atomic pre-dispatch reservation guarded by asyncio.Lock."""
        async with self._get_async_lock():
            return self.reserve_sync(estimated_max_usd)

    async def reconcile(self, reservation_id: str, actual_usd: float) -> None:
        """Async reservation reconciliation guarded by asyncio.Lock."""
        async with self._get_async_lock():
            self.reconcile_sync(reservation_id, actual_usd)

    async def release(self, reservation_id: str) -> None:
        """Async reservation release guarded by asyncio.Lock."""
        async with self._get_async_lock():
            self.release_sync(reservation_id)


class CostGuard:
    """Enforces a hard USD ceiling across an evaluation run."""

    def __init__(self, max_cost_usd: float | None = None) -> None:
        self.ledger = BudgetLedger(max_cost_usd=max_cost_usd)
        self.max_cost_usd = self.ledger.max_cost_usd
        self._lock = self.ledger._sync_lock
        self._legacy_ids: list[tuple[float, str]] = []

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self.ledger.committed_usd

    @spent_usd.setter
    def spent_usd(self, value: float) -> None:
        with self._lock:
            self.ledger.committed_usd = float(value)

    @property
    def reserved_usd(self) -> float:
        return self.ledger.reserved_usd

    def estimate_batch(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        *,
        input_usd_per_1m: float = 0.0,
        output_usd_per_1m: float = 0.0,
    ) -> CostEstimate:
        """Estimate USD spend for a token budget."""
        estimated = (prompt_tokens / 1_000_000.0) * input_usd_per_1m + (
            completion_tokens / 1_000_000.0
        ) * output_usd_per_1m
        return CostEstimate(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_usd=estimated,
        )

    def estimate_run(
        self,
        *,
        n_samples: int,
        avg_prompt_tokens: int,
        max_gen_toks: int,
        repeats: int = 1,
        input_usd_per_1m: float = 0.0,
        output_usd_per_1m: float = 0.0,
        judge_enabled: bool = False,
        judge_input_usd_per_1m: float = 0.0,
        judge_output_usd_per_1m: float = 0.0,
        judge_completion_tokens: int = 128,
    ) -> PreFlightCostEstimate:
        """Compute full pre-flight target*repeats + optional judge USD estimate."""
        total_target_calls = max(0, n_samples) * max(1, repeats)
        target_in = total_target_calls * max(1, avg_prompt_tokens)
        target_out = total_target_calls * max(1, max_gen_toks)
        target_usd = self.estimate_batch(
            target_in,
            target_out,
            input_usd_per_1m=input_usd_per_1m,
            output_usd_per_1m=output_usd_per_1m,
        ).estimated_usd

        judge_in = 0
        judge_out = 0
        judge_usd = 0.0
        if judge_enabled:
            judge_in = total_target_calls * (max(1, avg_prompt_tokens) + max(1, max_gen_toks))
            judge_out = total_target_calls * max(1, judge_completion_tokens)
            judge_usd = self.estimate_batch(
                judge_in,
                judge_out,
                input_usd_per_1m=judge_input_usd_per_1m,
                output_usd_per_1m=judge_output_usd_per_1m,
            ).estimated_usd

        return PreFlightCostEstimate(
            n_samples=n_samples,
            repeats=repeats,
            target_prompt_tokens=target_in,
            target_completion_tokens=target_out,
            target_usd=target_usd,
            judge_enabled=judge_enabled,
            judge_prompt_tokens=judge_in,
            judge_completion_tokens=judge_out,
            judge_usd=judge_usd,
            total_usd=target_usd + judge_usd,
        )

    def _pop_legacy_id(self, reserved_usd: float) -> str:
        for i, (amt, rid) in enumerate(self._legacy_ids):
            if abs(amt - reserved_usd) < 1e-12:
                self._legacy_ids.pop(i)
                return rid
        return ""

    def try_reserve(self, estimated_usd: float) -> float:
        """Reserve estimated USD for an in-flight request under lock."""
        with self._lock:
            rid = self.ledger.reserve_sync(estimated_usd)
            self._legacy_ids.append((float(estimated_usd), rid))
            return float(estimated_usd)

    def commit_reserved(self, reserved_usd: float, actual_usd: float) -> None:
        """Release reservation and record actual spend if within --max-cost-usd."""
        if reserved_usd < 0.0:
            raise ValueError(f"reserved_usd must be >= 0.0, got {reserved_usd}")
        with self._lock:
            rid = self._pop_legacy_id(reserved_usd)
            self.ledger.reconcile_sync(rid, actual_usd)

    def release_reserved(self, reserved_usd: float) -> None:
        """Release an unused reservation after failure or cancellation."""
        with self._lock:
            rid = self._pop_legacy_id(reserved_usd)
            if rid:
                self.ledger.release_sync(rid)

    def check_and_record(self, additional_usd: float) -> None:
        """Raise CostBudgetExceededError if spending additional_usd breaches the cap."""
        self.ledger.reconcile_sync("", additional_usd)
