"""Unit tests for HttpBYOKGateway concurrency, retries, CostGuard, and SQLite WAL writes."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest

from eval_studio.cache.run_state import RunStateStore
from eval_studio.cache.sqlite_store import SQLiteCacheStore
from eval_studio.core.schema import EvalRequest, OutputType, ScoredSample
from eval_studio.gateway.cost import CostBudgetExceededError, CostGuard
from eval_studio.gateway.http import HttpBYOKGateway
from eval_studio.gateway.secrets import SecretRole


class _ConcurrentMockTransport(httpx.AsyncBaseTransport):
    """Async transport tracking peak in-flight requests and scripted responses."""

    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.in_flight = 0
        self.peak_in_flight = 0
        self.call_count = 0
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.call_count += 1
        self.requests.append(request)
        self.in_flight += 1
        if self.in_flight > self.peak_in_flight:
            self.peak_in_flight = self.in_flight
        try:
            resp = self._handler(request, self.call_count)
            if asyncio.iscoroutine(resp):
                return await resp
            return resp
        finally:
            self.in_flight -= 1


def _make_gen_request(idx: int, *, max_tokens: int = 100) -> EvalRequest:
    return EvalRequest(
        request_id=f"req-{idx}",
        sample_id=f"s-{idx}",
        task_name="concurrency_test",
        output_type=OutputType.GENERATE_UNTIL,
        context=f"Question {idx}: Summarize clinical finding.",
        generation_kwargs={"max_tokens": max_tokens},
    )


def _make_ll_request(idx: int) -> EvalRequest:
    return EvalRequest(
        request_id=f"ll-{idx}",
        sample_id=f"s-{idx}",
        task_name="ll_concurrency_test",
        output_type=OutputType.LOGLIKELIHOOD,
        context=f"Normal resting heart rate {idx} is",
        continuation=" 60-100 bpm",
    )


@pytest.mark.asyncio
async def test_http_gateway_concurrency_respects_budget_without_clamping_to_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TARGET_API_KEY", "sk-test-concurrency-1234567890")

    async def _handler(request: httpx.Request, call_idx: int) -> httpx.Response:
        await asyncio.sleep(0.05)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"ans-{call_idx}"}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            },
        )

    transport = _ConcurrentMockTransport(_handler)
    # Pricing: $1.0 / 1M input, $2.0 / 1M output.
    # Estimated cost per request (~5 words + 100 max_tokens):
    # (5 / 1e6)*1 + (100 / 1e6)*2 = 0.000205 USD.
    # Budget 0.0020 USD easily fits 6 requests while staying concurrent at 3.
    guard = CostGuard(max_cost_usd=0.0020)
    gw = HttpBYOKGateway(
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        role=SecretRole.TARGET,
        cost_guard=guard,
        token_pricing={"input_usd_per_1m": 1.0, "output_usd_per_1m": 2.0},
        max_concurrent=3,
        max_retries=1,
        transport=transport,
    )

    reqs = [_make_gen_request(i) for i in range(6)]
    resps = await gw.agenerate_until(reqs)

    assert len(resps) == 6
    assert 2 <= transport.peak_in_flight <= 3
    assert guard.spent_usd <= 0.0020
    assert guard.reserved_usd == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_http_gateway_stops_cleanly_at_max_cost_usd_without_exceeding_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TARGET_API_KEY", "sk-test-budget-cap-1234567890")

    async def _handler(request: httpx.Request, call_idx: int) -> httpx.Response:
        await asyncio.sleep(0.02)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"ok-{call_idx}"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    transport = _ConcurrentMockTransport(_handler)
    # Actual cost per request: (1000/1e6)*10 + (500/1e6)*20 = 0.01 + 0.01 = 0.02 USD.
    # Estimated cost per request (~5 words + 100 max_tokens): ~0.00205 USD.
    # With max_cost_usd=0.05 and concurrency=3, at most 2 actual commits (0.04) succeed
    # before reservation/commit hits the 0.05 cap, and cumulative spent never exceeds 0.05.
    guard = CostGuard(max_cost_usd=0.05)
    gw = HttpBYOKGateway(
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        role=SecretRole.TARGET,
        cost_guard=guard,
        token_pricing={"input_usd_per_1m": 10.0, "output_usd_per_1m": 20.0},
        max_concurrent=3,
        max_retries=0,
        transport=transport,
    )

    reqs = [_make_gen_request(i) for i in range(10)]
    with pytest.raises(CostBudgetExceededError):
        await gw.agenerate_until(reqs)

    assert guard.spent_usd <= 0.05
    assert guard.reserved_usd == pytest.approx(0.0)
    assert transport.call_count < len(reqs)


@pytest.mark.asyncio
async def test_http_gateway_retries_429_retry_after_and_503_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TARGET_API_KEY", "sk-test-retry-ok-1234567890")

    def _handler(request: httpx.Request, call_idx: int) -> httpx.Response:
        if call_idx == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "0.01"},
                json={"error": "rate limit hit"},
            )
        if call_idx == 2:
            return httpx.Response(503, text="upstream temporarily unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Recovered"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    transport = _ConcurrentMockTransport(_handler)
    gw = HttpBYOKGateway(
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        role=SecretRole.TARGET,
        max_retries=3,
        retry_base_seconds=0.005,
        retry_max_seconds=0.02,
        max_retry_after_seconds=0.05,
        transport=transport,
    )

    resps = await gw.agenerate_until([_make_gen_request(1)])
    assert len(resps) == 1
    assert resps[0].text == "Recovered"
    assert transport.call_count == 3


@pytest.mark.asyncio
async def test_http_gateway_exhausted_retries_redacts_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-supersecret-leakcheck-99887766"
    monkeypatch.setenv("TARGET_API_KEY", secret)

    def _handler(request: httpx.Request, call_idx: int) -> httpx.Response:
        return httpx.Response(
            503,
            text=f"Service unavailable for Bearer {secret} and raw={secret}",
        )

    transport = _ConcurrentMockTransport(_handler)
    gw = HttpBYOKGateway(
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        role=SecretRole.TARGET,
        max_retries=2,
        retry_base_seconds=0.002,
        retry_max_seconds=0.01,
        transport=transport,
    )

    with pytest.raises(Exception) as exc_info:
        await gw.agenerate_until([_make_gen_request(1)])

    assert transport.call_count == 3
    err_msg = str(exc_info.value)
    assert secret not in err_msg
    assert "[REDACTED_SECRET]" in err_msg


@pytest.mark.asyncio
async def test_aloglikelihood_respects_cost_guard_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-ll-secret-4455667788"
    monkeypatch.setenv("TARGET_API_KEY", secret)

    def _retry_handler(request: httpx.Request, call_idx: int) -> httpx.Response:
        if call_idx == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"}, text="slow down")
        if call_idx == 2:
            return httpx.Response(503, text="busy")
        return httpx.Response(
            200,
            json={
                "choices": [{"logprobs": {"token_logprobs": [-0.5, -0.25]}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 0},
            },
        )

    transport = _ConcurrentMockTransport(_retry_handler)
    guard = CostGuard(max_cost_usd=0.01)
    gw = HttpBYOKGateway(
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        role=SecretRole.TARGET,
        cost_guard=guard,
        token_pricing={"input_usd_per_1m": 10.0, "output_usd_per_1m": 0.0},
        max_retries=2,
        retry_base_seconds=0.002,
        retry_max_seconds=0.01,
        max_retry_after_seconds=0.05,
        transport=transport,
    )

    resps = await gw.aloglikelihood([_make_ll_request(1)])
    assert len(resps) == 1
    assert resps[0].loglikelihood == pytest.approx(-0.75)
    assert guard.spent_usd == pytest.approx(0.005)
    assert guard.reserved_usd == pytest.approx(0.0)

    # Now verify CostBudgetExceededError when budget is exhausted for additional loglikelihoods
    tight_guard = CostGuard(max_cost_usd=0.006)
    gw_tight = HttpBYOKGateway(
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        role=SecretRole.TARGET,
        cost_guard=tight_guard,
        token_pricing={"input_usd_per_1m": 10.0, "output_usd_per_1m": 0.0},
        max_concurrent=2,
        max_retries=0,
        transport=_ConcurrentMockTransport(
            lambda req, idx: httpx.Response(
                200,
                json={
                    "choices": [{"loglikelihood": -1.2}],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 0},
                },
            )
        ),
    )
    with pytest.raises(CostBudgetExceededError):
        await gw_tight.aloglikelihood([_make_ll_request(i) for i in range(4)])
    assert tight_guard.spent_usd <= 0.006
    assert tight_guard.reserved_usd == pytest.approx(0.0)

    # Verify exhausted retry error redacts secrets in aloglikelihood
    gw_fail = HttpBYOKGateway(
        model_id="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        role=SecretRole.TARGET,
        max_retries=1,
        retry_base_seconds=0.002,
        retry_max_seconds=0.01,
        transport=_ConcurrentMockTransport(
            lambda req, idx: httpx.Response(503, text=f"bad key {secret}")
        ),
    )
    with pytest.raises(Exception) as exc_info:
        await gw_fail.aloglikelihood([_make_ll_request(99)])
    assert secret not in str(exc_info.value)


def test_concurrent_run_state_and_sqlite_cache_writes_no_lock_errors(
    tmp_path: Path,
) -> None:
    run_store = RunStateStore(tmp_path / "run_state.sqlite3")
    cache_store = SQLiteCacheStore(tmp_path / "cache.sqlite3")
    run_id = "concurrent-run-001"
    run_store.upsert_run(
        run_id=run_id,
        output_dir=tmp_path / "out",
        task_path=tmp_path / "task.yaml",
        task_sha256="a" * 64,
        status="running",
        total_samples=24,
    )

    def _write_worker(i: int) -> None:
        sample = ScoredSample(
            sample_id=f"s-{i:03d}",
            task_name="concurrent_task",
            input_text=f"Prompt {i}",
            target="Vitamin C",
            filtered_responses={"default": ["vitamin c"]},
            metrics={"default": {"exact_match": 1.0}},
        )
        run_store.save_sample_checkpoint(run_id, f"s-{i:03d}", i, sample, status="completed")
        run_store.update_run_status(
            run_id,
            status="running",
            completed_samples=i + 1,
            spent_usd=0.001 * (i + 1),
        )
        cache_store.put(f"fp-{i:03d}", {"sample_id": f"s-{i:03d}", "ok": True})

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_write_worker, range(24)))

    completed = run_store.load_completed_samples(run_id)
    assert len(completed) == 24
    for i in range(24):
        assert f"s-{i:03d}" in completed
        assert cache_store.get(f"fp-{i:03d}") == {"sample_id": f"s-{i:03d}", "ok": True}
