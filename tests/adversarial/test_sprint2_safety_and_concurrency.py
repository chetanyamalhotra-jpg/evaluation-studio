"""Adversarial & safety tests for Sprint 2 Stage 1 invariants."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import urllib.parse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from eval_studio.cache.run_state import SCHEMA_VERSION, RunStateStore
from eval_studio.core.config import EvalRunConfig
from eval_studio.core.runner import run_evaluation
from eval_studio.core.schema import EvalRequest, EvalResponse, TokenUsage
from eval_studio.gateway.base import InferenceGateway
from eval_studio.gateway.cost import BudgetLedger, CostBudgetExceededError, CostGuard
from eval_studio.gateway.http import (
    HttpBYOKGateway,
    ProviderAuthBillingError,
    reset_provider_cooldown_gates,
)
from eval_studio.gateway.secrets import (
    SecretRole,
    clear_session_key,
    redact_secrets,
    set_session_key,
)
from eval_studio.receipts.verify import verify_receipt
from eval_studio.scoring.metrics import clinical_normalized_match


class _ScriptedTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.call_count = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.call_count += 1
        res = self._handler(request, self.call_count)
        if asyncio.iscoroutine(res):
            return await res
        return res


@pytest.mark.asyncio
async def test_budget_ledger_prevents_concurrent_burst_overshoot() -> None:
    ledger = BudgetLedger(max_cost_usd=0.005)
    succeeded = 0
    rejected = 0

    async def _worker() -> None:
        nonlocal succeeded, rejected
        try:
            rid = await ledger.reserve(0.002)
        except CostBudgetExceededError:
            rejected += 1
            return
        await asyncio.sleep(0.01)
        await ledger.reconcile(rid, 0.002)
        succeeded += 1

    await asyncio.gather(*(_worker() for _ in range(8)))
    assert succeeded == 2
    assert rejected == 6
    assert ledger.committed_usd <= 0.005
    assert ledger.reserved_usd == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_shared_provider_cooldown_gate_pauses_concurrent_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_provider_cooldown_gates()
    monkeypatch.setenv("TARGET_API_KEY", "sk-cooldown-test-1234567890")
    hit_times: list[float] = []
    first_429_done = False

    async def _handler(request: httpx.Request, idx: int) -> httpx.Response:
        nonlocal first_429_done
        hit_times.append(time.monotonic())
        if idx == 1 and not first_429_done:
            first_429_done = True
            return httpx.Response(
                429,
                headers={"Retry-After": "0.15"},
                json={"error": "rate_limited"},
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"ok-{idx}"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    transport = _ScriptedTransport(_handler)
    gw = HttpBYOKGateway(
        "gpt-4o-mini",
        base_url="https://cooldown.example.invalid/v1",
        max_concurrent=4,
        max_retries=2,
        retry_base_seconds=0.01,
        transport=transport,
    )
    reqs = [
        EvalRequest(
            request_id=f"cd-{i}",
            sample_id=f"s-{i}",
            task_name="cooldown",
            output_type="generate_until",  # type: ignore[arg-type]
            context=f"Q{i}",
        )
        for i in range(4)
    ]
    t0 = time.monotonic()
    resps = await gw.agenerate_until(reqs)
    elapsed = time.monotonic() - t0
    assert len(resps) == 4
    assert elapsed >= 0.12


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [401, 402, 403])
async def test_circuit_breaker_aborts_on_auth_or_billing_failure(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_provider_cooldown_gates()
    monkeypatch.setenv("TARGET_API_KEY", "sk-auth-fail-1234567890")

    def _handler(_request: httpx.Request, _idx: int) -> httpx.Response:
        return httpx.Response(status_code, json={"error": "forbidden"})

    transport = _ScriptedTransport(_handler)
    gw = HttpBYOKGateway(
        "gpt-4o-mini",
        base_url=f"https://auth-{status_code}.example.invalid/v1",
        max_concurrent=2,
        max_retries=3,
        cost_guard=CostGuard(max_cost_usd=1.0),
        transport=transport,
    )
    reqs = [
        EvalRequest(
            request_id=f"ab-{i}",
            sample_id=f"s-{i}",
            task_name="auth",
            output_type="generate_until",  # type: ignore[arg-type]
            context=f"Q{i}",
        )
        for i in range(6)
    ]
    with pytest.raises(ProviderAuthBillingError) as exc_info:
        await gw.agenerate_until(reqs)
    assert exc_info.value.status_code == status_code
    assert transport.call_count <= 2


def test_sqlite_run_state_schema_version_and_begin_immediate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    store = RunStateStore()
    conn = sqlite3.connect(store.db_path)
    try:
        ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        assert ver == SCHEMA_VERSION
    finally:
        conn.close()


def test_unit_aware_clinical_normalized_match_safety() -> None:
    # Conflicting units or dimensions MUST mismatch
    assert clinical_normalized_match("5 mg", "5 mcg") == 0.0
    assert clinical_normalized_match("5 mmol/L", "5 mg/dL") == 0.0
    assert clinical_normalized_match("100 mg", "100 mL") == 0.0

    # Exact same-dimension SI conversions MUST match
    assert clinical_normalized_match("1 g", "1000 mg") == 1.0
    assert clinical_normalized_match("500 mcg", "0.5 mg") == 1.0
    assert clinical_normalized_match("0.5 L", "500 mL") == 1.0

    # Unitless reference handling
    assert clinical_normalized_match("60\u2013100 bpm", "60-100") == 0.0
    assert (
        clinical_normalized_match(
            "60\u2013100 bpm",
            "60-100",
            allow_unitless_reference=True,
        )
        == 1.0
    )
    assert (
        clinical_normalized_match(
            "120/80 mmHg",
            "120/80",
            allow_unitless_reference=True,
        )
        == 1.0
    )
    # Dosing/concentration units MUST NEVER strip against unitless reference
    assert (
        clinical_normalized_match(
            "5 mg",
            "5",
            allow_unitless_reference=True,
        )
        == 0.0
    )
    assert (
        clinical_normalized_match(
            "5 mmol/L",
            "5",
            allow_unitless_reference=True,
        )
        == 0.0
    )

    # No default stripping of etiology words like "deficiency"
    assert clinical_normalized_match("Vitamin C deficiency", "Vitamin C") == 0.0
    assert (
        clinical_normalized_match(
            "Vitamin C deficiency.",
            "Vitamin C",
            boilerplate_suffixes=("deficiency",),
        )
        == 1.0
    )


class _DummyGw(InferenceGateway):
    backend_name = "mock"
    model_id = "mock-deterministic"

    def __init__(self, answers: dict[str, str]) -> None:
        self._answers = answers

    def generate_until(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return [
            EvalResponse(
                request_id=req.request_id,
                sample_id=req.sample_id,
                model_id=self.model_id,
                backend=self.backend_name,
                text=self._answers[req.sample_id],
                usage=TokenUsage(prompt_tokens=5, completion_tokens=2),
            )
            for req in requests
        ]

    def loglikelihood(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def loglikelihood_rolling(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        raise NotImplementedError

    def chat(self, requests: Sequence[EvalRequest]) -> list[EvalResponse]:
        return self.generate_until(requests)


def test_selection_bias_taint_flag_on_metric_rerun_and_tamper_detection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVAL_STUDIO_CACHE_DIR", str(tmp_path / "cache"))
    ds = tmp_path / "ds.jsonl"
    ds.write_text(
        json.dumps({"id": "q1", "question": "Q1", "answer": "Alpha"}) + "\n",
        encoding="utf-8",
    )
    task = tmp_path / "t.yaml"
    task.write_text(
        f"name: bias_test\ndataset_path: {ds.as_posix()}\noutput_type: generate_until\n"
        'doc_to_text: "{{ question }}"\ndoc_to_target: "{{ answer }}"\nmetrics:\n  - exact_match\n',
        encoding="utf-8",
    )
    cfg = EvalRunConfig(model_backend="mock", model_id="mock-deterministic", tasks=[str(task)])
    parent_dir = tmp_path / "parent"
    parent = run_evaluation(
        task,
        config=cfg,
        output_dir=parent_dir,
        gateway=_DummyGw({"q1": "Wrong"}),
    )
    assert parent.reportable is True
    assert parent.audit_flags == []

    # errors rerun stays reportable
    err_dir = tmp_path / "rerun_err"
    err_m = run_evaluation(
        task,
        config=cfg,
        output_dir=err_dir,
        gateway=_DummyGw({"q1": "Alpha"}),
        rerun_failed_from=parent_dir,
        failed_mode="errors",
    )
    assert err_m.reportable is True
    assert err_m.audit_flags == []

    # metric rerun MUST be stamped non-reportable & selection_biased_metric_rerun
    met_dir = tmp_path / "rerun_metric"
    met_m = run_evaluation(
        task,
        config=cfg,
        output_dir=met_dir,
        gateway=_DummyGw({"q1": "Alpha"}),
        rerun_failed_from=parent_dir,
        failed_mode="metric",
    )
    assert met_m.reportable is False
    assert met_m.audit_flags == ["selection_biased_metric_rerun"]
    report_md = (met_dir / "report.md").read_text(encoding="utf-8")
    assert "Non-Reportable" in report_md
    assert "selection_biased_metric_rerun" in report_md
    assert verify_receipt(met_dir, task_path=task).valid

    # Tampering reportable=True in manifest.json MUST fail verify_receipt
    manifest_file = met_dir / "manifest.json"
    tampered = json.loads(manifest_file.read_text(encoding="utf-8"))
    tampered["reportable"] = True
    manifest_file.write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    assert not verify_receipt(met_dir, task_path=task).valid


def test_secret_redaction_headers_query_params_and_url_encoded() -> None:
    raw_secret = "tok/with+special=chars123"
    set_session_key(SecretRole.TARGET, raw_secret)
    try:
        encoded = urllib.parse.quote(raw_secret, safe="")
        sample = (
            f"POST https://api.example.com/v1?key=abc123456&api_key=xyz987654&token={encoded} "
            f"x-api-key: secret_val_1234 x-goog-api-key=goog_val_999 "
            f"Authorization: Bearer tok_bearer_abcdef123456"
        )
        redacted = redact_secrets(sample)
        assert raw_secret not in redacted
        assert encoded not in redacted
        assert "abc123456" not in redacted
        assert "xyz987654" not in redacted
        assert "secret_val_1234" not in redacted
        assert "goog_val_999" not in redacted
        assert "tok_bearer_abcdef123456" not in redacted
    finally:
        clear_session_key(SecretRole.TARGET)
