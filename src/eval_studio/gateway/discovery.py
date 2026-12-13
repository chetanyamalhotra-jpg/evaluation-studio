"""Concurrent local OpenAI-compatible & Ollama endpoint discovery ($0.00 cost)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class DiscoveredLocalModel:
    """Single model discovered on a local inference server."""

    id: str
    label: str
    provider: str
    base_url: str
    input_usd_per_1m: float = 0.0
    output_usd_per_1m: float = 0.0


@dataclass(frozen=True)
class DiscoveredLocalEndpoint:
    """Probe result for a local inference server."""

    provider: str
    name: str
    base_url: str
    reachable: bool
    models: list[DiscoveredLocalModel]
    latency_ms: float | None = None


_LOCAL_TARGETS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    (
        "ollama",
        "Ollama (Local)",
        "http://127.0.0.1:11434/v1",
        ("http://127.0.0.1:11434/api/tags", "http://127.0.0.1:11434/v1/models"),
    ),
    (
        "lmstudio",
        "LM Studio (Local)",
        "http://127.0.0.1:1234/v1",
        ("http://127.0.0.1:1234/v1/models",),
    ),
    (
        "vllm",
        "vLLM (Local)",
        "http://127.0.0.1:8000/v1",
        ("http://127.0.0.1:8000/v1/models",),
    ),
    (
        "llamacpp",
        "llama.cpp Server (Local)",
        "http://127.0.0.1:8080/v1",
        ("http://127.0.0.1:8080/v1/models",),
    ),
)


def _extract_model_ids(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        return []
    out: list[str] = []
    # Ollama /api/tags -> {"models": [{"name": "llama3.1:8b"}]}
    ollama_models = payload.get("models")
    if isinstance(ollama_models, list):
        for item in ollama_models:
            if isinstance(item, dict):
                mid = str(item.get("name") or item.get("model") or "").strip()
                if mid and mid not in out:
                    out.append(mid)
    # OpenAI /v1/models -> {"data": [{"id": "..."}]}
    openai_data = payload.get("data")
    if isinstance(openai_data, list):
        for item in openai_data:
            if isinstance(item, dict):
                mid = str(item.get("id") or "").strip()
                if mid and mid not in out:
                    out.append(mid)
    return out


async def _probe_one(
    client: httpx.AsyncClient,
    provider: str,
    name: str,
    base_url: str,
    probe_urls: tuple[str, ...],
) -> DiscoveredLocalEndpoint:
    import time

    for url in probe_urls:
        start = time.perf_counter()
        try:
            resp = await client.get(url)
            if resp.status_code < 400:
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                ids = _extract_model_ids(resp.json())
                models = [
                    DiscoveredLocalModel(
                        id=mid,
                        label=f"{mid} ({provider})",
                        provider=provider,
                        base_url=base_url,
                        input_usd_per_1m=0.0,
                        output_usd_per_1m=0.0,
                    )
                    for mid in ids
                ]
                return DiscoveredLocalEndpoint(
                    provider=provider,
                    name=name,
                    base_url=base_url,
                    reachable=True,
                    models=models,
                    latency_ms=latency_ms,
                )
        except Exception:
            continue
    return DiscoveredLocalEndpoint(
        provider=provider,
        name=name,
        base_url=base_url,
        reachable=False,
        models=[],
        latency_ms=None,
    )


async def adiscover_local_endpoints(
    *,
    timeout_seconds: float = 0.8,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[DiscoveredLocalEndpoint]:
    """Probe local Ollama, LM Studio, vLLM, and llama.cpp servers concurrently."""
    capped_timeout = min(1.0, max(0.05, float(timeout_seconds)))
    client_kwargs: dict[str, Any] = {"timeout": capped_timeout}
    if transport is not None:
        client_kwargs["transport"] = transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        results = await asyncio.gather(
            *(
                _probe_one(client, provider, name, base_url, probe_urls)
                for provider, name, base_url, probe_urls in _LOCAL_TARGETS
            )
        )
    return list(results)


def discover_local_endpoints(
    *,
    timeout_seconds: float = 0.8,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[DiscoveredLocalEndpoint]:
    """Synchronous wrapper for concurrent local endpoint discovery."""
    from eval_studio.gateway.http import _run_coro_sync

    result: list[DiscoveredLocalEndpoint] = _run_coro_sync(
        adiscover_local_endpoints(timeout_seconds=timeout_seconds, transport=transport)
    )
    return result
