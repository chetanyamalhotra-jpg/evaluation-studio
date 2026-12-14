"""Portable Eval Receipt manifest schema, SHA-256 digest, and reproduce command builder."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from eval_studio import __version__
from eval_studio.gateway.secrets import redact_secrets


class MetricSummary(BaseModel):
    """Aggregate score and uncertainty summary for a single metric."""

    value: float
    stderr: float | None = None
    n_samples: int = 0
    bootstrap_iters: int = 0
    unresolved: bool = False


class MetricDelta(BaseModel):
    """Numeric score delta for a single metric retained across re-scoring."""

    metric: str
    previous_value: float
    new_value: float
    delta: float


class MetricCoverageDiff(BaseModel):
    """Comparison of metric coverage between a source receipt and re-scored receipt."""

    retained: list[str] = Field(default_factory=list)
    added: list[str] = Field(default_factory=list)
    omitted: list[str] = Field(default_factory=list)
    deltas: list[MetricDelta] = Field(default_factory=list)
    warning: str | None = None


class ReceiptManifest(BaseModel):
    """Self-contained, tamper-evident Portable Eval Receipt manifest."""

    schema_version: str = "1.0.0"
    harness_version: str = __version__
    run_id: str
    created_at_utc: str
    backend: str
    model_id: str
    task_name: str
    task_sha256: str
    samples_sha256: str
    task_path: str | None = None
    source_paper_path: str | None = None
    source_paper_sha256: str | None = None
    dtype: str | None = None
    quantization: str | None = None
    batch_size: int = 1
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_cost_usd: float = 0.0
    reproduce_command: str = ""
    seeds: dict[str, int] = Field(default_factory=dict)
    redacted_config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    parent_run_id: str | None = None
    metric_diff: MetricCoverageDiff | None = None
    audit_flags: list[str] = Field(default_factory=list)
    reportable: bool = True
    critical_harm_count: int = 0
    critical_harm_rate: float = 0.0
    severity_weighted_score: float | None = None
    safety_gate_passed: bool = True
    max_critical_harm_failures: int = 0
    inter_judge_agreement: dict[str, Any] | None = None
    variance_decomposition: dict[str, Any] | None = None
    cluster_metadata: dict[str, Any] | None = None
    harness_config: dict[str, Any] | None = None
    manifest_sha256: str = ""


def compute_metric_coverage_diff(
    previous: Mapping[str, MetricSummary],
    current: Mapping[str, MetricSummary],
) -> MetricCoverageDiff:
    """Compare metric coverage and numeric scores between source and re-scored manifests."""
    prev_keys = set(previous)
    curr_keys = set(current)
    retained = sorted(prev_keys & curr_keys)
    added = sorted(curr_keys - prev_keys)
    omitted = sorted(prev_keys - curr_keys)
    deltas = [
        MetricDelta(
            metric=metric,
            previous_value=previous[metric].value,
            new_value=current[metric].value,
            delta=current[metric].value - previous[metric].value,
        )
        for metric in retained
    ]
    warning = (
        "Omitted source metrics (e.g. judge not supplied or metric removed): "
        + ", ".join(omitted)
        if omitted
        else None
    )
    return MetricCoverageDiff(
        retained=retained,
        added=added,
        omitted=omitted,
        deltas=deltas,
        warning=warning,
    )


def _quote_cli_arg(value: str) -> str:
    """Quote CLI arguments safely for both Windows and POSIX shells (shlex-compatible)."""
    if not value:
        return '""'
    if any(ch.isspace() or ch in '()&|<>^"\'' for ch in value):
        escaped = value.replace('"', '\\"')
        return f'"{escaped}"'
    return value


def build_reproduce_command(
    *,
    task_path: str,
    model_backend: str,
    output_dir: str,
    trust_remote_code: bool = False,
    plugins: list[str] | None = None,
    max_cost_usd: float | None = None,
    model_id: str | None = None,
    base_url: str | None = None,
    judge_model: str | None = None,
    judge_base_url: str | None = None,
    fallback_judge_model: str | None = None,
    concurrency: int | None = None,
    repeats: int | None = None,
    reasoning_effort: str | None = None,
    enable_thinking: bool = False,
    think_end_token: str | None = None,
    filters: Sequence[str] | None = None,
) -> str:
    """Build a copy-pasteable, secret-redacted, space-safe CLI command to reproduce a run."""
    parts = [
        "eval-studio",
        "run",
        "--task",
        _quote_cli_arg(task_path),
        "--model",
        _quote_cli_arg(model_backend),
    ]
    if model_id:
        parts.extend(["--model-id", _quote_cli_arg(model_id)])
    if base_url:
        parts.extend(["--base-url", _quote_cli_arg(base_url)])
    if judge_model:
        parts.extend(["--judge-model", _quote_cli_arg(judge_model)])
    if judge_base_url:
        parts.extend(["--judge-base-url", _quote_cli_arg(judge_base_url)])
    if fallback_judge_model:
        parts.extend(["--fallback-judge-model", _quote_cli_arg(fallback_judge_model)])
    parts.extend(["--output", _quote_cli_arg(output_dir)])
    if concurrency is not None:
        parts.extend(["--concurrency", str(concurrency)])
    if max_cost_usd is not None:
        parts.extend(["--max-cost-usd", str(max_cost_usd)])
    if repeats is not None:
        parts.extend(["--repeats", str(repeats)])
    if reasoning_effort:
        parts.extend(["--reasoning-effort", _quote_cli_arg(reasoning_effort)])
    if enable_thinking:
        parts.append("--enable-thinking")
        if think_end_token:
            parts.extend(["--think-end-token", _quote_cli_arg(think_end_token)])
    if filters:
        for flt in filters:
            if flt:
                parts.extend(["--filter", _quote_cli_arg(flt)])
    if plugins:
        for plugin in plugins:
            parts.extend(["--plugins", _quote_cli_arg(plugin)])
    if trust_remote_code:
        parts.append("--trust-remote-code")
    return redact_secrets(" ".join(parts))


def compute_manifest_digest(manifest: ReceiptManifest) -> str:
    """Compute canonical SHA-256 digest over manifest fields excluding manifest_sha256."""
    exclude: set[str] = {"manifest_sha256"}
    if manifest.parent_run_id is None:
        exclude.add("parent_run_id")
    if manifest.metric_diff is None:
        exclude.add("metric_diff")
    if not manifest.audit_flags:
        exclude.add("audit_flags")
    if manifest.reportable:
        exclude.add("reportable")
    if (
        manifest.critical_harm_count == 0
        and manifest.critical_harm_rate == 0.0
        and manifest.max_critical_harm_failures == 0
        and manifest.safety_gate_passed
        and manifest.severity_weighted_score is None
    ):
        exclude.update(
            {
                "critical_harm_count",
                "critical_harm_rate",
                "max_critical_harm_failures",
                "safety_gate_passed",
            }
        )
    if manifest.severity_weighted_score is None:
        exclude.add("severity_weighted_score")
    if manifest.inter_judge_agreement is None:
        exclude.add("inter_judge_agreement")
    if manifest.variance_decomposition is None:
        exclude.add("variance_decomposition")
    if manifest.cluster_metadata is None:
        exclude.add("cluster_metadata")
    if manifest.harness_config is None:
        exclude.add("harness_config")
    canonical = manifest.model_dump_json(exclude=exclude)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
