"""Strict Pydantic v2 request/response schemas for the Evaluation Studio API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from eval_studio.core.schema import OutputType, TrustTier
from eval_studio.gateway.secrets import SecretRole

# ---------------------------------------------------------------------------
# Health & Error
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    """Standard redacted error payload."""

    detail: str


class HealthResponse(BaseModel):
    """Readiness and optional-dependency probe response."""

    status: Literal["ok"] = "ok"
    version: str
    pdf_available: bool
    static_ready: bool


# ---------------------------------------------------------------------------
# BYOK (/api/byok/*)
# ---------------------------------------------------------------------------

KeySource = Literal["session", "env", "keyring", "dotenv", "unset"]
KeyStorage = Literal["session", "keyring"]


class ModelPreset(BaseModel):
    """Preset model metadata and reference token pricing."""

    id: str
    label: str
    supports_thinking: bool = False
    input_usd_per_1m: float = 0.0
    output_usd_per_1m: float = 0.0


class ProviderPreset(BaseModel):
    """BYOK provider connection preset."""

    id: str
    name: str
    default_base_url: str
    env_var: str | None = None
    auth_header: str
    models: list[ModelPreset]


class ByokPresetsResponse(BaseModel):
    """Catalog of supported BYOK provider presets."""

    presets: list[ProviderPreset]


class RoleKeyStatus(BaseModel):
    """Masked credential status for a single SecretRole."""

    role: str
    configured: bool
    source: KeySource
    masked_hint: str | None = None
    env_var: str | None = None


class CacheStats(BaseModel):
    """Summary of the local SQLite + WAL response cache."""

    exists: bool
    db_bytes: int
    wal_entries: int


class ByokStatusResponse(BaseModel):
    """Credential status across all roles plus local cache telemetry."""

    roles: list[RoleKeyStatus]
    cache_dir: str
    cache_stats: CacheStats


class SaveKeyRequest(BaseModel):
    """Request to persist a credential in session memory or OS keyring."""

    model_config = ConfigDict(extra="forbid")

    role: SecretRole
    api_key: str = Field(min_length=1)
    storage: KeyStorage = "session"


class KeyActionResponse(BaseModel):
    """Masked key status returned after saving or deleting a key (never echoes secret)."""

    role: str
    configured: bool
    source: KeySource
    masked_hint: str | None = None


class TestConnectionRequest(BaseModel):
    """Request to ping a mock or HTTP BYOK gateway."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["mock", "http-byok"]
    provider: str | None = None
    model_id: str = Field(min_length=1)
    base_url: str | None = None
    role: SecretRole = SecretRole.TARGET


class TestConnectionResponse(BaseModel):
    """Result of a BYOK connection health check."""

    ok: bool
    latency_ms: float
    model_id: str
    reply_preview: str
    error: str | None = None


# ---------------------------------------------------------------------------
# BYOT (/api/byot/*)
# ---------------------------------------------------------------------------

TaskSource = Literal["builtin", "user", "paper"]


class ByotTaskSummary(BaseModel):
    """Summary metadata for a discovered TaskSpec YAML."""

    id: str
    name: str
    path: str
    source: TaskSource
    trust_tier: TrustTier
    output_type: OutputType
    metrics: list[str]
    description: str = ""
    num_samples: int | None = None


class ByotTaskListResponse(BaseModel):
    """List of built-in, user, and compiled paper tasks."""

    tasks: list[ByotTaskSummary]


class ByotTaskDetailResponse(BaseModel):
    """Full YAML, parsed spec, and preview rows for a single task."""

    path: str
    yaml_text: str
    spec: dict[str, Any]
    sample_rows: list[dict[str, Any]]


class DatasetUploadResponse(BaseModel):
    """Summary of an uploaded CSV/JSONL/JSON/Parquet dataset."""

    dataset_path: str
    columns: list[str]
    preview_rows: list[dict[str, Any]]
    total_rows: int


class ByotSaveRequest(BaseModel):
    """Request to validate and save a Tier 1/2 task YAML under tasks_dir."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    yaml_text: str = Field(min_length=1)


class ByotSaveResponse(BaseModel):
    """Confirmation of a saved task YAML."""

    path: str
    task_name: str


class ByotValidateRequest(BaseModel):
    """Request to validate a TaskSpec YAML and render sample #0 preview."""

    model_config = ConfigDict(extra="forbid")

    yaml_text: str
    base_dir: str | None = None
    apply_chat_template: bool = False
    add_bos_token: bool | None = None
    enable_thinking: bool = False


class ByotValidateResponse(BaseModel):
    """Structured task validation outcome with live sandboxed preview."""

    valid: bool
    task_name: str
    errors: list[str]
    warnings: list[str]
    secret_scan_clean: bool
    preview_prompt: str | None = None
    preview_target: str | None = None


class ByotRegistriesResponse(BaseModel):
    """Available filter, metric, and aggregation plugin names."""

    filters: list[str]
    metrics: list[str]
    aggregations: list[str]


class CalibrationRow(BaseModel):
    """Single judge vs. human label pair for Cohen's kappa calibration."""

    model_config = ConfigDict(extra="ignore")

    judge_label: str | int | float | bool
    human_label: str | int | float | bool


class CalibrateRequest(BaseModel):
    """JSON payload for judge-vs-human alignment calibration."""

    model_config = ConfigDict(extra="forbid")

    jsonl_text: str | None = None
    rows: list[CalibrationRow] | None = None
    threshold: float = Field(default=0.40, ge=-1.0, le=1.0)
    observed_pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    positive_label: str | int | None = None
    multi_rater_matrix: list[list[str | int | float | None]] | None = None


class CalibrateResponse(BaseModel):
    """Calibration report with kappa, Gwet's AC1, Krippendorff's alpha, TPR/TNR & Rogan-Gladen."""

    n_samples: int
    cohens_kappa: float
    raw_agreement: float
    passed_threshold: bool
    threshold: float
    status: Literal["ALIGNED", "UNALIGNED"]
    gwets_ac1: float = 0.0
    krippendorffs_alpha: float | None = None
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    sensitivity: float | None = None
    sensitivity_ci: list[float] | None = None
    specificity: float | None = None
    specificity_ci: list[float] | None = None
    rogan_gladen_accuracy: float | None = None
    rogan_gladen_ci: list[float] | None = None
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# BYOP (/api/byop/*)
# ---------------------------------------------------------------------------


class PaperSampleSummary(BaseModel):
    """Sample scientific paper shipped in examples/papers/."""

    name: str
    path: str


class CompiledPaperSummary(BaseModel):
    """Compiled & SHA-256 locked paper suite metadata."""

    name: str
    path: str
    suite_sha256: str
    source_sha256: str
    item_count: int


class ByopPapersResponse(BaseModel):
    """Available sample papers and compiled paper suites."""

    samples: list[PaperSampleSummary]
    compiled_suites: list[CompiledPaperSummary]


class ByopUploadResponse(BaseModel):
    """Parsed upload metadata for a Markdown, text, or PDF paper."""

    paper_path: str
    filename: str
    sha256: str
    char_count: int
    page_count: int
    preview_text: str


class PaperTableSchema(BaseModel):
    """Structured table extracted from a Markdown, PDF, or remote paper."""

    table_id: str
    caption: str = ""
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    page: int = 1
    markdown: str = ""


class ByopFetchRequest(BaseModel):
    """Request to safely fetch a paper by arXiv, PMID, or PMCID identifier."""

    model_config = ConfigDict(extra="forbid")

    identifier: str = Field(min_length=1)


class ByopFetchResponse(BaseModel):
    """Normalized metadata, saved workspace path, and tables from a fetched paper."""

    paper_id: str
    source: str
    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    venue: str = ""
    doi: str = ""
    saved_path: str
    tables: list[PaperTableSchema] = Field(default_factory=list)
    full_text_available: bool = True
    abstract_only: bool = False
    warnings: list[str] = Field(default_factory=list)


class ByopCompileRequest(BaseModel):
    """Request to run Stage 1 extraction + Stage 2 verification on a paper."""

    model_config = ConfigDict(extra="forbid")

    paper_path: str = Field(min_length=1)
    suite_name: str = Field(min_length=1)
    mode: Literal["heuristic", "mock", "http-byok"] = "heuristic"
    extraction_mode: Literal["mode_a", "mode_b"] = "mode_a"
    extractor_model: str | None = None
    extractor_base_url: str | None = None
    verifier_model: str | None = None
    verifier_base_url: str | None = None
    provider: str | None = None


class ByopRejectedItem(BaseModel):
    """Item rejected by Stage 2 answerability verification with reasons."""

    item: dict[str, Any]
    reasons: list[str]


class ByopCompileResponse(BaseModel):
    """Stage 1 + Stage 2 BYOP compilation inspection payload."""

    source_path: str
    source_sha256: str
    suite_name: str
    extractor_model: str
    verifier_model: str
    extraction_mode: str = "mode_a"
    tables_count: int = 0
    tables: list[PaperTableSchema] = Field(default_factory=list)
    category_counts: dict[str, int] = Field(default_factory=dict)
    cluster_id: str | None = None
    approved_items: list[dict[str, Any]]
    rejected_items: list[ByopRejectedItem]


class ByopLockRequest(BaseModel):
    """Request to re-verify, SHA-256 lock, and export approved BYOP items."""

    model_config = ConfigDict(extra="forbid")

    paper_path: str = Field(min_length=1)
    suite_name: str = Field(min_length=1)
    extractor_model: str = "mock-extractor"
    verifier_model: str = "mock-verifier"
    items: list[dict[str, Any]] = Field(min_length=1)
    output_filename: str | None = None


class ByopLockResponse(BaseModel):
    """Result of SHA-256 locking and YAML/manifest export for a BYOP suite."""

    yaml_path: str
    manifest_path: str
    suite_sha256: str
    source_sha256: str
    item_count: int
    yaml_text: str


# ---------------------------------------------------------------------------
# Runs & SSE (/api/runs/*)
# ---------------------------------------------------------------------------

RunStatusLiteral = Literal["queued", "running", "completed", "budget_exceeded", "failed"]


class PricingOverride(BaseModel):
    """Optional USD per 1M token pricing override for pre-flight cost estimation."""

    input_usd_per_1m: float | None = Field(default=None, ge=0.0)
    output_usd_per_1m: float | None = Field(default=None, ge=0.0)
    judge_input_usd_per_1m: float | None = Field(default=None, ge=0.0)
    judge_output_usd_per_1m: float | None = Field(default=None, ge=0.0)


class JudgeJuryMemberSpec(BaseModel):
    """Single judge specification inside a 2-3 member MultiJudgeJury."""

    model_config = ConfigDict(extra="ignore")

    model_id: str = Field(min_length=1)
    base_url: str | None = None


class RunLaunchRequest(BaseModel):
    """Request to estimate or launch an evaluation run."""

    model_config = ConfigDict(extra="ignore")

    task_path: str = Field(min_length=1)
    model_backend: str = "mock"
    model_id: str = "mock-deterministic"
    base_url: str | None = None
    judge_model: str | None = None
    judge_base_url: str | None = None
    fallback_judge_model: str | None = None
    judge_jury: list[JudgeJuryMemberSpec] = Field(default_factory=list, max_length=3)
    jury_aggregation: Literal["majority", "mean"] = "majority"
    limit: int | None = Field(default=None, ge=1)
    repeats: int = Field(default=1, ge=1, le=32)
    concurrency: int = Field(default=1, ge=1, le=64)
    olmes_enabled: bool = False
    enable_thinking: bool = False
    think_end_token: str | None = None
    apply_chat_template: bool = False
    add_bos_token: bool | None = None
    bootstrap_iters: int = Field(default=1000, ge=0, le=20000)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    trust_remote_code: bool = False
    filters: list[str] = Field(default_factory=list)
    reasoning_effort: str | None = None
    resume_from: str | None = None
    rerun_failed_from: str | None = None
    failed_mode: Literal["errors", "metric"] = "errors"
    continue_on_error: bool = False
    pricing_override: PricingOverride | None = None


class CostEstimateResponse(BaseModel):
    """Pre-flight USD cost and token breakdown without invoking inference."""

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
    exceeds_max_cost: bool
    judge_breakdown: list[dict[str, Any]] = Field(default_factory=list)


class RunLaunchResponse(BaseModel):
    """Initial response when an evaluation run is queued/started."""

    run_id: str
    status: RunStatusLiteral
    output_dir: str


class RunStatusResponse(BaseModel):
    """Current status, progress counters, spend, and manifest of a run."""

    run_id: str
    status: RunStatusLiteral
    total_samples: int
    completed_samples: int
    spent_usd: float
    max_cost_usd: float | None = None
    receipt_dir: str | None = None
    manifest: dict[str, Any] | None = None
    error: str | None = None
    receipt_ids: list[str] = Field(default_factory=list)
    ablation_group_id: str | None = None


class RunHistoryItem(BaseModel):
    """Persisted run summary surfaced from SQLite RunStateStore and active memory."""

    run_id: str
    output_dir: str
    task_path: str
    status: str
    total_samples: int
    completed_samples: int
    spent_usd: float
    max_cost_usd: float | None = None
    parent_run_id: str | None = None
    error: str | None = None
    created_at_utc: str
    updated_at_utc: str
    resumable: bool = False


class RunsListResponse(BaseModel):
    """List of active and persisted evaluation runs."""

    runs: list[RunHistoryItem]


class RerunFailedRequest(BaseModel):
    """Request to re-run only failed items from an existing receipt."""

    model_config = ConfigDict(extra="ignore")

    failed_mode: Literal["errors", "metric"] = "errors"
    concurrency: int = Field(default=1, ge=1, le=64)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    model_backend: str | None = None
    model_id: str | None = None
    base_url: str | None = None
    judge_model: str | None = None
    judge_base_url: str | None = None
    fallback_judge_model: str | None = None
    enable_thinking: bool | None = None
    think_end_token: str | None = None


# ---------------------------------------------------------------------------
# Quick Compare Scratchpad (/api/runs/quick-compare*)
# ---------------------------------------------------------------------------


class QuickComparePromptItem(BaseModel):
    """Single ad-hoc prompt row for Quick Compare."""

    model_config = ConfigDict(extra="ignore")

    sample_id: str | None = None
    prompt: str = Field(min_length=1)
    reference_answer: str | None = None


class QuickCompareTargetSpec(BaseModel):
    """Target model/endpoint specification for Quick Compare."""

    model_config = ConfigDict(extra="ignore")

    label: str | None = None
    model_backend: str = "mock"
    model_id: str = Field(min_length=1)
    base_url: str | None = None
    provider: str | None = None
    enable_thinking: bool = False
    think_end_token: str | None = "</think>"
    pricing_override: PricingOverride | None = None

    @model_validator(mode="after")
    def _validate_thinking_delimiter(self) -> QuickCompareTargetSpec:
        if self.enable_thinking and not (
            self.think_end_token and self.think_end_token.strip()
        ):
            raise ValueError(
                "enable_thinking=True requires a non-empty think_end_token delimiter."
            )
        return self


class QuickCompareRequest(BaseModel):
    """Request to estimate or launch an ad-hoc Quick Compare scratchpad run."""

    model_config = ConfigDict(extra="ignore")

    prompts: list[QuickComparePromptItem] = Field(min_length=1, max_length=10)
    targets: list[QuickCompareTargetSpec] = Field(min_length=2, max_length=3)
    filters: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=lambda: ["exact_match"])
    judge_model: str | None = None
    judge_base_url: str | None = None
    fallback_judge_model: str | None = None
    judge_jury: list[JudgeJuryMemberSpec] = Field(default_factory=list, max_length=3)
    jury_aggregation: Literal["majority", "mean"] = "majority"
    max_cost_usd: float | None = Field(default=1.0, ge=0.0)
    concurrency: int = Field(default=1, ge=1, le=16)


class QuickCompareTargetEstimate(BaseModel):
    """Per-target pre-flight token and USD estimate."""

    target_index: int
    model_id: str
    backend: str
    prompt_tokens: int
    completion_tokens: int
    estimated_usd: float


class QuickCompareEstimateResponse(BaseModel):
    """Pre-flight cost estimate across all Quick Compare targets and optional judge."""

    n_prompts: int
    n_targets: int
    per_target: list[QuickCompareTargetEstimate]
    target_usd: float
    judge_usd: float
    total_usd: float
    exceeds_max_cost: bool
    judge_breakdown: list[dict[str, Any]] = Field(default_factory=list)


class QuickCompareLaunchResponse(BaseModel):
    """Initial response when Quick Compare is started."""

    compare_id: str
    status: RunStatusLiteral
    n_prompts: int
    n_targets: int


class QuickCompareCellResult(BaseModel):
    """Single `(sample_id, target_index)` output cell in Quick Compare."""

    sample_id: str
    target_index: int
    model_id: str
    backend: str
    response_text: str
    filtered_text: str
    reasoning_trace: str | None = None
    thinking_truncated: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    metrics: dict[str, float] = Field(default_factory=dict)
    error: str | None = None


class QuickCompareStatusResponse(BaseModel):
    """Snapshot of a Quick Compare session, cells, and saved receipts."""

    compare_id: str
    status: RunStatusLiteral
    prompts: list[QuickComparePromptItem]
    targets: list[QuickCompareTargetSpec]
    cells: list[QuickCompareCellResult]
    spent_usd: float
    max_cost_usd: float | None = None
    saved_receipt_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class QuickCompareSaveReceiptsResponse(BaseModel):
    """Verified receipts saved from a Quick Compare run."""

    compare_id: str
    receipt_ids: list[str]
    verified: list[bool]


class QuickCompareSaveTaskRequest(BaseModel):
    """Request to export Quick Compare prompts as a Tier 1 BYOT task."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1)
    task_name: str | None = None
    filters: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=lambda: ["exact_match"])


class QuickCompareSaveTaskResponse(BaseModel):
    """Saved Tier 1 dataset and task YAML paths from Quick Compare."""

    task_path: str
    dataset_path: str
    task_name: str


# ---------------------------------------------------------------------------
# Receipts & Analytics (/api/receipts/*)
# ---------------------------------------------------------------------------


class ReceiptListItem(BaseModel):
    """Summary entry for a discovered Portable Eval Receipt."""

    run_id: str
    dir_name: str
    path: str
    created_at_utc: str
    backend: str
    model_id: str
    task_name: str
    total_cost_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int
    metrics: dict[str, dict[str, Any]]
    task_sha256: str
    manifest_sha256: str
    source_paper_path: str | None = None
    source_paper_sha256: str | None = None
    audit_flags: list[str] = Field(default_factory=list)
    reportable: bool = True
    safety_gate_passed: bool = True
    critical_harm_count: int = 0
    verified: bool | None = None


class ReceiptsListResponse(BaseModel):
    """List of all discovered Portable Eval Receipts."""

    receipts: list[ReceiptListItem]


class ReceiptDetailResponse(BaseModel):
    """Full manifest, rendered Markdown report, and sample count."""

    manifest: dict[str, Any]
    report_md: str
    total_samples: int


class ReceiptSamplesResponse(BaseModel):
    """Paginated & searchable sample-level records from samples.jsonl."""

    total: int
    offset: int
    limit: int
    samples: list[dict[str, Any]]
    triage_by_sample: dict[str, SampleTriageItem] = Field(default_factory=dict)
    tag_counts: dict[str, int] = Field(default_factory=dict)
    reviews_by_sample: dict[str, ClinicianReviewItem] = Field(default_factory=dict)


class ClinicianReviewItem(BaseModel):
    """Persistent clinician verdict & note for a single sample."""

    receipt_id: str
    sample_id: str
    human_verdict: Literal["pass", "fail", "critical_harm"]
    human_note: str = ""
    graded_at: str


class SampleTriageItem(BaseModel):
    """Persistent triage tags and reviewer note for a single sample."""

    receipt_id: str
    sample_id: str
    tags: list[str] = Field(default_factory=list)
    note: str = ""
    updated_at_utc: str


class SampleTriageRequest(BaseModel):
    """Request to upsert or clear failure tags and note for a sample."""

    model_config = ConfigDict(extra="forbid")

    tags: list[str] = Field(default_factory=list)
    note: str = ""


class SampleTriageResponse(BaseModel):
    """Result of updating a sample's triage annotation."""

    receipt_id: str
    sample_id: str
    triage: SampleTriageItem | None = None
    tag_counts: dict[str, int] = Field(default_factory=dict)


class TriageSummaryResponse(BaseModel):
    """Per-filter and per-tag counts for a receipt."""

    receipt_id: str
    filter_counts: dict[str, int]
    tag_counts: dict[str, int]
    latency_threshold_ms: float | None = None


class SliceExportRequest(BaseModel):
    """Request to export a triage-filtered receipt slice as a Tier 1 BYOT task pack."""

    model_config = ConfigDict(extra="forbid")

    slug: str = Field(min_length=1)
    triage_filter: str = "all"
    tag: str | None = None
    q: str | None = None
    status: Literal["all", "passed", "failed", "truncated"] = "all"
    sample_ids: list[str] | None = None


class CompareSliceExportRequest(BaseModel):
    """Request to export a pairwise comparison disagreement slice as a Tier 1 BYOT task."""

    model_config = ConfigDict(extra="forbid")

    baseline_id: str = Field(min_length=1)
    challenger_id: str = Field(min_length=1)
    slug: str = Field(min_length=1)
    metric: str | None = None
    pairwise_filter: Literal[
        "all", "model_a_won", "model_b_won", "both_failed", "disagreements"
    ] = "disagreements"
    tag: str | None = None


class SliceExportResponse(BaseModel):
    """Result of exporting a triage slice as a runnable Tier 1 BYOT pack."""

    task_name: str
    task_path: str
    dataset_path: str
    num_samples: int
    output_type: str
    metrics: list[str]


class ExportDeliverableRequest(BaseModel):
    """Request payload for tables, standalone HTML report, or OSF ZIP bundle."""

    model_config = ConfigDict(extra="forbid")

    receipt_ids: list[str] = Field(min_length=1)
    baseline_id: str | None = None
    metrics: list[str] | None = None
    include_unreportable: bool = False
    cluster_by: str | None = None
    bootstrap_mode: Literal["auto", "iid", "cluster"] = "auto"


class ExportTablesResponse(BaseModel):
    """Rendered Markdown and booktabs LaTeX comparison tables."""

    markdown: str
    latex: str
    warnings: list[str] = Field(default_factory=list)
    included_receipt_ids: list[str] = Field(default_factory=list)
    excluded_unreportable_ids: list[str] = Field(default_factory=list)
    primary_metric: str


class VerifyReceiptResponse(BaseModel):
    """Outcome of cryptographic verify-receipt integrity audit."""

    valid: bool
    errors: list[str]


class MetricDeltaResponse(BaseModel):
    """Numeric score delta for a single metric retained across re-scoring."""

    metric: str
    previous_value: float
    new_value: float
    delta: float


class MetricCoverageDiffResponse(BaseModel):
    """Comparison of metric coverage between source receipt and re-scored receipt."""

    retained: list[str] = Field(default_factory=list)
    added: list[str] = Field(default_factory=list)
    omitted: list[str] = Field(default_factory=list)
    deltas: list[MetricDeltaResponse] = Field(default_factory=list)
    warning: str | None = None


class RescoreRequest(BaseModel):
    """Request to re-score an existing receipt 100% offline (or with an LLM judge)."""

    model_config = ConfigDict(extra="ignore")

    judge_model: str | None = None
    judge_base_url: str | None = None
    fallback_judge_model: str | None = None
    filter_ensembles: list[dict[str, Any]] | None = None
    filters: list[str] | None = None
    metrics: list[str] | None = None
    output_name: str | None = None


class RescoreResponse(BaseModel):
    """Result of an offline receipt re-scoring run."""

    receipt_id: str
    path: str
    manifest: dict[str, Any]
    metric_diff: MetricCoverageDiffResponse | None = None


class NoiseFloorRequest(BaseModel):
    """Request to compute infrastructure noise floor between two receipts."""

    model_config = ConfigDict(extra="forbid")

    baseline_id: str = Field(min_length=1)
    perturbed_id: str = Field(min_length=1)
    perturbation: str = "restart"


class NoiseFloorResponse(BaseModel):
    """Measured item-level decision flip rate across runs."""

    n_decisions: int
    n_flips: int
    flip_rate: float
    perturbation: str


class CompareRequest(BaseModel):
    """Request to compare two or more receipts with statistical significance tests."""

    model_config = ConfigDict(extra="forbid")

    receipt_ids: list[str] = Field(min_length=1)
    baseline_id: str | None = None
    bootstrap_iters: int = Field(default=1000, ge=1, le=20000)
    cluster_by: str | None = None
    bootstrap_mode: Literal["auto", "iid", "cluster"] = "auto"


class CompareMetricEntry(BaseModel):
    """Metric value with 95% confidence interval and unresolved flag."""

    value: float
    stderr: float | None = None
    ci_low: float
    ci_high: float
    n_samples: int
    unresolved: bool


class VarianceDecompositionSummary(BaseModel):
    """Within-item vs. between-item repeat variance summary."""

    within_item_variance: float
    between_item_variance: float
    total_variance: float
    icc: float
    n_items: int
    mean_repeats: float


class InterJudgeAgreementSummary(BaseModel):
    """Multi-judge jury inter-rater agreement and escalation summary."""

    n_judges: int
    judge_models: list[str] = Field(default_factory=list)
    n_samples: int
    escalation_count: int
    gwets_ac1: float | None = None
    krippendorffs_alpha: float | None = None


class CompareRunSummary(BaseModel):
    """Per-run summary metrics, cost, tokens, safety gate, and latency."""

    receipt_id: str
    run_id: str
    dir_name: str
    model_id: str
    backend: str
    task_name: str
    total_cost_usd: float
    total_prompt_tokens: int
    total_completion_tokens: int
    mean_latency_ms: float | None = None
    source_paper_path: str | None = None
    audit_flags: list[str] = Field(default_factory=list)
    reportable: bool = True
    safety_gate_passed: bool = True
    critical_harm_count: int = 0
    critical_harm_rate: float = 0.0
    severity_weighted_score: float | None = None
    inter_judge_agreement: InterJudgeAgreementSummary | None = None
    variance_decomposition: VarianceDecompositionSummary | None = None
    n_clusters: int | None = None
    cluster_by: str | None = None
    clinician_calibration: ReceiptCalibrationResponse | None = None
    metrics: dict[str, CompareMetricEntry]


class PairedBootstrapSummary(BaseModel):
    """Paired bootstrap delta, 95% CI, and p-value."""

    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool
    stderr: float = 0.0
    iters_executed: int = 0
    seed: int = 1234


class McNemarSummary(BaseModel):
    """Paired binary McNemar significance test summary."""

    n_items: int
    n_01: int
    n_10: int
    statistic: float
    p_value: float
    exact: bool
    delta: float


class ItemDiff(BaseModel):
    """Head-to-head item-level score and output diff between baseline and challenger."""

    sample_id: str
    input_text: str
    target: str | int | list[str]
    baseline_score: float
    challenger_score: float
    baseline_output: str
    challenger_output: str


class PairwiseComparison(BaseModel):
    """Pairwise statistical comparison between a baseline and challenger receipt."""

    baseline_id: str
    challenger_id: str
    metric: str
    paired_bootstrap: PairedBootstrapSummary
    mcnemar: McNemarSummary | None = None
    noise_floor: NoiseFloorResponse | None = None
    p_value_raw: float | None = None
    p_adj_bh: float | None = None
    p_adj_holm: float | None = None
    multiplicity_flipped: bool = False
    bootstrap_mode: Literal["iid", "cluster"] = "iid"
    n_clusters: int | None = None
    cluster_by: str | None = None
    unresolved: bool
    item_diffs: list[ItemDiff]


class CategoryBreakdownEntry(BaseModel):
    """Category or paper-level score breakdown across compared runs."""

    group: str
    category: str
    scores: dict[str, float]
    counts: dict[str, int] = Field(default_factory=dict)


class ParetoPointSchema(BaseModel):
    """Single receipt plotted on a cost or latency Pareto frontier."""

    receipt_id: str
    run_id: str
    model_id: str
    score: float
    x_value: float
    x_kind: Literal["cost_usd", "median_latency_ms"]
    pareto_optimal: bool
    dominated_by: list[str] = Field(default_factory=list)
    reportable: bool = True
    safety_gate_passed: bool = True


class ParetoFrontierSchema(BaseModel):
    """Cost and latency Pareto frontiers for compared receipts."""

    metric: str
    cost_frontier: list[ParetoPointSchema] = Field(default_factory=list)
    latency_frontier: list[ParetoPointSchema] = Field(default_factory=list)


class SubgroupCellSchema(BaseModel):
    """Single (receipt, category) cell in the Subgroup Heatmap."""

    category: str
    n: int
    score: float
    ci_low: float
    ci_high: float
    delta_vs_baseline: float | None = None
    critical_harm_count: int = 0


class SubgroupRowSchema(BaseModel):
    """Per-receipt row across subgroup categories."""

    receipt_id: str
    run_id: str
    model_id: str
    is_baseline: bool = False
    cells: dict[str, SubgroupCellSchema] = Field(default_factory=dict)


class SubgroupMatrixSchema(BaseModel):
    """Model x Category subgroup breakdown matrix."""

    metric: str
    detected_field: str | None = None
    categories: list[str] = Field(default_factory=list)
    baseline_id: str | None = None
    rows: list[SubgroupRowSchema] = Field(default_factory=list)


class DiffHunkLineSchema(BaseModel):
    """Single line inside a prompt/rubric unified diff."""

    kind: Literal["context", "added", "removed"]
    text: str


class FieldDiffSchema(BaseModel):
    """Diff result for one prompt or rubric field."""

    field: str
    changed: bool
    hash_only_changed: bool = False
    baseline_hash: str | None = None
    candidate_hash: str | None = None
    lines: list[DiffHunkLineSchema] = Field(default_factory=list)


class PromptRubricDiffSchema(BaseModel):
    """Prompt, system prompt, and judge rubric diffs between baseline and candidate."""

    baseline_id: str
    candidate_id: str
    has_changes: bool
    fields: list[FieldDiffSchema] = Field(default_factory=list)


class CompareResponse(BaseModel):
    """Full multi-run statistical comparison payload."""

    runs: list[CompareRunSummary]
    pairwise: list[PairwiseComparison]
    category_breakdown: list[CategoryBreakdownEntry]
    pareto_frontier: ParetoFrontierSchema | None = None
    subgroup_matrix: SubgroupMatrixSchema | None = None
    prompt_rubric_diffs: list[PromptRubricDiffSchema] = Field(default_factory=list)


class DiscoveredLocalModelResponse(BaseModel):
    """Single model discovered on a local endpoint."""

    id: str
    label: str
    provider: str
    base_url: str
    input_usd_per_1m: float = 0.0
    output_usd_per_1m: float = 0.0


class DiscoveredLocalEndpointResponse(BaseModel):
    """Local inference endpoint probe result."""

    provider: str
    name: str
    base_url: str
    reachable: bool
    models: list[DiscoveredLocalModelResponse]
    latency_ms: float | None = None


class LocalDiscoveryResponse(BaseModel):
    """Response for GET /api/byok/discover-local."""

    endpoints: list[DiscoveredLocalEndpointResponse]


class StarterTemplateItem(BaseModel):
    """Offline clinical starter pack metadata."""

    id: str
    title: str
    description: str
    output_type: str
    metrics: list[str]
    filters: list[str]
    num_samples: int


class StartersListResponse(BaseModel):
    """Response for GET /api/tasks/starters."""

    starters: list[StarterTemplateItem]


class TaskImportRequest(BaseModel):
    """Request to import a Hugging Face dataset or materialize a clinical starter."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    config: str | None = None
    split: str = "test"
    limit: int = Field(default=50, ge=1, le=2000)
    question_col: str | None = None
    target_col: str | None = None
    choices_col: str | None = None
    task_name: str | None = None
    filename: str | None = None


class TaskImportResponse(BaseModel):
    """Result of importing a dataset or clinical starter pack into tasks/."""

    task_name: str
    path: str
    dataset_path: str
    num_samples: int
    source: str
    output_type: str
    metrics: list[str]


# ---------------------------------------------------------------------------
# Sprint 4: Harness Ablation & CI Regression Gate (/api/receipts/*)
# ---------------------------------------------------------------------------


class AblationRequest(BaseModel):
    """Request for controlled harness ablation analysis across saved receipts."""

    model_config = ConfigDict(extra="forbid")

    receipt_ids: list[str] = Field(min_length=1)
    baseline_id: str | None = None
    metric: str | None = None
    cluster_by: str = "auto"


class AblationRowSchema(BaseModel):
    """Single arm row in the harness ablation matrix."""

    receipt_id: str
    run_id: str
    model_id: str
    is_baseline: bool
    harness_config: dict[str, Any]
    varying_values: dict[str, Any]
    n_samples: int
    score: float
    delta_vs_baseline: float | None = None
    delta_ci_low: float | None = None
    delta_ci_high: float | None = None
    p_value_raw: float | None = None
    p_adj_bh: float | None = None
    unresolved: bool = False
    total_cost_usd: float = 0.0
    cost_delta_usd: float | None = None
    median_latency_ms: float | None = None
    latency_delta_ms: float | None = None
    total_tokens: int = 0
    tokens_delta: int | None = None
    score_delta_per_dollar: float | None = None
    score_delta_per_1k_tokens: float | None = None
    safety_gate_passed: bool = True
    critical_harm_count: int = 0
    reportable: bool = True


class AblationResponse(BaseModel):
    """Controlled harness ablation response."""

    metric: str
    baseline_id: str
    model_locked: bool
    model_ids: list[str]
    varying_factors: list[str]
    cluster_by: str | None = None
    n_clusters: int | None = None
    bootstrap_mode: Literal["iid", "cluster"] = "iid"
    warnings: list[str] = Field(default_factory=list)
    rows: list[AblationRowSchema] = Field(default_factory=list)
    prompt_rubric_diffs: list[PromptRubricDiffSchema] = Field(default_factory=list)


class AblationSweepRequest(BaseModel):
    """Request to estimate or launch a controlled Web Studio ablation sweep (<= 16 arms)."""

    model_config = ConfigDict(extra="forbid")

    task_path: str = Field(min_length=1)
    model_backend: str = "mock"
    model_id: str = "mock-deterministic"
    base_url: str | None = None
    thinking_values: list[bool] = Field(default_factory=lambda: [False])
    reasoning_efforts: list[str | None] = Field(default=[None])
    filter_presets: list[str] = Field(default_factory=lambda: ["none"])
    few_shot_values: list[int] = Field(default_factory=lambda: [0])
    limit: int | None = Field(default=None, ge=1)
    concurrency: int = Field(default=1, ge=1, le=32)
    max_cost_usd: float | None = Field(default=1.0, ge=0.0)
    ablation_group_id: str | None = None

    @model_validator(mode="after")
    def _validate_arm_count(self) -> AblationSweepRequest:
        n_arms = (
            max(1, len(self.thinking_values))
            * max(1, len(self.reasoning_efforts))
            * max(1, len(self.filter_presets))
            * max(1, len(self.few_shot_values))
        )
        if n_arms < 1 or n_arms > 16:
            raise ValueError(
                f"Ablation sweep produces {n_arms} arms; must be between 1 and 16 arms."
            )
        return self


class AblationSweepArmPreview(BaseModel):
    """Single arm configuration preview in an ablation sweep."""

    arm_index: int
    enable_thinking: bool
    reasoning_effort: str | None = None
    filter_preset: str
    few_shot_k: int


class AblationSweepEstimateResponse(BaseModel):
    """Pre-flight cost and arm-count estimate for a Web Studio ablation sweep."""

    n_arms: int
    arms_preview: list[AblationSweepArmPreview] = Field(default_factory=list)
    per_arm_usd: float
    total_usd: float
    exceeds_max_cost: bool
    max_cost_usd: float | None = None


class AblationSweepLaunchResponse(BaseModel):
    """Initial response when an ablation sweep is queued."""

    run_id: str
    ablation_group_id: str
    n_arms: int
    status: RunStatusLiteral


class GateRequest(BaseModel):
    """Request to evaluate the 5-check CI regression gate on a candidate receipt."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(min_length=1)
    baseline_id: str | None = None
    metric: str | None = None
    min_score: float | None = None
    max_regression: float = Field(default=0.02, ge=0.0)
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    require_stat_sig: bool = True
    cluster_by: str = "auto"
    max_critical_harm: int = Field(default=0, ge=0)
    max_cost_usd: float | None = Field(default=None, ge=0.0)
    max_p95_latency_ms: float | None = Field(default=None, ge=0.0)
    allow_unreportable: bool = False


class GateCheckSchema(BaseModel):
    """Outcome of a single CI gate check."""

    name: str
    passed: bool
    severity: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class GateResponse(BaseModel):
    """CI regression gate verdict and reproducible CLI command."""

    passed: bool
    exit_code: int
    candidate_id: str
    baseline_id: str | None = None
    metric: str
    checks: list[GateCheckSchema] = Field(default_factory=list)
    summary: dict[str, Any] = Field(default_factory=dict)
    cli_command: str = ""


# ---------------------------------------------------------------------------
# UX Phase 1: Workspace Overview, Dataset Health & Clinician Calibration
# ---------------------------------------------------------------------------


class ActiveRunItem(BaseModel):
    """Active or resumable run entry for Workspace Mission Control."""

    run_id: str
    task_name: str
    model_id: str
    status: str
    total_samples: int
    completed_samples: int
    spent_usd: float
    max_cost_usd: float
    output_dir: str
    updated_at_utc: str


class SafetyFailureItem(BaseModel):
    """Receipt that failed the clinical safety gate."""

    receipt_id: str
    run_id: str
    model_id: str
    task_name: str
    critical_harm_count: int
    created_at_utc: str


class PendingHumanReviewItem(BaseModel):
    """Receipt with unresolved judge splits or critical harm requiring clinician review."""

    receipt_id: str
    task_name: str
    model_id: str
    split_count: int
    critical_harm_count: int
    graded_count: int
    total_samples: int


class RunGroupSummary(BaseModel):
    """Auto-grouped cluster of receipts by ablation_group_id, paper, or task."""

    group_key: str
    group_type: str
    label: str
    receipt_ids: list[str] = Field(default_factory=list)
    latest_created_at_utc: str
    best_score: float | None = None
    primary_metric: str | None = None
    has_safety_failure: bool = False
    has_unreportable: bool = False


class WorkspaceOverviewResponse(BaseModel):
    """Workspace Mission Control overview payload."""

    active_and_resumable_runs: list[ActiveRunItem] = Field(default_factory=list)
    spend_7d_usd: float = 0.0
    total_runs_7d: int = 0
    safety_gate_failures: list[SafetyFailureItem] = Field(default_factory=list)
    pending_human_reviews: list[PendingHumanReviewItem] = Field(default_factory=list)
    run_groups: list[RunGroupSummary] = Field(default_factory=list)


class PromptLengthStatsSchema(BaseModel):
    """Prompt token-length summary."""

    min_tokens: int = 0
    median_tokens: int = 0
    p95_tokens: int = 0
    max_tokens: int = 0


class ClusterHealthSummarySchema(BaseModel):
    """Detected cluster structure summary."""

    detected_cluster_field: str | None = None
    n_clusters: int = 0
    clustered: bool = False


class TaskHealthResponse(BaseModel):
    """Pre-flight dataset health diagnostics response."""

    task_id: str
    total_samples: int
    duplicate_prompt_count: int = 0
    duplicate_sample_ids: list[str] = Field(default_factory=list)
    empty_reference_count: int = 0
    empty_prompt_count: int = 0
    prompt_length_stats: PromptLengthStatsSchema = Field(default_factory=PromptLengthStatsSchema)
    context_limit_warning: bool = False
    choice_balance: dict[str, float] = Field(default_factory=dict)
    choice_imbalance_warning: bool = False
    cluster_summary: ClusterHealthSummarySchema = Field(default_factory=ClusterHealthSummarySchema)
    unit_bearing_reference_count: int = 0
    recommend_clinical_normalize: bool = False
    warnings: list[str] = Field(default_factory=list)


class ColumnInspectResponse(BaseModel):
    """Auto-detected CSV/JSONL column mappings and 5-row preview."""

    filename: str
    headers: list[str] = Field(default_factory=list)
    prompt_col: str | None = None
    reference_col: str | None = None
    choices_col: str | None = None
    cluster_id_col: str | None = None
    category_col: str | None = None
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    total_previewed: int = 0


class ClinicianReviewRequest(BaseModel):
    """Request to upsert or clear a clinician verdict for a sample."""

    model_config = ConfigDict(extra="forbid")

    human_verdict: Literal["pass", "fail", "critical_harm"] | None = None
    human_note: str = ""


class ReceiptCalibrationResponse(BaseModel):
    """Live clinician-vs-judge calibration & Rogan-Gladen bias-corrected accuracy."""

    receipt_id: str
    graded_count: int = 0
    split_count: int = 0
    total_samples: int = 0
    human_critical_harm_count: int = 0
    cohens_kappa: float | None = None
    gwets_ac1: float | None = None
    krippendorffs_alpha: float | None = None
    raw_agreement: float | None = None
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    sensitivity: float | None = None
    sensitivity_ci: tuple[float, float] | None = None
    specificity: float | None = None
    specificity_ci: tuple[float, float] | None = None
    rogan_gladen_accuracy: float | None = None
    rogan_gladen_ci: tuple[float, float] | None = None
    warnings: list[str] = Field(default_factory=list)


class ClinicianReviewResponse(BaseModel):
    """Response after saving/clearing a clinician verdict with updated live calibration."""

    receipt_id: str
    sample_id: str
    review: ClinicianReviewItem | None = None
    calibration: ReceiptCalibrationResponse
