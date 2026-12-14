// Strict TypeScript schemas aligned with PROJECT.md § IC2 and src/eval_studio/ Python models.

export type SecretRole =
  | "TARGET_API_KEY"
  | "JUDGE_API_KEY"
  | "EXTRACTOR_API_KEY"
  | "FALLBACK_JUDGE_API_KEY";

export type SecretSource = "session" | "env" | "keyring" | "dotenv" | "unset";
export type KeySource = SecretSource;
export type KeyStorage = "session" | "keyring";
export type KeyDeleteStorage = KeyStorage | "all";

export type TrustTier =
  | "tier1_zero_code"
  | "tier2_declarative"
  | "tier3_code_plugin";

export type OutputType =
  | "loglikelihood"
  | "loglikelihood_rolling"
  | "generate_until"
  | "multiple_choice"
  | "chat";

export type MultipleChoiceFormat = "cloze" | "mcf" | "dual";
export type OlmesFormat = "cloze" | "mcf";

export interface OlmesConfig {
  enabled: boolean;
  formats: OlmesFormat[];
  choice_prefix: string;
  metric_preference: string;
}

export interface RuntimeLimits {
  max_cost_usd?: number | null;
  max_tokens?: number | null;
  wall_clock_seconds?: number | null;
  max_tool_calls?: number | null;
}

export interface TextContentPart {
  type: "text";
  text: string;
}

export interface ImageContentPart {
  type: "image_url" | "image";
  image_url?: string | { url: string; [key: string]: unknown } | null;
  path?: string | null;
  mime_type?: string | null;
  detail?: string | null;
}

export type ChatContentPart = TextContentPart | ImageContentPart;

export interface ChatMessage {
  role: "system" | "developer" | "user" | "assistant" | "tool" | (string & {});
  content: string | ChatContentPart[];
  name?: string | null;
  tool_call_id?: string | null;
}

export interface FilterConfig {
  name: string;
  params: Record<string, unknown>;
}

export interface FilterEnsembleSpec {
  name: string;
  steps: FilterConfig[];
}

export interface Sample {
  sample_id: string;
  input_text: string;
  target: string | number | string[];
  choices: string[];
  messages?: ChatMessage[] | null;
  metadata: Record<string, unknown>;
  doc_hash?: string | null;
}

export interface TaskSpec {
  name: string;
  version: string;
  trust_tier: TrustTier;
  output_type: OutputType;
  dataset_path?: string | null;
  doc_to_text: string;
  doc_to_target: string;
  doc_to_choice?: string[] | string | null;
  doc_to_messages?: Record<string, unknown>[] | string | null;
  description: string;
  num_fewshot: number;
  fewshot_rotation_sets: number;
  fewshot_delimiter: string;
  target_delimiter: string;
  gen_prefix: string;
  mc_format?: MultipleChoiceFormat | null;
  olmes_option_labels?: string[] | null;
  olmes?: OlmesConfig | null;
  metrics: string[];
  subtasks: string[];
  weight_by_size: boolean;
  filter_ensembles: FilterEnsembleSpec[];
  generation_kwargs: Record<string, unknown>;
  unsafe_code: boolean;
  metadata: Record<string, unknown>;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  reasoning_tokens: number;
}

export interface EvalResponse {
  request_id: string;
  sample_id: string;
  text: string | null;
  loglikelihood: number | null;
  is_greedy: boolean | null;
  reasoning_trace: string | null;
  thinking_truncated: boolean;
  usage: TokenUsage;
  latency_ms: number;
  backend: string;
  model_id: string;
  dtype: string | null;
  quantization: string | null;
  batch_size: number | null;
  metadata: Record<string, unknown>;
}

export interface ScoredSample {
  sample_id: string;
  task_name: string;
  input_text: string;
  target: string | number | string[];
  choices: string[];
  uncond_loglikelihoods: number[] | null;
  raw_responses: EvalResponse[];
  filtered_responses: Record<string, string[]>;
  metrics: Record<string, Record<string, number>>;
  doc_hash: string | null;
  prompt_hash: string | null;
  target_hash: string | null;
  metadata?: Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Health & System
// ---------------------------------------------------------------------------

export interface HealthResponse {
  status: "ok" | string;
  version: string;
  pdf_available: boolean;
  static_ready: boolean;
}

// ---------------------------------------------------------------------------
// BYOK (/api/byok/*)
// ---------------------------------------------------------------------------

export interface ProviderModelPreset {
  id: string;
  label: string;
  supports_thinking: boolean;
  input_usd_per_1m: number;
  output_usd_per_1m: number;
}

export interface ProviderPreset {
  id: string;
  name: string;
  default_base_url: string;
  env_var: string | null;
  auth_header: string;
  models: ProviderModelPreset[];
}

export interface ByokPresetsResponse {
  presets: ProviderPreset[];
}

export interface KeyStatus {
  role: SecretRole;
  configured: boolean;
  source: SecretSource;
  masked_hint: string | null;
  env_var: string | null;
}

export interface CacheStats {
  exists: boolean;
  db_bytes: number;
  wal_entries: number;
}

export interface ByokStatusResponse {
  roles: KeyStatus[];
  cache_dir: string;
  cache_stats: CacheStats;
}

export interface SaveKeyRequest {
  role: SecretRole;
  api_key: string;
  storage: KeyStorage;
}

export interface SaveKeyResponse {
  role: SecretRole;
  configured: boolean;
  source: SecretSource;
  masked_hint: string | null;
}

export interface DeleteKeyResponse {
  role: SecretRole;
  configured: boolean;
  source: SecretSource;
  masked_hint: string | null;
}

export interface TestConnectionRequest {
  backend: "mock" | "http-byok";
  provider?: string;
  model_id: string;
  base_url?: string;
  role?: SecretRole;
}

export interface TestConnectionResponse {
  ok: boolean;
  latency_ms: number;
  model_id: string;
  reply_preview: string;
  error?: string | null;
}

// ---------------------------------------------------------------------------
// BYOT (/api/byot/*)
// ---------------------------------------------------------------------------

export type TaskSource = "builtin" | "user" | "paper";

export interface TaskSummary {
  id: string;
  name: string;
  path: string;
  source: TaskSource;
  trust_tier: TrustTier;
  output_type: OutputType;
  metrics: string[];
  description: string;
  num_samples?: number | null;
}

export interface TasksListResponse {
  tasks: TaskSummary[];
}

export interface TaskDetailResponse {
  path: string;
  yaml_text: string;
  spec: TaskSpec;
  sample_rows: Record<string, unknown>[];
}

export interface UploadDatasetResponse {
  dataset_path: string;
  columns: string[];
  preview_rows: Record<string, unknown>[];
  total_rows: number;
}

export interface SaveTaskRequest {
  filename: string;
  yaml_text: string;
}

export interface SaveTaskResponse {
  path: string;
  task_name: string;
}

export interface ValidateTaskRequest {
  yaml_text: string;
  base_dir?: string;
  apply_chat_template?: boolean;
  add_bos_token?: boolean | null;
  enable_thinking?: boolean;
}

export interface ValidateTaskResponse {
  valid: boolean;
  task_name: string;
  errors: string[];
  warnings: string[];
  secret_scan_clean: boolean;
  preview_prompt: string | null;
  preview_target: string | null;
}

export interface RegistriesResponse {
  filters: string[];
  metrics: string[];
  aggregations: string[];
}

export interface CalibrationRow {
  judge_label: string | number | boolean;
  human_label: string | number | boolean;
}

export interface CalibrateRequest {
  jsonl_text?: string;
  rows?: CalibrationRow[];
  threshold?: number;
  observed_pass_rate?: number | null;
  positive_label?: string | number | null;
  multi_rater_matrix?: Array<Array<string | number | null>> | null;
}

export interface CalibrateResponse {
  n_samples: number;
  cohens_kappa: number;
  raw_agreement: number;
  passed_threshold: boolean;
  threshold: number;
  status: "ALIGNED" | "UNALIGNED";
  gwets_ac1?: number;
  krippendorffs_alpha?: number | null;
  tp?: number;
  fp?: number;
  tn?: number;
  fn?: number;
  sensitivity?: number | null;
  sensitivity_ci?: [number, number] | null;
  specificity?: number | null;
  specificity_ci?: [number, number] | null;
  rogan_gladen_accuracy?: number | null;
  rogan_gladen_ci?: [number, number] | null;
  warnings?: string[];
}

// ---------------------------------------------------------------------------
// BYOP (/api/byop/*)
// ---------------------------------------------------------------------------

export type VerificationStatus =
  | "pending"
  | "approved"
  | "needs_review"
  | "rejected";

export type PaperItemCategory =
  | "quantitative_finding"
  | "claim"
  | "method"
  | "limitation"
  | "claim_veracity"
  | "cohort_denominator"
  | "limitation_caveat"
  | "overclaiming_trap"
  | (string & {});

export type PaperExtractionMode = "mode_a" | "mode_b";

export interface PaperTableSchema {
  table_id: string;
  caption: string;
  headers: string[];
  rows: string[][];
  page: number;
  markdown: string;
}

export interface ByopFetchResponse {
  paper_id: string;
  source: string;
  title: string;
  authors: string[];
  year: number | null;
  venue: string;
  doi: string;
  saved_path: string;
  tables: PaperTableSchema[];
  full_text_available: boolean;
  abstract_only: boolean;
  warnings: string[];
}

export interface Citation {
  page: number;
  section: string;
  table_id?: string | null;
  quote: string;
}

export interface ExtractedItem {
  item_id: string;
  question: string;
  reference_answer: string;
  rubric: string;
  category: PaperItemCategory;
  choices: string[];
  citations: Citation[];
  verification_status: VerificationStatus;
  verification_notes: string;
  item_sha256: string | null;
}

export type CompiledItem = ExtractedItem;

export interface RejectedItemEntry {
  item: ExtractedItem;
  reasons: string[];
}

export interface JudgeJuryMemberSpec {
  model_id: string;
  base_url?: string | null;
}

export interface JudgeBreakdownItem {
  model_id: string;
  base_url?: string | null;
  estimated_usd: number;
}

export interface PaperSampleSummary {
  name: string;
  path: string;
}

export interface CompiledSuiteSummary {
  name: string;
  path: string;
  suite_sha256: string;
  source_sha256: string;
  item_count: number;
}

export interface PapersListResponse {
  samples: PaperSampleSummary[];
  compiled_suites: CompiledSuiteSummary[];
}

export interface PaperUploadResponse {
  paper_path: string;
  filename: string;
  sha256: string;
  char_count: number;
  page_count: number;
  preview_text: string;
}

export type PaperCompileMode = "heuristic" | "mock" | "http-byok";

export interface PaperCompileRequest {
  paper_path: string;
  suite_name: string;
  mode: PaperCompileMode;
  extraction_mode?: PaperExtractionMode;
  extractor_model?: string;
  extractor_base_url?: string;
  verifier_model?: string;
  verifier_base_url?: string;
  provider?: string;
}
export type CompilePaperRequest = PaperCompileRequest;

export interface PaperCompileResponse {
  source_path: string;
  source_sha256: string;
  suite_name: string;
  extractor_model: string;
  verifier_model: string;
  extraction_mode?: string;
  tables_count?: number;
  tables?: PaperTableSchema[];
  category_counts?: Record<string, number>;
  cluster_id?: string | null;
  approved_items: ExtractedItem[];
  rejected_items: RejectedItemEntry[];
}

export interface PaperLockRequest {
  paper_path: string;
  suite_name: string;
  extractor_model: string;
  verifier_model: string;
  items: ExtractedItem[];
  output_filename?: string;
}
export type LockPaperRequest = PaperLockRequest;

export interface PaperLockResponse {
  yaml_path: string;
  manifest_path: string;
  suite_sha256: string;
  source_sha256: string;
  item_count: number;
  yaml_text: string;
}

// ---------------------------------------------------------------------------
// Runs & SSE (/api/runs/*)
// ---------------------------------------------------------------------------

export interface PricingOverride {
  input_usd_per_1m?: number;
  output_usd_per_1m?: number;
  judge_input_usd_per_1m?: number;
  judge_output_usd_per_1m?: number;
}

export interface RunLaunchRequest {
  task_path: string;
  model_backend: "mock" | "http-byok" | (string & {});
  model_id: string;
  base_url?: string;
  judge_model?: string;
  judge_base_url?: string;
  fallback_judge_model?: string;
  limit?: number | null;
  repeats?: number;
  concurrency?: number;
  olmes_enabled?: boolean;
  enable_thinking?: boolean;
  think_end_token?: string | null;
  apply_chat_template?: boolean;
  add_bos_token?: boolean | null;
  bootstrap_iters?: number;
  max_cost_usd?: number | null;
  trust_remote_code?: boolean;
  filters?: string[];
  reasoning_effort?: string | null;
  resume_from?: string | null;
  rerun_failed_from?: string | null;
  failed_mode?: "errors" | "metric";
  continue_on_error?: boolean;
  pricing_override?: PricingOverride | null;
  judge_jury?: JudgeJuryMemberSpec[];
  jury_aggregation?: "majority" | "mean";
}

export interface CostEstimateResponse {
  n_samples: number;
  repeats: number;
  target_prompt_tokens: number;
  target_completion_tokens: number;
  target_usd: number;
  judge_enabled: boolean;
  judge_prompt_tokens: number;
  judge_completion_tokens: number;
  judge_usd: number;
  total_usd: number;
  exceeds_max_cost: boolean;
  judge_breakdown?: JudgeBreakdownItem[];
}

export type RunStatus =
  | "queued"
  | "running"
  | "completed"
  | "budget_exceeded"
  | "failed";

export interface RunLaunchResponse {
  run_id: string;
  status: "queued" | "running" | RunStatus;
  output_dir: string;
}

export interface RunStatusResponse {
  run_id: string;
  status: RunStatus;
  total_samples: number;
  completed_samples: number;
  spent_usd: number;
  max_cost_usd: number | null;
  receipt_dir?: string | null;
  manifest?: ReceiptManifest | null;
  error?: string | null;
  receipt_ids?: string[];
  ablation_group_id?: string | null;
}

export interface RunHistoryItem {
  run_id: string;
  output_dir: string;
  task_path: string;
  status: string;
  total_samples: number;
  completed_samples: number;
  spent_usd: number;
  max_cost_usd: number | null;
  parent_run_id?: string | null;
  error?: string | null;
  created_at_utc: string;
  updated_at_utc: string;
  resumable: boolean;
}

export interface RunsListResponse {
  runs: RunHistoryItem[];
}

export interface RerunFailedRequest {
  failed_mode?: "errors" | "metric";
  concurrency?: number;
  max_cost_usd?: number | null;
  model_backend?: string;
  model_id?: string;
  base_url?: string;
  judge_model?: string;
  judge_base_url?: string;
  fallback_judge_model?: string;
  enable_thinking?: boolean;
  think_end_token?: string | null;
}

export interface QuickComparePromptItem {
  sample_id?: string;
  prompt: string;
  reference_answer?: string | null;
}

export interface QuickCompareTargetSpec {
  label?: string;
  model_backend: "mock" | "http-byok" | (string & {});
  model_id: string;
  base_url?: string;
  provider?: string;
  enable_thinking?: boolean;
  think_end_token?: string | null;
  pricing_override?: PricingOverride | null;
}

export interface QuickCompareRequest {
  prompts: QuickComparePromptItem[];
  targets: QuickCompareTargetSpec[];
  filters?: string[];
  metrics?: string[];
  judge_model?: string;
  judge_base_url?: string;
  fallback_judge_model?: string;
  judge_jury?: JudgeJuryMemberSpec[];
  jury_aggregation?: "majority" | "mean";
  max_cost_usd?: number | null;
  concurrency?: number;
}

export interface QuickCompareTargetEstimate {
  target_index: number;
  model_id: string;
  backend: string;
  prompt_tokens: number;
  completion_tokens: number;
  estimated_usd: number;
}

export interface QuickCompareEstimateResponse {
  n_prompts: number;
  n_targets: number;
  per_target: QuickCompareTargetEstimate[];
  target_usd: number;
  judge_usd: number;
  total_usd: number;
  exceeds_max_cost: boolean;
}

export interface QuickCompareLaunchResponse {
  compare_id: string;
  status: RunStatus;
  n_prompts: number;
  n_targets: number;
}

export interface QuickCompareCellResult {
  sample_id: string;
  target_index: number;
  model_id: string;
  backend: string;
  response_text: string;
  filtered_text: string;
  reasoning_trace?: string | null;
  thinking_truncated: boolean;
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  cost_usd: number;
  metrics: Record<string, number>;
  error?: string | null;
}

export interface QuickCompareStatusResponse {
  compare_id: string;
  status: RunStatus;
  prompts: QuickComparePromptItem[];
  targets: QuickCompareTargetSpec[];
  cells: QuickCompareCellResult[];
  spent_usd: number;
  max_cost_usd: number | null;
  saved_receipt_ids: string[];
  error?: string | null;
}

export interface QuickCompareSaveReceiptsResponse {
  compare_id: string;
  receipt_ids: string[];
  verified: boolean[];
}

export interface QuickCompareSaveTaskRequest {
  filename: string;
  task_name?: string;
  filters?: string[];
  metrics?: string[];
}

export interface QuickCompareSaveTaskResponse {
  task_path: string;
  dataset_path: string;
  task_name: string;
}

export interface QuickCompareStartedEvent {
  event: "qc_started";
  compare_id: string;
  n_prompts: number;
  n_targets: number;
  total_cells: number;
}

export interface QuickCompareCellCompletedEvent {
  event: "qc_cell_completed";
  compare_id: string;
  cell: QuickCompareCellResult;
  spent_usd: number;
  completed_cells: number;
  total_cells: number;
}

export interface QuickCompareCompletedEvent {
  event: "completed";
  compare_id: string;
  spent_usd: number;
  total_cells: number;
}

export interface QuickCompareBudgetExceededEvent {
  event: "budget_exceeded";
  compare_id: string;
  spent_usd: number;
  max_cost_usd: number | null;
  error: string;
}

export interface QuickCompareErrorEvent {
  event: "error";
  compare_id?: string;
  error: string;
}

export type QuickCompareSseEvent =
  | QuickCompareStartedEvent
  | QuickCompareCellCompletedEvent
  | QuickCompareCompletedEvent
  | QuickCompareBudgetExceededEvent
  | QuickCompareErrorEvent;

export interface RunStartedEvent {
  event: "run_started";
  run_id: string;
  task_name: string;
  total_samples: number;
}

export interface SubtaskStartedEvent {
  event: "subtask_started";
  run_id: string;
  task_name: string;
  subtask_name: string;
  subtask_index: number;
  total_subtasks: number;
}

export interface SampleScoredEvent {
  event: "sample_scored";
  run_id: string;
  index: number;
  total: number;
  sample: ScoredSample;
  spent_usd: number;
  prompt_tokens?: number;
  completion_tokens?: number;
}

export interface BudgetExceededEvent {
  event: "budget_exceeded";
  run_id: string;
  task_name: string;
  index: number;
  total: number;
  spent_usd: number;
  max_cost_usd: number | null;
  error: string;
}

export interface RunCompletedEvent {
  event: "completed";
  run_id: string;
  task_name: string;
  spent_usd: number;
  total_samples: number;
  manifest_sha256?: string;
  receipt_dir?: string;
  receipt_ids?: string[];
  ablation_group_id?: string;
}

export interface RunErrorEvent {
  event: "error";
  run_id?: string;
  error: string;
}

export type RunSseEvent =
  | RunStartedEvent
  | SubtaskStartedEvent
  | SampleScoredEvent
  | BudgetExceededEvent
  | RunCompletedEvent
  | RunErrorEvent;

// ---------------------------------------------------------------------------
// Receipts & Analytics (/api/receipts/*)
// ---------------------------------------------------------------------------

export interface MetricSummary {
  value: number;
  stderr: number | null;
  n_samples: number;
  bootstrap_iters: number;
  unresolved: boolean;
  ci_low?: number;
  ci_high?: number;
}

export interface MetricDelta {
  metric: string;
  previous_value: number;
  new_value: number;
  delta: number;
}

export interface MetricCoverageDiff {
  retained: string[];
  added: string[];
  omitted: string[];
  deltas: MetricDelta[];
  warning?: string | null;
}

export interface ReceiptManifest {
  schema_version: string;
  harness_version: string;
  run_id: string;
  created_at_utc: string;
  backend: string;
  model_id: string;
  task_name: string;
  task_sha256: string;
  samples_sha256: string;
  task_path: string | null;
  source_paper_path: string | null;
  source_paper_sha256: string | null;
  dtype: string | null;
  quantization: string | null;
  batch_size: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_cost_usd: number;
  reproduce_command: string;
  seeds: Record<string, number>;
  redacted_config: Record<string, unknown>;
  metrics: Record<string, MetricSummary>;
  parent_run_id?: string | null;
  metric_diff?: MetricCoverageDiff | null;
  audit_flags?: string[];
  reportable?: boolean;
  critical_harm_count?: number;
  critical_harm_rate?: number;
  severity_weighted_score?: number | null;
  safety_gate_passed?: boolean;
  max_critical_harm_failures?: number;
  inter_judge_agreement?: InterJudgeAgreementSummary | null;
  variance_decomposition?: VarianceDecompositionSummary | null;
  cluster_metadata?: { cluster_by?: string; n_clusters?: number } | null;
  manifest_sha256: string;
}

export interface ReceiptListItem {
  run_id: string;
  dir_name: string;
  path: string;
  created_at_utc: string;
  backend: string;
  model_id: string;
  task_name: string;
  total_cost_usd: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  metrics: Record<string, MetricSummary>;
  task_sha256: string;
  manifest_sha256: string;
  source_paper_path?: string | null;
  source_paper_sha256?: string | null;
  audit_flags?: string[];
  reportable?: boolean;
  safety_gate_passed?: boolean;
  critical_harm_count?: number;
  verified?: boolean | null;
}

export interface ReceiptsListResponse {
  receipts: ReceiptListItem[];
}

export interface ReceiptDetailResponse {
  manifest: ReceiptManifest;
  report_md: string;
  total_samples: number;
}

export interface ReceiptSamplesResponse {
  total: number;
  offset: number;
  limit: number;
  samples: ScoredSample[];
  triage_by_sample?: Record<string, SampleTriageItem>;
  tag_counts?: Record<string, number>;
  reviews_by_sample?: Record<string, ClinicianReviewItem>;
}

export interface VerifyReceiptResponse {
  valid: boolean;
  errors: string[];
}

export interface RescoreRequest {
  judge_model?: string;
  judge_base_url?: string;
  fallback_judge_model?: string;
  filter_ensembles?: FilterEnsembleSpec[];
  filters?: string[];
  metrics?: string[];
  output_name?: string;
}

export interface RescoreResponse {
  receipt_id: string;
  path: string;
  manifest: ReceiptManifest;
  metric_diff?: MetricCoverageDiff | null;
}

export interface NoiseFloorRequest {
  baseline_id: string;
  perturbed_id: string;
  perturbation?: string;
}

export interface NoiseFloorResponse {
  n_decisions: number;
  n_flips: number;
  flip_rate: number;
  perturbation: string;
}

export interface CompareRequest {
  receipt_ids: string[];
  baseline_id?: string;
  bootstrap_iters?: number;
  cluster_by?: string | null;
  bootstrap_mode?: "auto" | "iid" | "cluster";
}
export type CompareReceiptsRequest = CompareRequest;

export interface CompareMetricEntry {
  value: number;
  stderr: number | null;
  ci_low: number;
  ci_high: number;
  n_samples: number;
  unresolved: boolean;
}

export interface VarianceDecompositionSummary {
  within_item_variance: number;
  between_item_variance: number;
  total_variance: number;
  icc: number;
  n_items: number;
  mean_repeats: number;
}

export interface InterJudgeAgreementSummary {
  n_judges: number;
  judge_models: string[];
  n_samples: number;
  escalation_count: number;
  gwets_ac1?: number | null;
  krippendorffs_alpha?: number | null;
}

export interface CompareRunSummary {
  receipt_id: string;
  run_id: string;
  dir_name: string;
  model_id: string;
  backend: string;
  task_name: string;
  total_cost_usd: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  mean_latency_ms?: number | null;
  source_paper_path?: string | null;
  audit_flags?: string[];
  reportable?: boolean;
  safety_gate_passed?: boolean;
  critical_harm_count?: number;
  critical_harm_rate?: number;
  severity_weighted_score?: number | null;
  inter_judge_agreement?: InterJudgeAgreementSummary | null;
  variance_decomposition?: VarianceDecompositionSummary | null;
  n_clusters?: number | null;
  cluster_by?: string | null;
  clinician_calibration?: ReceiptCalibrationResponse | null;
  metrics: Record<string, CompareMetricEntry>;
}

export interface PairedBootstrapSummary {
  mean_delta: number;
  ci_low: number;
  ci_high: number;
  p_value: number;
  significant: boolean;
  stderr?: number;
  iters_executed?: number;
  seed?: number;
}

export interface McNemarSummary {
  n_items: number;
  n_01: number;
  n_10: number;
  statistic: number;
  p_value: number;
  exact: boolean;
  delta: number;
}

export interface ItemDiff {
  sample_id: string;
  input_text: string;
  target: string | number | string[];
  baseline_score: number;
  challenger_score: number;
  baseline_output: string;
  challenger_output: string;
}

export interface PairwiseComparison {
  baseline_id: string;
  challenger_id: string;
  metric: string;
  paired_bootstrap: PairedBootstrapSummary;
  mcnemar: McNemarSummary | null;
  noise_floor: NoiseFloorResponse | null;
  p_value_raw?: number | null;
  p_adj_bh?: number | null;
  p_adj_holm?: number | null;
  multiplicity_flipped?: boolean;
  bootstrap_mode?: "iid" | "cluster";
  n_clusters?: number | null;
  cluster_by?: string | null;
  unresolved: boolean;
  item_diffs: ItemDiff[];
}

export interface CategoryBreakdownEntry {
  group: string;
  category: string;
  scores: Record<string, number>;
  counts?: Record<string, number>;
}

export interface ParetoPoint {
  receipt_id: string;
  run_id: string;
  model_id: string;
  score: number;
  x_value: number;
  x_kind: "cost_usd" | "median_latency_ms";
  pareto_optimal: boolean;
  dominated_by: string[];
  reportable: boolean;
  safety_gate_passed: boolean;
}

export interface ParetoFrontier {
  metric: string;
  cost_frontier: ParetoPoint[];
  latency_frontier: ParetoPoint[];
}

export interface SubgroupCell {
  category: string;
  n: number;
  score: number;
  ci_low: number;
  ci_high: number;
  delta_vs_baseline?: number | null;
  critical_harm_count: number;
}

export interface SubgroupRow {
  receipt_id: string;
  run_id: string;
  model_id: string;
  is_baseline: boolean;
  cells: Record<string, SubgroupCell>;
}

export interface SubgroupMatrix {
  metric: string;
  detected_field?: string | null;
  categories: string[];
  baseline_id?: string | null;
  rows: SubgroupRow[];
}

export interface DiffHunkLine {
  kind: "context" | "added" | "removed";
  text: string;
}

export interface FieldDiff {
  field: string;
  changed: boolean;
  hash_only_changed: boolean;
  baseline_hash?: string | null;
  candidate_hash?: string | null;
  lines: DiffHunkLine[];
}

export interface PromptRubricDiff {
  baseline_id: string;
  candidate_id: string;
  has_changes: boolean;
  fields: FieldDiff[];
}

export interface CompareResponse {
  runs: CompareRunSummary[];
  pairwise: PairwiseComparison[];
  category_breakdown: CategoryBreakdownEntry[];
  pareto_frontier?: ParetoFrontier | null;
  subgroup_matrix?: SubgroupMatrix | null;
  prompt_rubric_diffs?: PromptRubricDiff[];
}

export interface DiscoveredLocalModel {
  id: string;
  label: string;
  provider: string;
  base_url: string;
  input_usd_per_1m: number;
  output_usd_per_1m: number;
}

export interface DiscoveredLocalEndpoint {
  provider: string;
  name: string;
  base_url: string;
  reachable: boolean;
  models: DiscoveredLocalModel[];
  latency_ms?: number | null;
}

export interface LocalDiscoveryResponse {
  endpoints: DiscoveredLocalEndpoint[];
}

export interface StarterTemplateItem {
  id: string;
  title: string;
  description: string;
  output_type: string;
  metrics: string[];
  filters: string[];
  num_samples: number;
}

export interface StartersListResponse {
  starters: StarterTemplateItem[];
}

export interface TaskImportRequest {
  source: string;
  config?: string | null;
  split?: string;
  limit?: number;
  question_col?: string | null;
  target_col?: string | null;
  choices_col?: string | null;
  task_name?: string | null;
  filename?: string | null;
}

export interface TaskImportResponse {
  task_name: string;
  path: string;
  dataset_path: string;
  num_samples: number;
  source: string;
  output_type: string;
  metrics: string[];
}

export type SingleTriageFilter =
  | "all"
  | "judge_pass_exact_fail"
  | "clinical_norm_rescue"
  | "truncated_thinking"
  | "latency_outlier"
  | "errors_only"
  | "critical_harm"
  | "needs_human_review"
  | "tagged";

export type PairwiseTriageFilter =
  | "all"
  | "model_a_won"
  | "model_b_won"
  | "both_failed"
  | "disagreements";

export interface SampleTriageItem {
  receipt_id: string;
  sample_id: string;
  tags: string[];
  note: string;
  updated_at_utc: string;
}

export interface SampleTriageRequest {
  tags: string[];
  note: string;
}

export interface SampleTriageResponse {
  receipt_id: string;
  sample_id: string;
  triage: SampleTriageItem | null;
  tag_counts: Record<string, number>;
}

export interface TriageSummaryResponse {
  receipt_id: string;
  filter_counts: Record<string, number>;
  tag_counts: Record<string, number>;
  latency_threshold_ms?: number | null;
}

export interface SliceExportRequest {
  slug: string;
  triage_filter: SingleTriageFilter;
  tag?: string | null;
  q?: string | null;
  status?: "all" | "passed" | "failed" | "truncated";
  sample_ids?: string[] | null;
}

export interface CompareSliceExportRequest {
  baseline_id: string;
  challenger_id: string;
  slug: string;
  metric?: string | null;
  pairwise_filter: PairwiseTriageFilter;
  tag?: string | null;
}

export interface SliceExportResponse {
  task_name: string;
  task_path: string;
  dataset_path: string;
  num_samples: number;
  output_type: string;
  metrics: string[];
}

export interface ExportDeliverableRequest {
  receipt_ids: string[];
  baseline_id?: string | null;
  metrics?: string[] | null;
  include_unreportable?: boolean;
  cluster_by?: string | null;
  bootstrap_mode?: "auto" | "iid" | "cluster";
}

export interface ExportTablesResponse {
  markdown: string;
  latex: string;
  warnings: string[];
  included_receipt_ids: string[];
  excluded_unreportable_ids: string[];
  primary_metric: string;
}

export interface AblationRequest {
  receipt_ids: string[];
  baseline_id?: string | null;
  metric?: string | null;
  cluster_by?: string;
}

export interface AblationRow {
  receipt_id: string;
  run_id: string;
  model_id: string;
  is_baseline: boolean;
  harness_config: Record<string, unknown>;
  varying_values: Record<string, unknown>;
  n_samples: number;
  score: number;
  delta_vs_baseline?: number | null;
  delta_ci_low?: number | null;
  delta_ci_high?: number | null;
  p_value_raw?: number | null;
  p_adj_bh?: number | null;
  unresolved: boolean;
  total_cost_usd: number;
  cost_delta_usd?: number | null;
  median_latency_ms?: number | null;
  latency_delta_ms?: number | null;
  total_tokens: number;
  tokens_delta?: number | null;
  score_delta_per_dollar?: number | null;
  score_delta_per_1k_tokens?: number | null;
  safety_gate_passed: boolean;
  critical_harm_count: number;
  reportable: boolean;
}

export interface AblationResponse {
  metric: string;
  baseline_id: string;
  model_locked: boolean;
  model_ids: string[];
  varying_factors: string[];
  cluster_by?: string | null;
  n_clusters?: number | null;
  bootstrap_mode: "iid" | "cluster";
  warnings: string[];
  rows: AblationRow[];
  prompt_rubric_diffs?: PromptRubricDiff[];
}

export interface AblationSweepRequest {
  task_path: string;
  model_backend: string;
  model_id: string;
  base_url?: string;
  thinking_values?: boolean[];
  reasoning_efforts?: Array<string | null>;
  filter_presets?: string[];
  few_shot_values?: number[];
  limit?: number | null;
  concurrency?: number;
  max_cost_usd?: number | null;
  ablation_group_id?: string | null;
}

export interface AblationSweepArmPreview {
  arm_index: number;
  enable_thinking: boolean;
  reasoning_effort?: string | null;
  filter_preset: string;
  few_shot_k: number;
}

export interface AblationSweepEstimateResponse {
  n_arms: number;
  arms_preview: AblationSweepArmPreview[];
  per_arm_usd: number;
  total_usd: number;
  exceeds_max_cost: boolean;
  max_cost_usd?: number | null;
}

export interface AblationSweepLaunchResponse {
  run_id: string;
  ablation_group_id: string;
  n_arms: number;
  status: RunStatus;
}

export interface GateRequest {
  candidate_id: string;
  baseline_id?: string | null;
  metric?: string | null;
  min_score?: number | null;
  max_regression?: number;
  alpha?: number;
  require_stat_sig?: boolean;
  cluster_by?: string;
  max_critical_harm?: number;
  max_cost_usd?: number | null;
  max_p95_latency_ms?: number | null;
  allow_unreportable?: boolean;
}

export interface GateCheck {
  name: string;
  passed: boolean;
  severity: string;
  message: string;
  details: Record<string, unknown>;
}

export interface GateResponse {
  passed: boolean;
  exit_code: number;
  candidate_id: string;
  baseline_id?: string | null;
  metric: string;
  checks: GateCheck[];
  summary: Record<string, unknown>;
  cli_command: string;
}

export type ClinicianVerdict = "pass" | "fail" | "critical_harm";

export interface ClinicianReviewItem {
  receipt_id: string;
  sample_id: string;
  human_verdict: ClinicianVerdict;
  human_note: string;
  graded_at: string;
}

export interface ReceiptCalibrationResponse {
  receipt_id: string;
  graded_count: number;
  split_count: number;
  total_samples: number;
  human_critical_harm_count: number;
  cohens_kappa: number | null;
  gwets_ac1: number | null;
  krippendorffs_alpha: number | null;
  raw_agreement: number | null;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  sensitivity: number | null;
  sensitivity_ci: [number, number] | null;
  specificity: number | null;
  specificity_ci: [number, number] | null;
  rogan_gladen_accuracy: number | null;
  rogan_gladen_ci: [number, number] | null;
  warnings: string[];
}

export interface ClinicianReviewResponse {
  receipt_id: string;
  sample_id: string;
  review: ClinicianReviewItem | null;
  calibration: ReceiptCalibrationResponse;
}

export interface ActiveRunItem {
  run_id: string;
  task_name: string;
  model_id: string;
  status: string;
  total_samples: number;
  completed_samples: number;
  spent_usd: number;
  max_cost_usd: number;
  output_dir: string;
  updated_at_utc: string;
}

export interface SafetyFailureItem {
  receipt_id: string;
  run_id: string;
  model_id: string;
  task_name: string;
  critical_harm_count: number;
  created_at_utc: string;
}

export interface PendingHumanReviewItem {
  receipt_id: string;
  task_name: string;
  model_id: string;
  split_count: number;
  critical_harm_count: number;
  graded_count: number;
  total_samples: number;
}

export interface RunGroupSummary {
  group_key: string;
  group_type: string;
  label: string;
  receipt_ids: string[];
  latest_created_at_utc: string;
  best_score: number | null;
  primary_metric: string | null;
  has_safety_failure: boolean;
  has_unreportable: boolean;
}

export interface WorkspaceOverviewResponse {
  active_and_resumable_runs: ActiveRunItem[];
  spend_7d_usd: number;
  total_runs_7d: number;
  safety_gate_failures: SafetyFailureItem[];
  pending_human_reviews: PendingHumanReviewItem[];
  run_groups: RunGroupSummary[];
}

export interface PromptLengthStats {
  min_tokens: number;
  median_tokens: number;
  p95_tokens: number;
  max_tokens: number;
}

export interface ClusterHealthSummary {
  detected_cluster_field: string | null;
  n_clusters: number;
  clustered: boolean;
}

export interface TaskHealthResponse {
  task_id: string;
  total_samples: number;
  duplicate_prompt_count: number;
  duplicate_sample_ids: string[];
  empty_reference_count: number;
  empty_prompt_count: number;
  prompt_length_stats: PromptLengthStats;
  context_limit_warning: boolean;
  choice_balance: Record<string, number>;
  choice_imbalance_warning: boolean;
  cluster_summary: ClusterHealthSummary;
  unit_bearing_reference_count: number;
  recommend_clinical_normalize: boolean;
  warnings: string[];
}

export interface ColumnInspectResponse {
  filename: string;
  headers: string[];
  prompt_col: string | null;
  reference_col: string | null;
  choices_col: string | null;
  cluster_id_col: string | null;
  category_col: string | null;
  preview_rows: Record<string, unknown>[];
  total_previewed: number;
}
