import type {
  AblationRequest,
  AblationResponse,
  AblationSweepEstimateResponse,
  AblationSweepLaunchResponse,
  AblationSweepRequest,
  BudgetExceededEvent,
  ByokPresetsResponse,
  ByokStatusResponse,
  ByopFetchResponse,
  CalibrateRequest,
  CalibrateResponse,
  ClinicianReviewResponse,
  ClinicianVerdict,
  ColumnInspectResponse,
  CompareRequest,
  CompareResponse,
  CompareSliceExportRequest,
  CostEstimateResponse,
  DeleteKeyResponse,
  ExportDeliverableRequest,
  ExportTablesResponse,
  GateRequest,
  GateResponse,
  HealthResponse,
  KeyDeleteStorage,
  LocalDiscoveryResponse,
  NoiseFloorRequest,
  NoiseFloorResponse,
  PaperCompileRequest,
  PaperCompileResponse,
  PaperLockRequest,
  PaperLockResponse,
  PapersListResponse,
  PaperUploadResponse,
  QuickCompareBudgetExceededEvent,
  QuickCompareCellCompletedEvent,
  QuickCompareCompletedEvent,
  QuickCompareErrorEvent,
  QuickCompareEstimateResponse,
  QuickCompareLaunchResponse,
  QuickCompareRequest,
  QuickCompareSaveReceiptsResponse,
  QuickCompareSaveTaskRequest,
  QuickCompareSaveTaskResponse,
  QuickCompareSseEvent,
  QuickCompareStartedEvent,
  QuickCompareStatusResponse,
  ReceiptCalibrationResponse,
  ReceiptDetailResponse,
  ReceiptSamplesResponse,
  ReceiptsListResponse,
  RegistriesResponse,
  RerunFailedRequest,
  RescoreRequest,
  RescoreResponse,
  RunCompletedEvent,
  RunErrorEvent,
  RunLaunchRequest,
  RunLaunchResponse,
  RunsListResponse,
  RunSseEvent,
  RunStartedEvent,
  RunStatusResponse,
  SampleScoredEvent,
  SampleTriageRequest,
  SampleTriageResponse,
  SaveKeyRequest,
  SaveKeyResponse,
  SaveTaskRequest,
  SaveTaskResponse,
  SecretRole,
  SingleTriageFilter,
  SliceExportRequest,
  SliceExportResponse,
  StartersListResponse,
  SubtaskStartedEvent,
  TaskDetailResponse,
  TaskHealthResponse,
  TaskImportRequest,
  TaskImportResponse,
  TasksListResponse,
  TestConnectionRequest,
  TestConnectionResponse,
  TriageSummaryResponse,
  UploadDatasetResponse,
  ValidateTaskRequest,
  ValidateTaskResponse,
  VerifyReceiptResponse,
  WorkspaceOverviewResponse,
} from "../types/evalStudio";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;
  readonly url: string;

  constructor(status: number, detail: string, url: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.url = url;
  }
}

async function parseErrorDetail(res: Response): Promise<string> {
  const fallback = `HTTP ${res.status}${res.statusText ? ` ${res.statusText}` : ""}`;
  try {
    const contentType = res.headers.get("content-type") ?? "";
    if (contentType.includes("application/json")) {
      const payload = (await res.json()) as { detail?: unknown };
      if (typeof payload.detail === "string" && payload.detail.trim()) {
        return payload.detail;
      }
      if (Array.isArray(payload.detail)) {
        const msgs = payload.detail
          .map((item) => {
            if (typeof item === "string") return item;
            if (item && typeof item === "object" && "msg" in item) {
              const loc =
                "loc" in item && Array.isArray(item.loc)
                  ? `${item.loc.join(".")}: `
                  : "";
              return `${loc}${String(item.msg)}`;
            }
            return JSON.stringify(item);
          })
          .filter(Boolean);
        if (msgs.length > 0) {
          return msgs.join("; ");
        }
      }
      return JSON.stringify(payload);
    }
    const text = await res.text();
    return text.trim() || fallback;
  } catch {
    return fallback;
  }
}

const MUTATING_METHODS = new Set(["POST", "PUT", "PATCH", "DELETE"]);

export function getSessionToken(): string | null {
  if (typeof document === "undefined") return null;
  const meta = document.querySelector('meta[name="eval-studio-token"]');
  const token = meta?.getAttribute("content")?.trim() ?? "";
  return token || null;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (!headers.has("Accept")) {
    headers.set("Accept", "application/json");
  }
  const body = init?.body;
  if (typeof body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const method = (init?.method ?? "GET").toUpperCase();
  if (MUTATING_METHODS.has(method) && !headers.has("X-Eval-Studio-Token")) {
    const token = getSessionToken();
    if (token) {
      headers.set("X-Eval-Studio-Token", token);
    }
  }

  const res = await fetch(path, {
    ...init,
    headers,
  });

  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(res.status, detail, path);
  }

  if (res.status === 204) {
    return undefined as T;
  }
  return (await res.json()) as T;
}

async function requestBlob(path: string, init?: RequestInit): Promise<Blob> {
  const headers = new Headers(init?.headers);
  const body = init?.body;
  if (typeof body === "string" && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const method = (init?.method ?? "GET").toUpperCase();
  if (MUTATING_METHODS.has(method) && !headers.has("X-Eval-Studio-Token")) {
    const token = getSessionToken();
    if (token) {
      headers.set("X-Eval-Studio-Token", token);
    }
  }
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    const detail = await parseErrorDetail(res);
    throw new ApiError(res.status, detail, path);
  }
  return res.blob();
}

async function uploadMultipart<T>(
  path: string,
  fileOrFormData: File | FormData,
  fieldName = "file",
  extraFields?: Record<string, string>,
  signal?: AbortSignal
): Promise<T> {
  let formData: FormData;
  if (fileOrFormData instanceof FormData) {
    formData = fileOrFormData;
  } else {
    formData = new FormData();
    formData.append(fieldName, fileOrFormData);
    if (extraFields) {
      for (const [k, v] of Object.entries(extraFields)) {
        formData.append(k, v);
      }
    }
  }

  // Never set Content-Type manually for FormData; browser adds multipart boundary.
  return request<T>(path, {
    method: "POST",
    body: formData,
    signal,
  });
}

function withQuery(
  path: string,
  params?: Record<string, string | number | boolean | undefined | null>
): string {
  if (!params) return path;
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== "") {
      search.set(key, String(value));
    }
  }
  const qs = search.toString();
  return qs ? `${path}?${qs}` : path;
}

export interface RunEventHandlers {
  onRunStarted?: (event: RunStartedEvent) => void;
  onSubtaskStarted?: (event: SubtaskStartedEvent) => void;
  onSampleScored?: (event: SampleScoredEvent) => void;
  onBudgetExceeded?: (event: BudgetExceededEvent) => void;
  onCompleted?: (event: RunCompletedEvent) => void;
  onError?: (err: { message: string; event?: RunErrorEvent }) => void;
  onOpen?: () => void;
  onEvent?: (event: RunSseEvent) => void;
}

export function subscribeRunEvents(
  runId: string,
  handlers: RunEventHandlers
): () => void {
  const url = `/api/runs/${encodeURIComponent(runId)}/events`;
  const source = new EventSource(url);
  let closed = false;

  const cleanup = () => {
    if (closed) return;
    closed = true;
    source.close();
  };

  const dispatchPayload = (rawData: string, explicitType?: RunSseEvent["event"]) => {
    if (closed || !rawData) return;
    try {
      const parsed = JSON.parse(rawData) as Partial<RunSseEvent> & Record<string, unknown>;
      const eventType = (parsed.event ?? explicitType) as RunSseEvent["event"] | undefined;
      if (!eventType) return;

      const normalized = { ...parsed, event: eventType } as RunSseEvent;
      handlers.onEvent?.(normalized);

      switch (normalized.event) {
        case "run_started":
          handlers.onRunStarted?.(normalized);
          break;
        case "subtask_started":
          handlers.onSubtaskStarted?.(normalized);
          break;
        case "sample_scored":
          handlers.onSampleScored?.(normalized);
          break;
        case "budget_exceeded":
          handlers.onBudgetExceeded?.(normalized);
          cleanup();
          break;
        case "completed":
          handlers.onCompleted?.(normalized);
          cleanup();
          break;
        case "error":
          handlers.onError?.({
            message: normalized.error || "Run stream reported an error.",
            event: normalized,
          });
          cleanup();
          break;
      }
    } catch (err) {
      handlers.onError?.({
        message: err instanceof Error ? err.message : "Failed to parse SSE event payload.",
      });
    }
  };

  source.onopen = () => {
    if (!closed) {
      handlers.onOpen?.();
    }
  };

  source.onmessage = (ev: MessageEvent<string>) => {
    dispatchPayload(ev.data);
  };

  const namedEvents: ReadonlyArray<RunSseEvent["event"]> = [
    "run_started",
    "subtask_started",
    "sample_scored",
    "budget_exceeded",
    "completed",
    "error",
  ];

  for (const eventName of namedEvents) {
    source.addEventListener(eventName, (ev: Event) => {
      const msg = ev as MessageEvent<string>;
      if (typeof msg.data === "string") {
        dispatchPayload(msg.data, eventName);
      }
    });
  }

  source.onerror = () => {
    if (closed) return;
    if (source.readyState === EventSource.CLOSED) {
      cleanup();
      return;
    }
    handlers.onError?.({
      message: "SSE connection interrupted while streaming run telemetry.",
    });
  };

  return cleanup;
}

export interface QuickCompareEventHandlers {
  onStarted?: (event: QuickCompareStartedEvent) => void;
  onCellCompleted?: (event: QuickCompareCellCompletedEvent) => void;
  onBudgetExceeded?: (event: QuickCompareBudgetExceededEvent) => void;
  onCompleted?: (event: QuickCompareCompletedEvent) => void;
  onError?: (err: { message: string; event?: QuickCompareErrorEvent }) => void;
  onEvent?: (event: QuickCompareSseEvent) => void;
}

export function subscribeQuickCompareEvents(
  compareId: string,
  handlers: QuickCompareEventHandlers
): () => void {
  const url = `/api/runs/quick-compare/${encodeURIComponent(compareId)}/events`;
  const source = new EventSource(url);
  let closed = false;

  const cleanup = () => {
    if (closed) return;
    closed = true;
    source.close();
  };

  const dispatchPayload = (rawData: string, explicitType?: QuickCompareSseEvent["event"]) => {
    if (closed || !rawData) return;
    try {
      const parsed = JSON.parse(rawData) as Partial<QuickCompareSseEvent> & Record<string, unknown>;
      const eventType = (parsed.event ?? explicitType) as QuickCompareSseEvent["event"] | undefined;
      if (!eventType) return;
      const normalized = { ...parsed, event: eventType } as QuickCompareSseEvent;
      handlers.onEvent?.(normalized);

      switch (normalized.event) {
        case "qc_started":
          handlers.onStarted?.(normalized);
          break;
        case "qc_cell_completed":
          handlers.onCellCompleted?.(normalized);
          break;
        case "budget_exceeded":
          handlers.onBudgetExceeded?.(normalized);
          cleanup();
          break;
        case "completed":
          handlers.onCompleted?.(normalized);
          cleanup();
          break;
        case "error":
          handlers.onError?.({
            message: normalized.error || "Quick Compare stream reported an error.",
            event: normalized,
          });
          cleanup();
          break;
      }
    } catch (err) {
      handlers.onError?.({
        message: err instanceof Error ? err.message : "Failed to parse Quick Compare SSE payload.",
      });
    }
  };

  source.onmessage = (ev: MessageEvent<string>) => dispatchPayload(ev.data);

  const namedEvents: ReadonlyArray<QuickCompareSseEvent["event"]> = [
    "qc_started",
    "qc_cell_completed",
    "budget_exceeded",
    "completed",
    "error",
  ];
  for (const eventName of namedEvents) {
    source.addEventListener(eventName, (ev: Event) => {
      const msg = ev as MessageEvent<string>;
      if (typeof msg.data === "string") {
        dispatchPayload(msg.data, eventName);
      }
    });
  }

  source.onerror = () => {
    if (closed) return;
    if (source.readyState === EventSource.CLOSED) {
      cleanup();
      return;
    }
    handlers.onError?.({
      message: "SSE connection interrupted while streaming Quick Compare telemetry.",
    });
  };

  return cleanup;
}

export const api = {
  // Health
  getHealth: (signal?: AbortSignal) =>
    request<HealthResponse>("/api/health", { signal }),

  // BYOK
  getByokPresets: (signal?: AbortSignal) =>
    request<ByokPresetsResponse>("/api/byok/presets", { signal }),

  getByokStatus: (signal?: AbortSignal) =>
    request<ByokStatusResponse>("/api/byok/status", { signal }),

  saveByokKey: (payload: SaveKeyRequest) =>
    request<SaveKeyResponse>("/api/byok/keys", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  deleteByokKey: (role: SecretRole, storage: KeyDeleteStorage = "all") =>
    request<DeleteKeyResponse>(
      withQuery(`/api/byok/keys/${encodeURIComponent(role)}`, { storage }),
      { method: "DELETE" }
    ),

  testByokConnection: (payload: TestConnectionRequest) =>
    request<TestConnectionResponse>("/api/byok/test", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // BYOT
  listTasks: (signal?: AbortSignal) =>
    request<TasksListResponse>("/api/byot/tasks", { signal }),

  getTaskDetail: (path: string, signal?: AbortSignal) =>
    request<TaskDetailResponse>(withQuery("/api/byot/tasks/detail", { path }), {
      signal,
    }),

  uploadDataset: (file: File, signal?: AbortSignal) =>
    uploadMultipart<UploadDatasetResponse>(
      "/api/byot/upload-dataset",
      file,
      "file",
      undefined,
      signal
    ),

  saveTask: (payload: SaveTaskRequest) =>
    request<SaveTaskResponse>("/api/byot/save", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  validateTask: (payload: ValidateTaskRequest) =>
    request<ValidateTaskResponse>("/api/byot/validate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getRegistries: (signal?: AbortSignal) =>
    request<RegistriesResponse>("/api/byot/registries", { signal }),

  calibrateJudge: (payload: CalibrateRequest | File, threshold?: number) => {
    if (payload instanceof File) {
      return uploadMultipart<CalibrateResponse>(
        "/api/byot/calibrate",
        payload,
        "file",
        threshold !== undefined ? { threshold: String(threshold) } : undefined
      );
    }
    return request<CalibrateResponse>("/api/byot/calibrate", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  // BYOP
  listPapers: (signal?: AbortSignal) =>
    request<PapersListResponse>("/api/byop/papers", { signal }),

  uploadPaper: (file: File, signal?: AbortSignal) =>
    uploadMultipart<PaperUploadResponse>(
      "/api/byop/upload",
      file,
      "file",
      undefined,
      signal
    ),

  fetchPaper: (identifier: string) =>
    request<ByopFetchResponse>("/api/byop/fetch", {
      method: "POST",
      body: JSON.stringify({ identifier }),
    }),

  compilePaper: (payload: PaperCompileRequest) =>
    request<PaperCompileResponse>("/api/byop/compile", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  lockPaperSuite: (payload: PaperLockRequest) =>
    request<PaperLockResponse>("/api/byop/lock", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  // Runs & SSE
  listRuns: (signal?: AbortSignal) =>
    request<RunsListResponse>("/api/runs", { signal }),

  estimateRun: (payload: RunLaunchRequest) =>
    request<CostEstimateResponse>("/api/runs/estimate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  launchRun: (payload: RunLaunchRequest) =>
    request<RunLaunchResponse>("/api/runs", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  resumeRun: (runId: string) =>
    request<RunLaunchResponse>(`/api/runs/${encodeURIComponent(runId)}/resume`, {
      method: "POST",
    }),

  getRunStatus: (runId: string, signal?: AbortSignal) =>
    request<RunStatusResponse>(`/api/runs/${encodeURIComponent(runId)}`, {
      signal,
    }),

  estimateAblationSweep: (payload: AblationSweepRequest) =>
    request<AblationSweepEstimateResponse>("/api/runs/ablate/estimate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  launchAblationSweep: (payload: AblationSweepRequest) =>
    request<AblationSweepLaunchResponse>("/api/runs/ablate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  subscribeRunEvents,

  // Quick Compare Scratchpad
  estimateQuickCompare: (payload: QuickCompareRequest) =>
    request<QuickCompareEstimateResponse>("/api/runs/quick-compare/estimate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  launchQuickCompare: (payload: QuickCompareRequest) =>
    request<QuickCompareLaunchResponse>("/api/runs/quick-compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getQuickCompareStatus: (compareId: string, signal?: AbortSignal) =>
    request<QuickCompareStatusResponse>(
      `/api/runs/quick-compare/${encodeURIComponent(compareId)}`,
      { signal }
    ),

  saveQuickCompareReceipts: (compareId: string) =>
    request<QuickCompareSaveReceiptsResponse>(
      `/api/runs/quick-compare/${encodeURIComponent(compareId)}/save-receipts`,
      { method: "POST" }
    ),

  saveQuickCompareTask: (compareId: string, payload: QuickCompareSaveTaskRequest) =>
    request<QuickCompareSaveTaskResponse>(
      `/api/runs/quick-compare/${encodeURIComponent(compareId)}/save-task`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  subscribeQuickCompareEvents,

  // Receipts & Analytics
  listReceipts: (signal?: AbortSignal) =>
    request<ReceiptsListResponse>("/api/receipts", { signal }),

  getReceipt: (receiptId: string, signal?: AbortSignal) =>
    request<ReceiptDetailResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}`,
      { signal }
    ),

  getReceiptSamples: (
    receiptId: string,
    params?: {
      offset?: number;
      limit?: number;
      q?: string;
      status?: "all" | "passed" | "failed" | "truncated";
      triage_filter?: SingleTriageFilter;
      tag?: string;
      queue?: "needs_human_review" | "critical_harm" | "ungraded" | "stratified_sample";
    },
    signal?: AbortSignal
  ) =>
    request<ReceiptSamplesResponse>(
      withQuery(`/api/receipts/${encodeURIComponent(receiptId)}/samples`, params),
      { signal }
    ),

  setSampleTriage: (receiptId: string, sampleId: string, payload: SampleTriageRequest) =>
    request<SampleTriageResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/samples/${encodeURIComponent(sampleId)}/triage`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      }
    ),

  getTriageSummary: (receiptId: string, signal?: AbortSignal) =>
    request<TriageSummaryResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/triage/summary`,
      { signal }
    ),

  exportReceiptSlice: (receiptId: string, payload: SliceExportRequest) =>
    request<SliceExportResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/export-slice`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  exportCompareSlice: (payload: CompareSliceExportRequest) =>
    request<SliceExportResponse>("/api/compare/export-slice", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  exportTables: (payload: ExportDeliverableRequest) =>
    request<ExportTablesResponse>("/api/exports/tables", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  downloadHtmlReport: (payload: ExportDeliverableRequest) =>
    requestBlob("/api/exports/html", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  downloadReproducibilityBundle: (payload: ExportDeliverableRequest) =>
    requestBlob("/api/exports/bundle", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  discoverLocalEndpoints: (signal?: AbortSignal) =>
    request<LocalDiscoveryResponse>("/api/byok/discover-local", { signal }),

  listStarterTemplates: (signal?: AbortSignal) =>
    request<StartersListResponse>("/api/tasks/starters", { signal }),

  importTask: (payload: TaskImportRequest) =>
    request<TaskImportResponse>("/api/tasks/import", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  verifyReceipt: (receiptId: string) =>
    request<VerifyReceiptResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/verify`,
      { method: "POST" }
    ),

  rescoreReceipt: (receiptId: string, payload: RescoreRequest) =>
    request<RescoreResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/rescore`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  rerunFailedReceipt: (receiptId: string, payload: RerunFailedRequest = {}) =>
    request<RunLaunchResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/rerun-failed`,
      {
        method: "POST",
        body: JSON.stringify(payload),
      }
    ),

  measureNoiseFloor: (payload: NoiseFloorRequest) =>
    request<NoiseFloorResponse>("/api/receipts/noise-floor", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  compareReceipts: (payload: CompareRequest) =>
    request<CompareResponse>("/api/receipts/compare", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runAblation: (payload: AblationRequest) =>
    request<AblationResponse>("/api/receipts/ablation", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  runGate: (payload: GateRequest) =>
    request<GateResponse>("/api/receipts/gate", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getWorkspaceOverview: (signal?: AbortSignal) =>
    request<WorkspaceOverviewResponse>("/api/workspace/overview", { signal }),

  getTaskHealth: (taskId: string, signal?: AbortSignal) =>
    request<TaskHealthResponse>(
      `/api/byot/tasks/${encodeURIComponent(taskId)}/health`,
      { signal }
    ),

  inspectDatasetColumns: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<ColumnInspectResponse>("/api/byot/inspect-columns", {
      method: "POST",
      body: form,
    });
  },

  putSampleReview: (
    receiptId: string,
    sampleId: string,
    payload: { human_verdict: ClinicianVerdict | null; human_note?: string }
  ) =>
    request<ClinicianReviewResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/samples/${encodeURIComponent(sampleId)}/review`,
      {
        method: "PUT",
        body: JSON.stringify(payload),
      }
    ),

  getReceiptCalibration: (receiptId: string, signal?: AbortSignal) =>
    request<ReceiptCalibrationResponse>(
      `/api/receipts/${encodeURIComponent(receiptId)}/calibration`,
      { signal }
    ),
};
