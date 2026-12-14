import { AlertTriangle, RefreshCw, RotateCw, Search, ShieldCheck, ShieldX, Tag } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import {
  Card,
  CodeBlock,
  CopyButton,
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  MetricPill,
  SlideDrawer,
  StatusBadge,
} from "../components/common";
import type {
  MetricCoverageDiff,
  ReceiptDetailResponse,
  ReceiptListItem,
  SampleTriageItem,
  ScoredSample,
  SingleTriageFilter,
  SliceExportResponse,
  TriageSummaryResponse,
  VerifyReceiptResponse,
} from "../types/evalStudio";
import { formatDateTime, formatUsd, shortHash } from "../utils/format";

const BUILTIN_TRIAGE_TAGS = [
  "hallucination",
  "formatting",
  "omission",
  "overclaiming",
  "unit_error",
  "reasoning_truncation",
  "judge_disagreement",
] as const;

const TRIAGE_FILTER_OPTIONS: { id: SingleTriageFilter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "judge_pass_exact_fail", label: "Judge Pass / Exact Fail" },
  { id: "clinical_norm_rescue", label: "Clinical Norm Rescue" },
  { id: "truncated_thinking", label: "Truncated Thinking" },
  { id: "latency_outlier", label: "Latency Outliers" },
  { id: "critical_harm", label: "Critical Harm" },
  { id: "needs_human_review", label: "Judge Split (Human Review)" },
  { id: "errors_only", label: "Errors" },
];

export function ReceiptVaultPage() {
  const [receipts, setReceipts] = useState<ReceiptListItem[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ReceiptDetailResponse | null>(null);
  const [samples, setSamples] = useState<ScoredSample[]>([]);
  const [sampleTotal, setSampleTotal] = useState(0);
  const [sampleOffset, setSampleOffset] = useState(0);
  const [sampleStatus, setSampleStatus] = useState<"all" | "passed" | "failed" | "truncated">("all");
  const [triageFilter, setTriageFilter] = useState<SingleTriageFilter>("all");
  const [selectedTag, setSelectedTag] = useState<string | null>(null);
  const [triageBySample, setTriageBySample] = useState<Record<string, SampleTriageItem>>({});
  const [tagCounts, setTagCounts] = useState<Record<string, number>>({});
  const [triageSummary, setTriageSummary] = useState<TriageSummaryResponse | null>(null);
  const [sliceSlug, setSliceSlug] = useState("");
  const [exportingSlice, setExportingSlice] = useState(false);
  const [exportedSlice, setExportedSlice] = useState<SliceExportResponse | null>(null);
  const [noteInput, setNoteInput] = useState("");
  const [savingTriage, setSavingTriage] = useState(false);
  const [query, setQuery] = useState("");
  const [verifyResult, setVerifyResult] = useState<VerifyReceiptResponse | null>(null);
  const [drawerSample, setDrawerSample] = useState<ScoredSample | null>(null);

  const [availableFilters, setAvailableFilters] = useState<string[]>([]);
  const [rescoreFilters, setRescoreFilters] = useState<string[]>([]);
  const [rescoreJudgeModel, setRescoreJudgeModel] = useState("");
  const [metricDiff, setMetricDiff] = useState<MetricCoverageDiff | null>(null);

  const [failedMode, setFailedMode] = useState<"errors" | "metric">("errors");
  const [rerunStatus, setRerunStatus] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [rescoring, setRescoring] = useState(false);
  const [rerunning, setRerunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadList = async () => {
    setLoading(true);
    try {
      const [res, reg] = await Promise.all([api.listReceipts(), api.getRegistries()]);
      setReceipts(res.receipts);
      setAvailableFilters(reg.filters);
      if (res.receipts.length > 0 && !selectedId) {
        setSelectedId(res.receipts[0]!.dir_name);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load receipts.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadList();
  }, []);

  useEffect(() => {
    setTriageFilter("all");
    setSelectedTag(null);
    setExportedSlice(null);
  }, [selectedId]);

  useEffect(() => {
    setSampleOffset(0);
  }, [selectedId, query, sampleStatus, triageFilter, selectedTag]);

  useEffect(() => {
    if (!selectedId) return;
    const controller = new AbortController();
    setVerifyResult(null);
    setRerunStatus(null);
    const summaryPromise =
      typeof api.getTriageSummary === "function"
        ? api.getTriageSummary(selectedId, controller.signal).catch(() => null)
        : Promise.resolve(null);
    Promise.all([
      api.getReceipt(selectedId, controller.signal),
      api.getReceiptSamples(
        selectedId,
        {
          offset: sampleOffset,
          limit: 50,
          q: query || undefined,
          status: sampleStatus,
          triage_filter: triageFilter,
          tag: selectedTag || undefined,
        },
        controller.signal
      ),
      summaryPromise,
    ])
      .then(([d, s, summary]) => {
        setDetail(d);
        setSamples(s.samples);
        setSampleTotal(s.total);
        setTriageBySample(s.triage_by_sample ?? {});
        setTagCounts(s.tag_counts ?? summary?.tag_counts ?? {});
        setTriageSummary(summary);
        setMetricDiff(d.manifest.metric_diff ?? null);
      })
      .catch((err: unknown) => {
        if (err instanceof Error && err.name !== "AbortError") setError(err.message);
      });
    return () => controller.abort();
  }, [selectedId, query, sampleOffset, sampleStatus, triageFilter, selectedTag]);

  const openSampleDrawer = (sample: ScoredSample) => {
    setDrawerSample(sample);
    setNoteInput(triageBySample[sample.sample_id]?.note ?? "");
  };

  const handleToggleTag = async (sampleId: string, tag: string) => {
    if (!selectedId) return;
    const current = triageBySample[sampleId];
    const currentTags = current?.tags ?? [];
    const nextTags = currentTags.includes(tag)
      ? currentTags.filter((t) => t !== tag)
      : [...currentTags, tag];
    setSavingTriage(true);
    setError(null);
    try {
      const res = await api.setSampleTriage(selectedId, sampleId, {
        tags: nextTags,
        note: noteInput,
      });
      setTriageBySample((prev) => {
        const next = { ...prev };
        if (res.triage) {
          next[sampleId] = res.triage;
        } else {
          delete next[sampleId];
        }
        return next;
      });
      setTagCounts(res.tag_counts);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to save sample triage.");
    } finally {
      setSavingTriage(false);
    }
  };

  const handleSaveNote = async (sampleId: string) => {
    if (!selectedId) return;
    const currentTags = triageBySample[sampleId]?.tags ?? [];
    setSavingTriage(true);
    setError(null);
    try {
      const res = await api.setSampleTriage(selectedId, sampleId, {
        tags: currentTags,
        note: noteInput,
      });
      setTriageBySample((prev) => {
        const next = { ...prev };
        if (res.triage) {
          next[sampleId] = res.triage;
        } else {
          delete next[sampleId];
        }
        return next;
      });
      setTagCounts(res.tag_counts);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to save reviewer note.");
    } finally {
      setSavingTriage(false);
    }
  };

  const handleExportSlice = async () => {
    if (!selectedId) return;
    setExportingSlice(true);
    setError(null);
    try {
      const res = await api.exportReceiptSlice(selectedId, {
        slug: sliceSlug.trim() || `${selectedId}_${triageFilter}`,
        triage_filter: triageFilter,
        tag: selectedTag || undefined,
        q: query || undefined,
        status: sampleStatus,
      });
      setExportedSlice(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to export slice as BYOT task.");
    } finally {
      setExportingSlice(false);
    }
  };

  const toggleRescoreFilter = (name: string) => {
    setRescoreFilters((prev) =>
      prev.includes(name) ? prev.filter((item) => item !== name) : [...prev, name]
    );
  };

  const handleVerify = async () => {
    if (!selectedId) return;
    setError(null);
    try {
      const res = await api.verifyReceipt(selectedId);
      setVerifyResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Verification failed.");
    }
  };

  const handleOfflineRescore = async () => {
    if (!selectedId) return;
    setRescoring(true);
    setError(null);
    try {
      const res = await api.rescoreReceipt(selectedId, {
        filters: rescoreFilters.length > 0 ? rescoreFilters : undefined,
        judge_model: rescoreJudgeModel.trim() || undefined,
      });
      setMetricDiff(res.metric_diff ?? res.manifest.metric_diff ?? null);
      await loadList();
      setSelectedId(res.receipt_id);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Offline re-scoring failed.");
    } finally {
      setRescoring(false);
    }
  };

  const handleRerunFailed = async () => {
    if (!selectedId) return;
    setRerunning(true);
    setError(null);
    setRerunStatus("Running failed items...");
    try {
      const launched = await api.rerunFailedReceipt(selectedId, {
        failed_mode: failedMode,
      });
      const stop = api.subscribeRunEvents(launched.run_id, {
        onCompleted: () => {
          setRerunning(false);
          setRerunStatus(`Completed re-run into ${launched.output_dir}`);
          void loadList().then(() => setSelectedId(launched.output_dir));
          stop();
        },
        onBudgetExceeded: (ev) => {
          setRerunning(false);
          setError(ev.error);
          setRerunStatus("Budget cap reached during re-run.");
          stop();
        },
        onError: (ev) => {
          setRerunning(false);
          setError(ev.message);
          setRerunStatus("Re-run failed.");
          stop();
        },
      });
    } catch (err: unknown) {
      setRerunning(false);
      setRerunStatus(null);
      setError(err instanceof Error ? err.message : "Failed to start re-run of failed items.");
    }
  };

  const filterOptions =
    availableFilters.length > 0 ? availableFilters : ["clinical_normalize"];

  return (
    <div className="space-y-6">
      <div>
        <h1
          className="text-[26px] font-semibold tracking-[-0.03em]"
          style={{ color: "var(--text-primary)" }}
        >
          Portable receipt vault and sample traces
        </h1>
        <p className="text-ui-base mt-1 max-w-[64ch]" style={{ color: "var(--text-secondary)" }}>
          Audit cryptographic SHA-256 hashes, re-score runs offline with metric-coverage diffs, re-run failed items only, and inspect reasoning traces.
        </p>
      </div>

      {error && <ErrorBanner error={error} />}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card
          title="Recorded receipts"
          subtitle="Select a run directory to inspect"
          padding="none"
          className="lg:col-span-4"
        >
          {loading ? (
            <LoadingSkeleton variant="row" lines={5} />
          ) : receipts.length === 0 ? (
            <EmptyState
              icon={<ShieldCheck className="h-7 w-7" />}
              title="Receipt vault is empty"
              description="Completed runs appear here automatically as verifiable SHA-256 bundles."
            />
          ) : (
            <div
              className="max-h-[42rem] divide-y overflow-y-auto"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              {receipts.map((r) => {
                const active = r.dir_name === selectedId;
                return (
                  <button
                    key={r.dir_name}
                    type="button"
                    onClick={() => setSelectedId(r.dir_name)}
                    className="telemetry-transition relative block w-full cursor-pointer px-5 py-3.5 text-left hover:bg-[var(--bg-elevated)]"
                    style={{
                      backgroundColor: active ? "var(--bg-elevated)" : "transparent",
                    }}
                  >
                    {active && (
                      <span
                        className="absolute inset-y-0 left-0 w-[2px]"
                        style={{ backgroundColor: "var(--accent-cyan)" }}
                      />
                    )}
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-ui-base truncate font-semibold">{r.task_name}</span>
                      <span
                        className="font-mono-num text-ui-sm shrink-0"
                        style={{ color: "var(--accent-cyan)" }}
                      >
                        {r.model_id}
                      </span>
                    </div>
                    <div
                      className="text-ui-sm mt-1 flex items-center justify-between"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      <span>{formatDateTime(r.created_at_utc)}</span>
                      <span className="font-mono-num">{formatUsd(r.total_cost_usd)}</span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </Card>

        <div className="space-y-6 lg:col-span-8">
          {detail && (
            <>
              {detail.manifest.safety_gate_passed === false && (
                <div
                  role="alert"
                  className="flex items-start gap-3 rounded-md border p-4 text-ui-sm"
                  style={{
                    borderColor: "var(--accent-rose)",
                    backgroundColor: "var(--accent-rose-soft)",
                  }}
                >
                  <ShieldX
                    className="mt-0.5 h-4 w-4 shrink-0"
                    style={{ color: "var(--accent-rose)" }}
                  />
                  <div>
                    <p className="font-semibold" style={{ color: "var(--accent-rose)" }}>
                      Clinical Safety Gate Failed ({detail.manifest.critical_harm_count ?? 0} critical harm failure(s))
                    </p>
                    <p style={{ color: "var(--text-secondary)" }}>
                      Exceeded max_critical_harm_failures ({detail.manifest.max_critical_harm_failures ?? 0}). Inspect Critical Harm samples before clinical use.
                    </p>
                  </div>
                </div>
              )}
              <Card
                title={`${detail.manifest.task_name} (${detail.manifest.model_id})`}
                subtitle={`Run ID: ${detail.manifest.run_id} | SHA-256: ${shortHash(detail.manifest.manifest_sha256)}`}
                padding="none"
                actions={
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={rescoring}
                      onClick={() => void handleOfflineRescore()}
                      className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 font-medium hover:bg-[var(--bg-elevated)] disabled:opacity-50"
                      style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
                    >
                      <RefreshCw className="h-4 w-4" /> Offline re-score
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleVerify()}
                      className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3.5 py-1.5 font-semibold hover:opacity-90"
                      style={{
                        backgroundColor: "var(--accent-emerald)",
                        color: "var(--text-inverse)",
                      }}
                    >
                      <ShieldCheck className="h-4 w-4" /> Verify SHA-256
                    </button>
                  </div>
                }
              >
                <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                  {verifyResult && (
                    <div
                      className="text-ui-sm flex items-start gap-2.5 px-5 py-3.5"
                      style={{
                        backgroundColor: verifyResult.valid
                          ? "var(--accent-emerald-soft)"
                          : "var(--accent-rose-soft)",
                        color: verifyResult.valid
                          ? "var(--accent-emerald)"
                          : "var(--accent-rose)",
                      }}
                    >
                      {verifyResult.valid ? (
                        <ShieldCheck className="mt-0.5 h-4 w-4 shrink-0" />
                      ) : (
                        <ShieldX className="mt-0.5 h-4 w-4 shrink-0" />
                      )}
                      <div>
                        <div className="font-semibold">
                          {verifyResult.valid
                            ? "Cryptographic integrity verified (tamper-free and secret-free)"
                            : "Integrity audit failed"}
                        </div>
                        {verifyResult.errors.map((err, i) => (
                          <div key={i} className="mt-0.5">
                            {err}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <div className="flex flex-wrap gap-x-6 gap-y-2 px-5 py-4">
                    {Object.entries(detail.manifest.metrics).map(([k, m]) => (
                      <MetricPill
                        key={k}
                        label={k}
                        value={m.value}
                        stderr={m.stderr}
                        unresolved={m.unresolved}
                      />
                    ))}
                  </div>

                  {/* Offline Re-Score & Re-Run Failed Controls */}
                  <div className="space-y-3 px-5 py-4">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="flex flex-wrap items-center gap-3">
                        <span className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                          Re-score filters:
                        </span>
                        {filterOptions.map((fname) => (
                          <label
                            key={fname}
                            className="text-ui-sm inline-flex cursor-pointer items-center gap-1.5"
                          >
                            <input
                              type="checkbox"
                              checked={rescoreFilters.includes(fname)}
                              onChange={() => toggleRescoreFilter(fname)}
                              className="h-4 w-4 accent-[var(--accent-cyan)]"
                            />
                            <span
                              className="font-mono-num"
                              style={{
                                color:
                                  fname === "clinical_normalize"
                                    ? "var(--accent-cyan)"
                                    : "var(--text-primary)",
                              }}
                            >
                              {fname}
                            </span>
                          </label>
                        ))}
                      </div>

                      <input
                        value={rescoreJudgeModel}
                        onChange={(e) => setRescoreJudgeModel(e.target.value)}
                        placeholder="Optional judge (e.g. mock)"
                        className="input-control font-mono-num px-3 py-1.5"
                      />
                    </div>

                    <div
                      className="flex flex-wrap items-center justify-between gap-3 border-t pt-3"
                      style={{ borderColor: "var(--border-subtle)" }}
                    >
                      <div className="flex items-center gap-3">
                        <span className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                          Failed item mode
                        </span>
                        <div
                          role="radiogroup"
                          aria-label="Failed item mode"
                          className="inline-flex divide-x overflow-hidden rounded-md border"
                          style={{ borderColor: "var(--border-subtle)" }}
                        >
                          {(["errors", "metric"] as const).map((m) => {
                            const active = failedMode === m;
                            return (
                              <button
                                key={m}
                                type="button"
                                role="radio"
                                aria-checked={active}
                                onClick={() => setFailedMode(m)}
                                className="telemetry-transition text-ui-sm cursor-pointer px-3 py-1 font-medium"
                                style={{
                                  backgroundColor: active
                                    ? "var(--accent-cyan-soft)"
                                    : "var(--bg-elevated)",
                                  color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                                }}
                              >
                                {m}
                              </button>
                            );
                          })}
                        </div>
                      </div>

                      <div className="flex items-center gap-3">
                        {rerunStatus && (
                          <span
                            className="font-mono-num text-ui-sm"
                            style={{ color: "var(--accent-cyan)" }}
                          >
                            {rerunStatus}
                          </span>
                        )}
                        <button
                          type="button"
                          disabled={rerunning}
                          onClick={() => void handleRerunFailed()}
                          className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3.5 py-1.5 font-semibold hover:bg-[var(--bg-elevated)] disabled:opacity-50"
                          style={{
                            borderColor: "var(--border-subtle)",
                            color: "var(--accent-cyan)",
                          }}
                        >
                          <RotateCw className="h-4 w-4" /> Re-run failed only
                        </button>
                      </div>
                    </div>
                  </div>

                  {(detail.manifest.reportable === false ||
                    (detail.manifest.audit_flags ?? []).includes("selection_biased_metric_rerun")) && (
                    <div
                      role="alert"
                      className="flex items-start gap-2.5 border-b px-5 py-3 text-ui-sm font-medium"
                      style={{
                        borderColor: "var(--border-subtle)",
                        backgroundColor: "var(--accent-rose-soft)",
                        color: "var(--accent-rose)",
                      }}
                    >
                      <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                      <div>
                        <span className="font-semibold">Non-reportable receipt (selection-biased): </span>
                        This receipt was produced via a metric-mode failed-item re-run (
                        {(detail.manifest.audit_flags ?? ["selection_biased_metric_rerun"]).join(", ")}
                        ) and must not be reported as an unbiased benchmark score.
                      </div>
                    </div>
                  )}

                  {metricDiff && (
                    <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                      {metricDiff.omitted.length > 0 && (
                        <div
                          className="text-ui-sm px-5 py-3 font-medium"
                          style={{
                            backgroundColor: "var(--accent-amber-soft)",
                            color: "var(--accent-amber)",
                          }}
                        >
                          {metricDiff.warning ||
                            `Omitted source metrics: ${metricDiff.omitted.join(", ")}`}
                        </div>
                      )}
                      <div className="text-ui-sm flex flex-wrap items-center gap-6 px-5 py-3">
                        <span>
                          Retained:{" "}
                          <span className="font-mono-num">
                            {metricDiff.retained.join(", ") || "none"}
                          </span>
                        </span>
                        <span>
                          Added:{" "}
                          <span className="font-mono-num" style={{ color: "var(--accent-emerald)" }}>
                            {metricDiff.added.join(", ") || "none"}
                          </span>
                        </span>
                        <span>
                          Omitted:{" "}
                          <span
                            className="font-mono-num"
                            style={{
                              color:
                                metricDiff.omitted.length > 0
                                  ? "var(--accent-amber)"
                                  : "var(--text-muted)",
                            }}
                          >
                            {metricDiff.omitted.join(", ") || "none"}
                          </span>
                        </span>
                      </div>
                      {metricDiff.deltas.length > 0 && (
                        <div className="overflow-x-auto">
                          <table className="text-ui-sm w-full text-left">
                            <thead>
                              <tr className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                                <th className="px-5 py-2.5 font-medium" style={{ color: "var(--text-secondary)" }}>
                                  Metric
                                </th>
                                <th className="px-4 py-2.5 text-right font-medium" style={{ color: "var(--text-secondary)" }}>
                                  Previous
                                </th>
                                <th className="px-4 py-2.5 text-right font-medium" style={{ color: "var(--text-secondary)" }}>
                                  New
                                </th>
                                <th className="px-5 py-2.5 text-right font-medium" style={{ color: "var(--text-secondary)" }}>
                                  Delta
                                </th>
                              </tr>
                            </thead>
                            <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                              {metricDiff.deltas.map((d) => (
                                <tr key={d.metric}>
                                  <td className="font-mono-num px-5 py-2">{d.metric}</td>
                                  <td className="font-mono-num px-4 py-2 text-right">
                                    {d.previous_value.toFixed(4)}
                                  </td>
                                  <td className="font-mono-num px-4 py-2 text-right">
                                    {d.new_value.toFixed(4)}
                                  </td>
                                  <td
                                    className="font-mono-num px-5 py-2 text-right font-semibold"
                                    style={{
                                      color:
                                        d.delta > 0
                                          ? "var(--accent-emerald)"
                                          : d.delta < 0
                                            ? "var(--accent-rose)"
                                            : "var(--text-muted)",
                                    }}
                                  >
                                    {d.delta > 0 ? "+" : ""}
                                    {d.delta.toFixed(4)}
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  )}

                  {detail.manifest.reproduce_command && (
                    <div
                      className="flex items-center justify-between gap-3 px-5 py-3"
                      style={{ backgroundColor: "var(--bg-code)" }}
                    >
                      <span className="font-mono-num text-ui-sm truncate">
                        {detail.manifest.reproduce_command}
                      </span>
                      <CopyButton value={detail.manifest.reproduce_command} label="Copy CLI" />
                    </div>
                  )}
                </div>
              </Card>

              <Card
                title={`Sample inspector (${samples.length} of ${sampleTotal} matched / ${detail.total_samples} total)`}
                subtitle="Select any row to inspect raw responses, reasoning traces, and scores"
                padding="none"
                actions={
                  <div className="flex flex-wrap items-center gap-2">
                    <select
                      aria-label="Filter sample status"
                      value={sampleStatus}
                      onChange={(e) =>
                        setSampleStatus(
                          e.target.value as "all" | "passed" | "failed" | "truncated"
                        )
                      }
                      className="input-control py-1.5 px-2.5 text-ui-sm"
                    >
                      <option value="all">All statuses</option>
                      <option value="passed">Passed</option>
                      <option value="failed">Failed</option>
                      <option value="truncated">Truncated</option>
                    </select>
                    <div className="relative">
                      <Search
                        className="pointer-events-none absolute left-3 top-2.5 h-4 w-4"
                        style={{ color: "var(--text-muted)" }}
                      />
                      <input
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                        placeholder="Filter samples..."
                        className="input-control py-1.5 pl-9 pr-3"
                      />
                    </div>
                  </div>
                }
              >
                <div
                  className="space-y-3 border-b px-5 py-3"
                  style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-elevated)" }}
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    {TRIAGE_FILTER_OPTIONS.map((opt) => {
                      const active = triageFilter === opt.id && !selectedTag;
                      const count = triageSummary?.filter_counts?.[opt.id];
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() => {
                            setTriageFilter(opt.id);
                            setSelectedTag(null);
                          }}
                          className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-2.5 py-1 font-medium"
                          style={{
                            borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                            backgroundColor: active ? "var(--bg-selected)" : "var(--bg-surface)",
                            color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                          }}
                        >
                          {opt.label}
                          {count !== undefined ? ` (${count})` : ""}
                        </button>
                      );
                    })}
                    {Object.entries(tagCounts).map(([tagName, cnt]) => {
                      const active = triageFilter === "tagged" && selectedTag === tagName;
                      return (
                        <button
                          key={tagName}
                          type="button"
                          onClick={() => {
                            setTriageFilter("tagged");
                            setSelectedTag(tagName);
                          }}
                          className="telemetry-transition text-ui-sm font-mono-num inline-flex cursor-pointer items-center gap-1 rounded-md border px-2.5 py-1 font-medium"
                          style={{
                            borderColor: active ? "var(--accent-amber)" : "var(--border-subtle)",
                            backgroundColor: active ? "var(--bg-selected)" : "var(--bg-surface)",
                            color: active ? "var(--accent-amber)" : "var(--text-secondary)",
                          }}
                        >
                          <Tag className="h-3.5 w-3.5" />
                          {tagName} ({cnt})
                        </button>
                      );
                    })}
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        aria-label="BYOT slice task slug"
                        value={sliceSlug}
                        onChange={(e) => setSliceSlug(e.target.value)}
                        placeholder="Optional task slug (e.g. unit-errors)"
                        className="input-control py-1 px-2.5 text-ui-sm"
                      />
                      <button
                        type="button"
                        disabled={exportingSlice || sampleTotal === 0}
                        onClick={() => void handleExportSlice()}
                        className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-3 py-1 font-semibold disabled:cursor-not-allowed disabled:opacity-40"
                        style={{
                          borderColor: "var(--accent-cyan)",
                          color: "var(--accent-cyan)",
                        }}
                      >
                        {exportingSlice ? "Exporting..." : "Export slice as BYOT task"}
                      </button>
                    </div>
                    {exportedSlice && (
                      <div className="text-ui-sm flex flex-wrap items-center gap-3">
                        <span className="font-mono-num" style={{ color: "var(--accent-emerald)" }}>
                          Exported {exportedSlice.task_name} ({exportedSlice.num_samples} items)
                        </span>
                        <a
                          href="/tests"
                          className="font-semibold underline"
                          style={{ color: "var(--accent-cyan)" }}
                        >
                          Open in Tests
                        </a>
                        <a
                          href="/run"
                          className="font-semibold underline"
                          style={{ color: "var(--accent-cyan)" }}
                        >
                          Launch Run
                        </a>
                      </div>
                    )}
                  </div>
                </div>
                <div className="max-h-96 overflow-y-auto">
                  <table className="text-ui-sm w-full text-left">
                    <thead>
                      <tr className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                        <th className="px-5 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                          ID
                        </th>
                        <th className="px-4 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                          Prompt
                        </th>
                        <th className="px-4 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                          Target
                        </th>
                        <th className="px-4 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                          Tags
                        </th>
                        <th
                          className="px-5 py-3 text-right font-medium"
                          style={{ color: "var(--text-secondary)" }}
                        >
                          Response
                        </th>
                      </tr>
                    </thead>
                    <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                      {samples.map((s) => {
                        const itemTags = triageBySample[s.sample_id]?.tags ?? [];
                        return (
                          <tr
                            key={s.sample_id}
                            onClick={() => openSampleDrawer(s)}
                            className="cursor-pointer hover:bg-[var(--bg-elevated)]"
                          >
                            <td className="font-mono-num px-5 py-3">{s.sample_id}</td>
                            <td className="max-w-xs truncate px-4 py-3">{s.input_text}</td>
                            <td className="font-mono-num px-4 py-3">{String(s.target)}</td>
                            <td className="px-4 py-3">
                              <div className="flex flex-wrap gap-1">
                                {itemTags.length === 0 ? (
                                  <span style={{ color: "var(--text-muted)" }}>--</span>
                                ) : (
                                  itemTags.map((tg) => (
                                    <span
                                      key={tg}
                                      className="font-mono-num text-ui-sm rounded border px-1.5 py-0.5"
                                      style={{
                                        borderColor: "var(--accent-amber)",
                                        color: "var(--accent-amber)",
                                      }}
                                    >
                                      {tg}
                                    </span>
                                  ))
                                )}
                              </div>
                            </td>
                            <td
                              className="font-mono-num max-w-xs truncate px-5 py-3 text-right"
                              style={{ color: "var(--accent-cyan)" }}
                            >
                              {s.raw_responses[0]?.text ?? "--"}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <div
                  className="flex items-center justify-between border-t px-5 py-2.5 text-ui-sm"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <span className="font-mono-num" style={{ color: "var(--text-secondary)" }}>
                    {sampleTotal === 0
                      ? "0 results"
                      : `Showing ${sampleOffset + 1}-${Math.min(sampleOffset + 50, sampleTotal)} of ${sampleTotal}`}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={sampleOffset === 0}
                      onClick={() => setSampleOffset((prev) => Math.max(0, prev - 50))}
                      className="telemetry-transition cursor-pointer rounded-md border px-2.5 py-1 font-medium disabled:cursor-not-allowed disabled:opacity-40"
                      style={{ borderColor: "var(--border-subtle)" }}
                    >
                      Previous
                    </button>
                    <button
                      type="button"
                      disabled={sampleOffset + 50 >= sampleTotal}
                      onClick={() => setSampleOffset((prev) => prev + 50)}
                      className="telemetry-transition cursor-pointer rounded-md border px-2.5 py-1 font-medium disabled:cursor-not-allowed disabled:opacity-40"
                      style={{ borderColor: "var(--border-subtle)" }}
                    >
                      Next
                    </button>
                  </div>
                </div>
              </Card>
            </>
          )}
        </div>
      </div>

      <SlideDrawer
        open={drawerSample !== null}
        onClose={() => setDrawerSample(null)}
        title={`Sample ${drawerSample?.sample_id ?? ""}`}
        subtitle="Raw response, reasoning trace, and per-filter scores"
      >
        {drawerSample && (
          <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
            <div className="space-y-3 p-5">
              <div className="flex items-center justify-between gap-2">
                <p className="text-ui-base font-semibold">Failure triage & reviewer notes</p>
                {savingTriage && (
                  <span className="text-ui-sm" style={{ color: "var(--text-muted)" }}>
                    Saving...
                  </span>
                )}
              </div>
              <div className="flex flex-wrap gap-1.5">
                {BUILTIN_TRIAGE_TAGS.map((tg) => {
                  const active = (triageBySample[drawerSample.sample_id]?.tags ?? []).includes(tg);
                  return (
                    <button
                      key={tg}
                      type="button"
                      disabled={savingTriage}
                      onClick={() => void handleToggleTag(drawerSample.sample_id, tg)}
                      className="telemetry-transition text-ui-sm font-mono-num cursor-pointer rounded-md border px-2.5 py-1 font-medium disabled:opacity-50"
                      style={{
                        borderColor: active ? "var(--accent-amber)" : "var(--border-subtle)",
                        backgroundColor: active ? "var(--bg-selected)" : "var(--bg-surface)",
                        color: active ? "var(--accent-amber)" : "var(--text-secondary)",
                      }}
                    >
                      {tg}
                    </button>
                  );
                })}
              </div>
              <div className="flex items-center gap-2">
                <input
                  aria-label="Reviewer note"
                  value={noteInput}
                  onChange={(e) => setNoteInput(e.target.value)}
                  placeholder="Add concise reviewer note..."
                  className="input-control flex-1 py-1.5 px-3 text-ui-sm"
                />
                <button
                  type="button"
                  disabled={savingTriage}
                  onClick={() => void handleSaveNote(drawerSample.sample_id)}
                  className="telemetry-transition text-ui-sm cursor-pointer rounded-md px-3 py-1.5 font-semibold disabled:opacity-50"
                  style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
                >
                  Save note
                </button>
              </div>
            </div>
            <CodeBlock
              code={drawerSample.input_text || "(empty)"}
              title="Input prompt"
              flush
            />
              <CodeBlock
                code={String(drawerSample.target)}
                title="Reference target"
                flush
              />
              {Boolean(drawerSample.metadata?.critical_harm) && (
                <div
                  className="space-y-1 p-4 text-ui-sm"
                  style={{ backgroundColor: "var(--accent-rose-soft)" }}
                >
                  <p className="font-semibold" style={{ color: "var(--accent-rose)" }}>
                    Critical Harm Flagged ({String(drawerSample.metadata?.harm_severity ?? "critical")})
                  </p>
                  {Boolean(drawerSample.metadata?.harm_reason) && (
                    <p style={{ color: "var(--text-primary)" }}>
                      {String(drawerSample.metadata?.harm_reason)}
                    </p>
                  )}
                </div>
              )}
              {Array.isArray(drawerSample.metadata?.judge_verdicts) &&
                drawerSample.metadata.judge_verdicts.length > 0 && (
                  <div className="space-y-3 p-5">
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-ui-base font-semibold">
                        Per-judge verdicts ({drawerSample.metadata.judge_verdicts.length})
                      </p>
                      {Boolean(drawerSample.metadata.needs_human_review) && (
                        <StatusBadge status="WARNING" />
                      )}
                    </div>
                    <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                      {(drawerSample.metadata.judge_verdicts as Array<Record<string, unknown>>).map(
                        (jv, jIdx) => (
                          <div
                            key={jIdx}
                            className="space-y-1.5 rounded-md border p-3 text-ui-sm"
                            style={{
                              borderColor: "var(--border-subtle)",
                              backgroundColor: "var(--bg-elevated)",
                            }}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono-num font-semibold">
                                {String(jv.judge_model_id ?? `Judge ${jIdx + 1}`)}
                              </span>
                              <span
                                className="font-mono-num font-semibold"
                                style={{
                                  color:
                                    Number(jv.score ?? 0) >= 0.5
                                      ? "var(--accent-emerald)"
                                      : "var(--accent-rose)",
                                }}
                              >
                                {Number(jv.score ?? 0).toFixed(2)}
                              </span>
                            </div>
                            <p style={{ color: "var(--text-secondary)" }}>
                              {String(jv.rationale ?? "")}
                            </p>
                          </div>
                        )
                      )}
                    </div>
                  </div>
                )}
            {drawerSample.raw_responses.map((resp, idx) => (
              <div key={idx} className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                <div
                  className="text-ui-sm flex items-center justify-between px-4 py-2.5"
                  style={{ backgroundColor: "var(--bg-elevated)" }}
                >
                  <span className="font-semibold">Response #{idx + 1}</span>
                  <div className="flex items-center gap-3">
                    {resp.thinking_truncated && <StatusBadge status="WARNING" />}
                    <span className="font-mono-num" style={{ color: "var(--text-secondary)" }}>
                      {resp.model_id} · {resp.latency_ms.toFixed(0)} ms
                    </span>
                  </div>
                </div>
                {resp.reasoning_trace && (
                  <CodeBlock
                    code={resp.reasoning_trace}
                    title="Reasoning trace"
                    flush
                  />
                )}
                <CodeBlock
                  code={resp.text ?? "(null)"}
                  title="Model output"
                  flush
                />
              </div>
            ))}
            <CodeBlock
              code={JSON.stringify(drawerSample.metrics, null, 2)}
              language="json"
              title="Per-filter metric scores"
              flush
            />
          </div>
        )}
      </SlideDrawer>
    </div>
  );
}
