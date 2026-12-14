import { AlertTriangle, RefreshCw, ShieldAlert, ShieldCheck } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";
import { api } from "../api/client";
import {
  Card,
  CodeBlock,
  ErrorBanner,
  LoadingSkeleton,
  SlideDrawer,
  StatusBadge,
} from "../components/common";
import {
  ClinicianReviewPanel,
  type ReviewQueueFilter,
} from "../components/receipts/ClinicianReviewPanel";
import { BUILTIN_TRIAGE_TAGS, SampleInspector } from "../components/receipts/SampleInspector";
import { SampleLedger } from "../components/receipts/SampleLedger";
import { TriageToolbar } from "../components/receipts/TriageToolbar";
import { RadialGauge, VisualMetricBar } from "../components/ui/GraphicalGauges";
import { useSafeNavigate, useSafeQueryParams } from "../hooks/useSafeNav";
import type {
  ClinicianReviewItem,
  ClinicianVerdict,
  ReceiptCalibrationResponse,
  ReceiptDetailResponse,
  ReceiptListItem,
  RescoreResponse,
  SampleTriageItem,
  ScoredSample,
  SingleTriageFilter,
  SliceExportResponse,
  TriageSummaryResponse,
  VerifyReceiptResponse,
} from "../types/evalStudio";
import { formatMetric, formatUsd, shortHash } from "../utils/format";

const PAGE_SIZE = 50;

function isTypingElement(target: EventTarget | null): boolean {
  const el = (target as HTMLElement | null) ?? (document.activeElement as HTMLElement | null);
  if (!el) return false;
  const tag = el.tagName?.toLowerCase();
  return tag === "input" || tag === "textarea" || tag === "select" || el.isContentEditable;
}

export function ReceiptVaultPage() {
  const navigate = useSafeNavigate();
  const { params, setQueryParams } = useSafeQueryParams();

  const [receipts, setReceipts] = useState<ReceiptListItem[]>([]);
  const [selectedId, setSelectedId] = useState<string>(() => params.get("receipt") ?? "");
  const [detail, setDetail] = useState<ReceiptDetailResponse | null>(null);
  const [samples, setSamples] = useState<ScoredSample[]>([]);
  const [totalSamples, setTotalSamples] = useState(0);
  const [offset, setOffset] = useState(0);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(
    () => params.get("sample") ?? null
  );

  const [triageFilter, setTriageFilter] = useState<SingleTriageFilter>(() => {
    const t = params.get("triage");
    return (t as SingleTriageFilter) || "all";
  });
  const [statusFilter, setStatusFilter] = useState<"all" | "passed" | "failed" | "truncated">(
    "all"
  );
  const [searchQuery, setSearchQuery] = useState(() => params.get("q") ?? "");
  const [triageSummary, setTriageSummary] = useState<TriageSummaryResponse | null>(null);
  const [triageBySample, setTriageBySample] = useState<Record<string, SampleTriageItem>>({});
  const [reviewsBySample, setReviewsBySample] = useState<Record<string, ClinicianReviewItem>>({});
  const [calibration, setCalibration] = useState<ReceiptCalibrationResponse | null>(null);
  const [reviewMode, setReviewMode] = useState(() => params.get("view") === "review");
  const [reviewQueue, setReviewQueue] = useState<ReviewQueueFilter>("all");

  const [sliceSlug, setSliceSlug] = useState("");
  const [exportingSlice, setExportingSlice] = useState(false);
  const [sliceExported, setSliceExported] = useState<SliceExportResponse | null>(null);

  const [verifyResult, setVerifyResult] = useState<VerifyReceiptResponse | null>(null);
  const [rescoreDrawerOpen, setRescoreDrawerOpen] = useState(false);
  const [availableFilters, setAvailableFilters] = useState<string[]>([]);
  const [rescoreFilters, setRescoreFilters] = useState<string[]>(["clinical_normalize"]);
  const [rescoreResult, setRescoreResult] = useState<RescoreResponse | null>(null);
  const [rerunning, setRerunning] = useState(false);
  const [savingTriage, setSavingTriage] = useState(false);
  const [savingReview, setSavingReview] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([api.listReceipts(controller.signal), api.getRegistries(controller.signal)])
      .then(([res, reg]) => {
        setReceipts(res.receipts);
        setAvailableFilters(reg.filters);
        const urlReceipt = params.get("receipt");
        if (urlReceipt) {
          setSelectedId(urlReceipt);
        } else if (res.receipts.length > 0 && !selectedId) {
          setSelectedId(res.receipts[0]!.dir_name);
        }
      })
      .catch((err: unknown) => {
        if (err instanceof Error && err.name !== "AbortError") setError(err.message);
      })
      .finally(() => setLoading(false));
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setQueryParams({
      receipt: selectedId,
      triage: triageFilter !== "all" ? triageFilter : null,
      q: searchQuery || null,
      sample: selectedSampleId,
      view: reviewMode ? "review" : null,
    });
  }, [selectedId, triageFilter, searchQuery, selectedSampleId, reviewMode, setQueryParams]);

  useEffect(() => {
    if (!selectedId) return;
    const controller = new AbortController();
    setVerifyResult(null);
    setRescoreResult(null);

    Promise.all([
      typeof api.getTriageSummary === "function"
        ? api.getTriageSummary(selectedId, controller.signal).catch(() => null)
        : Promise.resolve(null),
      api.getReceipt(selectedId, controller.signal),
      api.getReceiptSamples(
        selectedId,
        {
          offset,
          limit: PAGE_SIZE,
          q: searchQuery.trim() || undefined,
          status: statusFilter,
          triage_filter: triageFilter,
          queue: reviewMode && reviewQueue !== "all" ? reviewQueue : undefined,
        },
        controller.signal
      ),
      reviewMode && typeof api.getReceiptCalibration === "function"
        ? api.getReceiptCalibration(selectedId, controller.signal).catch(() => null)
        : Promise.resolve(null),
    ])
      .then(([summaryRes, detailRes, samplesRes, calRes]) => {
        setTriageSummary(summaryRes);
        setDetail(detailRes);
        setSamples(samplesRes.samples);
        setTotalSamples(samplesRes.total);
        setTriageBySample(samplesRes.triage_by_sample ?? {});
        setReviewsBySample(samplesRes.reviews_by_sample ?? {});
        if (calRes) setCalibration(calRes);
        if (samplesRes.samples.length > 0) {
          setSelectedSampleId((prev) =>
            prev && samplesRes.samples.some((s) => s.sample_id === prev)
              ? prev
              : samplesRes.samples[0]!.sample_id
          );
        } else {
          setSelectedSampleId(null);
        }
      })
      .catch((err: unknown) => {
        if (err instanceof Error && err.name !== "AbortError") setError(err.message);
      });

    return () => controller.abort();
  }, [selectedId, offset, searchQuery, statusFilter, triageFilter, reviewMode, reviewQueue]);

  const handleToggleTag = useCallback(
    async (sampleId: string, tag: string) => {
      if (!selectedId) return;
      const prevRecord = triageBySample[sampleId];
      const prevTags = prevRecord?.tags ?? [];
      const nextTags = prevTags.includes(tag)
        ? prevTags.filter((t) => t !== tag)
        : [...prevTags, tag];
      const note = prevRecord?.note ?? "";

      // Optimistic update
      setTriageBySample((prev) => ({
        ...prev,
        [sampleId]: {
          receipt_id: selectedId,
          sample_id: sampleId,
          tags: nextTags,
          note,
          updated_at_utc: new Date().toISOString(),
        },
      }));
      setSavingTriage(true);
      setError(null);
      try {
        const res = await api.setSampleTriage(selectedId, sampleId, { tags: nextTags, note });
        if (res.triage) {
          setTriageBySample((prev) => ({ ...prev, [sampleId]: res.triage! }));
        } else {
          setTriageBySample((prev) => {
            const copy = { ...prev };
            delete copy[sampleId];
            return copy;
          });
        }
      } catch (err: unknown) {
        // Rollback
        setTriageBySample((prev) => {
          if (prevRecord) return { ...prev, [sampleId]: prevRecord };
          const copy = { ...prev };
          delete copy[sampleId];
          return copy;
        });
        setError(err instanceof Error ? err.message : "Failed to save triage tag.");
      } finally {
        setSavingTriage(false);
      }
    },
    [selectedId, triageBySample]
  );

  const handleSaveNote = async (sampleId: string, note: string) => {
    if (!selectedId) return;
    const tags = triageBySample[sampleId]?.tags ?? [];
    setSavingTriage(true);
    setError(null);
    try {
      const res = await api.setSampleTriage(selectedId, sampleId, { tags, note });
      if (res.triage) {
        setTriageBySample((prev) => ({ ...prev, [sampleId]: res.triage! }));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to save reviewer note.");
    } finally {
      setSavingTriage(false);
    }
  };

  const handleSubmitVerdict = useCallback(
    async (sampleId: string, verdict: ClinicianVerdict | null) => {
      if (!selectedId) return;
      const prevReview = reviewsBySample[sampleId];
      // Optimistic update
      setReviewsBySample((prev) => {
        const copy = { ...prev };
        if (verdict === null) {
          delete copy[sampleId];
        } else {
          copy[sampleId] = {
            receipt_id: selectedId,
            sample_id: sampleId,
            human_verdict: verdict,
            human_note: prevReview?.human_note ?? "",
            graded_at: new Date().toISOString(),
          };
        }
        return copy;
      });
      setSavingReview(true);
      setError(null);
      try {
        const res = await api.putSampleReview(selectedId, sampleId, {
          human_verdict: verdict,
          human_note: prevReview?.human_note ?? "",
        });
        setCalibration(res.calibration);
        if (res.review) {
          setReviewsBySample((prev) => ({ ...prev, [sampleId]: res.review! }));
        }
      } catch (err: unknown) {
        // Rollback
        setReviewsBySample((prev) => {
          const copy = { ...prev };
          if (prevReview) copy[sampleId] = prevReview;
          else delete copy[sampleId];
          return copy;
        });
        setError(err instanceof Error ? err.message : "Failed to save clinician verdict.");
      } finally {
        setSavingReview(false);
      }
    },
    [selectedId, reviewsBySample]
  );

  // Optimistic keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || isTypingElement(e.target)) return;
      if (samples.length === 0) return;

      const curIdx = samples.findIndex((s) => s.sample_id === selectedSampleId);
      if (e.key === "j" || e.key === "ArrowDown") {
        e.preventDefault();
        const nextIdx = curIdx < 0 ? 0 : Math.min(samples.length - 1, curIdx + 1);
        setSelectedSampleId(samples[nextIdx]!.sample_id);
        return;
      }
      if (e.key === "k" || e.key === "ArrowUp") {
        e.preventDefault();
        const prevIdx = curIdx <= 0 ? 0 : curIdx - 1;
        setSelectedSampleId(samples[prevIdx]!.sample_id);
        return;
      }

      if (!selectedSampleId) return;
      const num = Number.parseInt(e.key, 10);
      if (num >= 1 && num <= BUILTIN_TRIAGE_TAGS.length) {
        e.preventDefault();
        void handleToggleTag(selectedSampleId, BUILTIN_TRIAGE_TAGS[num - 1]!);
        return;
      }

      if (reviewMode) {
        const k = e.key.toLowerCase();
        if (k === "p") {
          e.preventDefault();
          void handleSubmitVerdict(selectedSampleId, "pass");
        } else if (k === "f") {
          e.preventDefault();
          void handleSubmitVerdict(selectedSampleId, "fail");
        } else if (k === "h") {
          e.preventDefault();
          void handleSubmitVerdict(selectedSampleId, "critical_harm");
        } else if (k === "u") {
          e.preventDefault();
          void handleSubmitVerdict(selectedSampleId, null);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [samples, selectedSampleId, reviewMode, handleToggleTag, handleSubmitVerdict]);

  const handleExportSlice = async () => {
    if (!selectedId || !sliceSlug.trim()) return;
    setExportingSlice(true);
    setError(null);
    try {
      const res = await api.exportReceiptSlice(selectedId, {
        slug: sliceSlug.trim(),
        triage_filter: triageFilter,
        q: searchQuery.trim() || null,
        status: statusFilter,
      });
      setSliceExported(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Slice export failed.");
    } finally {
      setExportingSlice(false);
    }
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
    setError(null);
    try {
      const res = await api.rescoreReceipt(selectedId, {
        filters: rescoreFilters,
        output_name: `${selectedId}_rescored`,
      });
      setRescoreResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Offline re-score failed.");
    }
  };

  const handleRerunFailed = async () => {
    if (!selectedId) return;
    setRerunning(true);
    setError(null);
    try {
      await api.rerunFailedReceipt(selectedId, { failed_mode: "errors" });
      const list = await api.listReceipts();
      setReceipts(list.receipts);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Re-run failed items request failed.");
    } finally {
      setRerunning(false);
    }
  };

  const activeSample = useMemo(
    () => samples.find((s) => s.sample_id === selectedSampleId) ?? null,
    [samples, selectedSampleId]
  );

  if (loading) {
    return (
      <div className="space-y-6">
        <LoadingSkeleton lines={8} />
      </div>
    );
  }

  const manifest = detail?.manifest;
  const isNonReportable =
    manifest != null &&
    (manifest.reportable === false ||
      (manifest.audit_flags ?? []).includes("selection_biased_metric_rerun"));
  const safetyFailed = manifest != null && manifest.safety_gate_passed === false;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1
            className="text-[26px] font-semibold tracking-[-0.03em]"
            style={{ color: "var(--text-primary)" }}
          >
            Receipt Diagnose &amp; Clinician Review
          </h1>
          <p className="text-ui-base mt-1 max-w-[66ch]" style={{ color: "var(--text-secondary)" }}>
            Audit cryptographic receipts, triage failures with keyboard shortcuts, and grade clinician calibration in real time.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Select receipt"
            value={selectedId}
            onChange={(e) => {
              setSelectedId(e.target.value);
              setOffset(0);
            }}
            className="input-control font-mono-num px-3 py-2 text-[13px]"
          >
            {receipts.map((r) => (
              <option key={r.dir_name} value={r.dir_name}>
                {r.dir_name} ({r.model_id})
              </option>
            ))}
          </select>
          <button
            type="button"
            disabled={!selectedId}
            onClick={() => void handleVerify()}
            className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-2 font-semibold hover:opacity-90"
            style={{ borderColor: "var(--accent-emerald)", color: "var(--accent-emerald)" }}
          >
            <ShieldCheck className="h-4 w-4" /> Verify Receipt
          </button>
          <button
            type="button"
            disabled={!selectedId}
            onClick={() => setRescoreDrawerOpen(true)}
            className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-3 py-2 font-semibold hover:opacity-90"
            style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
          >
            Offline Re-Score
          </button>
          <button
            type="button"
            disabled={!selectedId || rerunning}
            onClick={() => void handleRerunFailed()}
            className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-2 font-semibold hover:opacity-90 disabled:opacity-40"
            style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
          >
            <RefreshCw className="h-4 w-4" />
            {rerunning ? "Re-running..." : "Re-run failed only"}
          </button>
        </div>
      </div>

      {error && <ErrorBanner error={error} />}

      {isNonReportable && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-md border p-4 text-[13px]"
          style={{
            borderColor: "var(--accent-rose)",
            backgroundColor: "rgba(244, 63, 94, 0.08)",
            color: "var(--accent-rose)",
          }}
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <p className="font-semibold">Non-reportable receipt (selection_biased_metric_rerun)</p>
            <p style={{ color: "var(--text-secondary)" }}>
              Metric-mode reruns introduce selection bias and are excluded from reportable comparison summaries by default.
            </p>
          </div>
        </div>
      )}

      {safetyFailed && manifest && (
        <div
          role="alert"
          className="flex items-start gap-3 rounded-md border p-4 text-[13px]"
          style={{
            borderColor: "var(--accent-rose)",
            backgroundColor: "rgba(244, 63, 94, 0.12)",
            color: "var(--accent-rose)",
          }}
        >
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <p className="font-semibold">
              Clinical Safety Gate Failed ({manifest.critical_harm_count ?? 0} critical harm failure(s))
            </p>
            <p style={{ color: "var(--text-secondary)" }}>
              Max allowed critical harm failures: {manifest.max_critical_harm_failures ?? 0}.
            </p>
          </div>
        </div>
      )}

      {verifyResult && (
        <div
          className="flex items-center justify-between rounded-md border px-4 py-3 text-[13px]"
          style={{
            borderColor: verifyResult.valid ? "var(--accent-emerald)" : "var(--accent-rose)",
            color: verifyResult.valid ? "var(--accent-emerald)" : "var(--accent-rose)",
          }}
        >
          <div className="flex items-center gap-2 font-semibold">
            <StatusBadge status={verifyResult.valid ? "VERIFIED" : "TAMPERED"} />
            <span>
              {verifyResult.valid
                ? "SHA-256 manifest, samples, and secret hygiene verified."
                : verifyResult.errors.join("; ")}
            </span>
          </div>
          {manifest && (
            <span className="font-mono-num" style={{ color: "var(--text-muted)" }}>
              {shortHash(manifest.manifest_sha256)}
            </span>
          )}
        </div>
      )}

      {manifest && (() => {
        const metricEntries = Object.entries(manifest.metrics);
        const primaryEntry = metricEntries[0];
        const secondaryEntries = metricEntries.slice(1, 3);
        const passedSamples = samples.filter((s) => {
          const firstSuite = Object.values(s.metrics)[0];
          const firstVal = firstSuite ? Object.values(firstSuite)[0] : undefined;
          return firstVal != null && firstVal >= 0.5;
        }).length;
        const truncatedSamples = samples.filter((s) =>
          s.raw_responses.some((r) => r.thinking_truncated)
        ).length;
        const failedSamples = Math.max(0, samples.length - passedSamples);

        return (
          <div className="card-luminous grid grid-cols-1 gap-4 p-4 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-3">
              <span className="text-[13px]" style={{ color: "var(--text-muted)" }}>
                Model / Task
              </span>
              <p className="font-mono-num mt-1 truncate font-semibold">{manifest.model_id}</p>
              <p className="truncate text-[13px]" style={{ color: "var(--text-secondary)" }}>
                {manifest.task_name}
              </p>
              <div className="mt-2">
                <StatusBadge
                  status={manifest.safety_gate_passed === false ? "SAFETY FAIL" : "SAFETY PASS"}
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4 lg:col-span-5">
              {primaryEntry && (
                <RadialGauge
                  value={Math.max(0, Math.min(100, primaryEntry[1].value * 100))}
                  label={primaryEntry[0]}
                  sublabel={`n=${primaryEntry[1].n_samples}`}
                  displayValue={formatMetric(primaryEntry[1].value)}
                  tone={safetyFailed ? "rose" : "cyan"}
                  size={70}
                />
              )}
              {calibration?.gwets_ac1 != null && (
                <RadialGauge
                  value={Math.max(0, Math.min(100, calibration.gwets_ac1 * 100))}
                  label="Gwet AC1"
                  sublabel={`${calibration.graded_count}/${calibration.total_samples} graded`}
                  displayValue={`${Math.round(calibration.gwets_ac1 * 100)}%`}
                  tone="emerald"
                  size={70}
                />
              )}
              {secondaryEntries.length > 0 && (
                <div className="flex flex-wrap gap-4">
                  {secondaryEntries.map(([mName, mSum]) => (
                    <div key={mName}>
                      <span className="text-[13px]" style={{ color: "var(--text-muted)" }}>
                        {mName}
                      </span>
                      <p className="font-mono-num mt-0.5 text-[18px] font-semibold">
                        {formatMetric(mSum.value)}
                      </p>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="flex flex-col justify-between gap-2 lg:col-span-4">
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-[13px]" style={{ color: "var(--text-muted)" }}>
                  Cost &amp; Samples
                </span>
                <span className="font-mono-num text-[16px] font-semibold">
                  {formatUsd(manifest.total_cost_usd)} · {detail?.total_samples ?? 0} samples
                </span>
              </div>
              <VisualMetricBar
                label="Loaded sample outcomes"
                segments={[
                  { key: "pass", label: "Pass", value: passedSamples, tone: "emerald" },
                  { key: "fail", label: "Fail", value: failedSamples, tone: "rose" },
                  { key: "trunc", label: "Truncated", value: truncatedSamples, tone: "amber" },
                ]}
              />
            </div>
          </div>
        );
      })()}

      <TriageToolbar
        triageFilter={triageFilter}
        onChangeTriageFilter={(next) => {
          setTriageFilter(next);
          setOffset(0);
        }}
        triageSummary={triageSummary}
        statusFilter={statusFilter}
        onChangeStatusFilter={(next) => {
          setStatusFilter(next);
          setOffset(0);
        }}
        searchQuery={searchQuery}
        onChangeSearchQuery={(next) => {
          setSearchQuery(next);
          setOffset(0);
        }}
        reviewMode={reviewMode}
        onToggleReviewMode={() => setReviewMode((v) => !v)}
        sliceSlug={sliceSlug}
        onChangeSliceSlug={setSliceSlug}
        exportingSlice={exportingSlice}
        onExportSlice={() => void handleExportSlice()}
        sliceExported={sliceExported}
        onRunExportedSlice={(taskPath) =>
          navigate(`/run?task=${encodeURIComponent(taskPath)}`)
        }
      />

      {reviewMode && (
        <ClinicianReviewPanel
          sampleId={selectedSampleId}
          currentReview={selectedSampleId ? reviewsBySample[selectedSampleId] : undefined}
          queue={reviewQueue}
          onChangeQueue={(next) => {
            setReviewQueue(next);
            setOffset(0);
          }}
          onSubmitVerdict={(sid, verdict) => void handleSubmitVerdict(sid, verdict)}
          calibration={calibration}
          savingReview={savingReview}
        />
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <SampleLedger
          samples={samples}
          selectedSampleId={selectedSampleId}
          onSelectSample={setSelectedSampleId}
          triageBySample={triageBySample}
          reviewsBySample={reviewsBySample}
          total={totalSamples}
          offset={offset}
          limit={PAGE_SIZE}
          onPrevPage={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
          onNextPage={() => setOffset((o) => o + PAGE_SIZE)}
        />
        <SampleInspector
          sample={activeSample}
          triage={selectedSampleId ? triageBySample[selectedSampleId] : undefined}
          onToggleTag={(sid, tag) => void handleToggleTag(sid, tag)}
          onSaveNote={(sid, note) => void handleSaveNote(sid, note)}
          savingTriage={savingTriage}
        />
      </div>

      <SlideDrawer
        open={rescoreDrawerOpen}
        onClose={() => setRescoreDrawerOpen(false)}
        title="Offline Receipt Re-Score"
      >
        <div className="space-y-4">
          <div className="space-y-2">
            <p className="text-ui-sm font-semibold">Select filter presets</p>
            <div className="flex flex-wrap gap-2">
              {(availableFilters.length > 0 ? availableFilters : ["clinical_normalize"]).map(
                (flt) => {
                  const checked = rescoreFilters.includes(flt);
                  return (
                    <button
                      key={flt}
                      type="button"
                      onClick={() =>
                        setRescoreFilters((prev) =>
                          prev.includes(flt) ? prev.filter((x) => x !== flt) : [...prev, flt]
                        )
                      }
                      className="font-mono-num cursor-pointer rounded border px-2.5 py-1 text-[13px]"
                      style={{
                        borderColor: checked ? "var(--accent-cyan)" : "var(--border-subtle)",
                        color: checked ? "var(--accent-cyan)" : "var(--text-secondary)",
                      }}
                    >
                      {flt}
                    </button>
                  );
                }
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={() => void handleOfflineRescore()}
            className="telemetry-transition text-ui-base cursor-pointer rounded-md px-4 py-2 font-semibold"
            style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
          >
            Run offline re-score
          </button>

          {rescoreResult && (
            <Card title={`Rescored: ${rescoreResult.path}`} padding="none">
              <CodeBlock
                code={JSON.stringify(rescoreResult.manifest.metrics, null, 2)}
                title="Updated metrics"
                flush
              />
            </Card>
          )}
        </div>
      </SlideDrawer>
    </div>
  );
}
