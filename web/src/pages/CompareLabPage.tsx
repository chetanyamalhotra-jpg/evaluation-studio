import { AlertTriangle, BarChart3, CheckCircle2, Download, ShieldCheck, XCircle } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import {
  Badge,
  CodeBlock,
  CopyButton,
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  SlideDrawer,
} from "../components/common";
import { AblationsPromptDiffTab } from "../components/compare/AblationsPromptDiffTab";
import { DiffsGateShipTab } from "../components/compare/DiffsGateShipTab";
import { OverviewFrontierTab } from "../components/compare/OverviewFrontierTab";
import { SubgroupsCalibrationTab } from "../components/compare/SubgroupsCalibrationTab";
import { useSafeQueryParams } from "../hooks/useSafeNav";
import type {
  AblationResponse,
  CompareResponse,
  ExportTablesResponse,
  GateResponse,
  PairwiseTriageFilter,
  ReceiptListItem,
  SampleTriageItem,
  SliceExportResponse,
} from "../types/evalStudio";
import { formatMetric } from "../utils/format";

type CompareTab = "overview" | "subgroups" | "ablations" | "diffs";

function triggerBlobDownload(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function CompareLabPage() {
  const { params, setQueryParams } = useSafeQueryParams();
  const [receipts, setReceipts] = useState<ReceiptListItem[]>([]);
  const [includeNonReportable, setIncludeNonReportable] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [baselineId, setBaselineId] = useState<string>("");
  const [selectedMetric, setSelectedMetric] = useState<string>("");
  const [comparison, setComparison] = useState<CompareResponse | null>(null);
  const [ablationResult, setAblationResult] = useState<AblationResponse | null>(null);
  const [loadingList, setLoadingList] = useState(true);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [bootstrapMode, setBootstrapMode] = useState<"auto" | "iid" | "cluster">("auto");
  const [activeTab, setActiveTab] = useState<CompareTab>(() => {
    const t = params.get("tab");
    if (t === "subgroups" || t === "ablations" || t === "diffs") return t;
    if (params.get("view") === "ablation") return "ablations";
    return "overview";
  });

  const [pairFilters, setPairFilters] = useState<Record<string, PairwiseTriageFilter>>({});
  const [pairSliceSlugs, setPairSliceSlugs] = useState<Record<string, string>>({});
  const [pairSliceResults, setPairSliceResults] = useState<Record<string, SliceExportResponse>>({});
  const [exportingPairKey, setExportingPairKey] = useState<string | null>(null);
  const [triageByReceipt, setTriageByReceipt] = useState<
    Record<string, Record<string, SampleTriageItem>>
  >({});

  const [exportDrawerOpen, setExportDrawerOpen] = useState(false);
  const [exportTab, setExportTab] = useState<"markdown" | "latex">("markdown");
  const [exportTablesData, setExportTablesData] = useState<ExportTablesResponse | null>(null);
  const [loadingExportTables, setLoadingExportTables] = useState(false);
  const [downloadingFormat, setDownloadingFormat] = useState<"html" | "zip" | null>(null);

  const [gateDrawerOpen, setGateDrawerOpen] = useState(false);
  const [gateRunning, setGateRunning] = useState(false);
  const [gateResult, setGateResult] = useState<GateResponse | null>(null);
  const [gateCandidateId, setGateCandidateId] = useState("");
  const [gateMaxRegression, setGateMaxRegression] = useState("0.02");
  const [gateMinScore, setGateMinScore] = useState("");
  const [gateMaxHarm, setGateMaxHarm] = useState("0");
  const [gateMaxCost, setGateMaxCost] = useState("");
  const [gateAllowUnreportable, setGateAllowUnreportable] = useState(false);

  const autoRanRef = useRef(false);

  const executeCompare = useCallback(
    async (ids: string[], base: string, mode: "auto" | "iid" | "cluster") => {
      if (ids.length === 0) return;
      setComparing(true);
      setError(null);
      try {
        const res = await api.compareReceipts({
          receipt_ids: ids,
          baseline_id: base || ids[0],
          bootstrap_iters: 1000,
          bootstrap_mode: mode,
        });
        setComparison(res);
        if (typeof api.getReceiptSamples === "function") {
          const uniqueIds = Array.from(
            new Set(res.pairwise.flatMap((p) => [p.baseline_id, p.challenger_id]))
          );
          const entries = await Promise.all(
            uniqueIds.map(async (id) => {
              const sampleRes = await api.getReceiptSamples(id, { limit: 200 }).catch(() => null);
              return [id, sampleRes?.triage_by_sample ?? {}] as const;
            })
          );
          setTriageByReceipt(Object.fromEntries(entries));
        }
      } catch (err: unknown) {
        setError(err instanceof Error ? err.message : "Comparison failed.");
      } finally {
        setComparing(false);
      }
    },
    []
  );

  const executeAblation = useCallback(async () => {
    if (selectedIds.length === 0) return;
    setComparing(true);
    setError(null);
    try {
      const abl = await api.runAblation({
        receipt_ids: selectedIds,
        baseline_id: baselineId || selectedIds[0],
        cluster_by: bootstrapMode === "iid" ? "none" : "auto",
      });
      setAblationResult(abl);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Ablation analysis failed.");
    } finally {
      setComparing(false);
    }
  }, [selectedIds, baselineId, bootstrapMode]);

  useEffect(() => {
    const controller = new AbortController();
    api
      .listReceipts(controller.signal)
      .then((res) => {
        setReceipts(res.receipts);
        const urlRuns = (params.get("runs") ?? "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean);
        const urlBase = params.get("baseline") ?? "";
        const urlCluster = params.get("cluster");
        if (urlCluster === "iid" || urlCluster === "cluster" || urlCluster === "auto") {
          setBootstrapMode(urlCluster);
        }
        if (urlRuns.length > 0) {
          const effBase = urlBase && urlRuns.includes(urlBase) ? urlBase : urlRuns[0] ?? "";
          setSelectedIds(urlRuns);
          setBaselineId(effBase);
          if (!autoRanRef.current) {
            autoRanRef.current = true;
            void executeCompare(urlRuns, effBase, urlCluster === "iid" || urlCluster === "cluster" ? urlCluster : "auto");
          }
          return;
        }
        const reportableList = res.receipts.filter((r) => r.reportable !== false);
        if (reportableList.length >= 2) {
          const initial = reportableList.slice(0, 2).map((r) => r.dir_name);
          setSelectedIds(initial);
          setBaselineId(initial[0] ?? "");
        } else if (reportableList.length === 1) {
          const only = reportableList[0]!.dir_name;
          setSelectedIds([only]);
          setBaselineId(only);
        }
      })
      .catch((err: unknown) => {
        if (err instanceof Error && err.name !== "AbortError") setError(err.message);
      })
      .finally(() => setLoadingList(false));
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (selectedIds.length > 0) {
      setQueryParams({
        runs: selectedIds.join(","),
        baseline: baselineId || null,
        cluster: bootstrapMode !== "auto" ? bootstrapMode : null,
        tab: activeTab,
      });
    }
  }, [selectedIds, baselineId, bootstrapMode, activeTab, setQueryParams]);

  const visibleReceipts = useMemo(
    () =>
      includeNonReportable
        ? receipts
        : receipts.filter((r) => r.reportable !== false),
    [receipts, includeNonReportable]
  );

  const metricOptions = useMemo(() => {
    const keys = new Set<string>();
    for (const r of comparison?.runs ?? []) {
      for (const k of Object.keys(r.metrics)) keys.add(k);
    }
    for (const r of receipts) {
      if (selectedIds.includes(r.dir_name)) {
        for (const k of Object.keys(r.metrics)) keys.add(k);
      }
    }
    return Array.from(keys);
  }, [comparison, receipts, selectedIds]);

  const primaryMetric =
    (selectedMetric && metricOptions.includes(selectedMetric) ? selectedMetric : metricOptions[0]) ??
    "exact_match";

  const selectedHasNonReportable = receipts.some(
    (r) => selectedIds.includes(r.dir_name) && r.reportable === false
  );

  const toggleReceipt = (id: string) => {
    setSelectedIds((prev) => {
      const next = prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id];
      if (!next.includes(baselineId)) setBaselineId(next[0] ?? "");
      return next;
    });
  };

  const openGateDrawer = () => {
    setGateCandidateId(selectedIds.find((id) => id !== baselineId) ?? selectedIds[0] ?? "");
    setGateResult(null);
    setGateDrawerOpen(true);
  };

  const executeGate = async () => {
    const cand = gateCandidateId || selectedIds[0];
    if (!cand) return;
    setGateRunning(true);
    setError(null);
    try {
      const res = await api.runGate({
        candidate_id: cand,
        baseline_id: baselineId && baselineId !== cand ? baselineId : null,
        max_regression: Number.parseFloat(gateMaxRegression) || 0.02,
        min_score: gateMinScore.trim() ? Number.parseFloat(gateMinScore) : null,
        max_critical_harm: Number.parseInt(gateMaxHarm, 10) || 0,
        max_cost_usd: gateMaxCost.trim() ? Number.parseFloat(gateMaxCost) : null,
        allow_unreportable: gateAllowUnreportable,
      });
      setGateResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "CI Gate evaluation failed.");
    } finally {
      setGateRunning(false);
    }
  };

  const openExportPack = async () => {
    if (selectedIds.length === 0) return;
    setExportDrawerOpen(true);
    setLoadingExportTables(true);
    setError(null);
    try {
      const res = await api.exportTables({
        receipt_ids: selectedIds,
        baseline_id: baselineId || selectedIds[0] || undefined,
        include_unreportable: includeNonReportable,
        bootstrap_mode: bootstrapMode,
      });
      setExportTablesData(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to generate comparison tables.");
    } finally {
      setLoadingExportTables(false);
    }
  };

  const handleDownloadHtml = async () => {
    if (selectedIds.length === 0) return;
    setDownloadingFormat("html");
    setError(null);
    try {
      const blob = await api.downloadHtmlReport({
        receipt_ids: selectedIds,
        baseline_id: baselineId || selectedIds[0] || undefined,
        include_unreportable: includeNonReportable,
        bootstrap_mode: bootstrapMode,
      });
      triggerBlobDownload(blob, "evaluation-studio-report.html");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to download standalone HTML report.");
    } finally {
      setDownloadingFormat(null);
    }
  };

  const handleDownloadBundle = async () => {
    if (selectedIds.length === 0) return;
    setDownloadingFormat("zip");
    setError(null);
    try {
      const blob = await api.downloadReproducibilityBundle({
        receipt_ids: selectedIds,
        baseline_id: baselineId || selectedIds[0] || undefined,
        include_unreportable: includeNonReportable,
        bootstrap_mode: bootstrapMode,
      });
      triggerBlobDownload(blob, "evaluation-studio-reproducibility-bundle.zip");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to download reproducibility bundle.");
    } finally {
      setDownloadingFormat(null);
    }
  };

  const handleExportPairSlice = async (
    pairKey: string,
    baseline: string,
    challenger: string,
    metric: string,
    pairwiseFilter: PairwiseTriageFilter
  ) => {
    setExportingPairKey(pairKey);
    setError(null);
    try {
      const res = await api.exportCompareSlice({
        baseline_id: baseline,
        challenger_id: challenger,
        slug:
          (pairSliceSlugs[pairKey] ?? "").trim() || `${baseline}_vs_${challenger}_${pairwiseFilter}`,
        metric,
        pairwise_filter: pairwiseFilter,
      });
      setPairSliceResults((prev) => ({ ...prev, [pairKey]: res }));
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to export comparison slice.");
    } finally {
      setExportingPairKey(null);
    }
  };

  if (loadingList) {
    return <LoadingSkeleton lines={5} />;
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-[26px] font-semibold tracking-[-0.03em]" style={{ color: "var(--text-primary)" }}>
          Compare lab and statistical analytics
        </h1>
        <p className="text-ui-base mt-1 max-w-[68ch]" style={{ color: "var(--text-secondary)" }}>
          Pareto frontiers, Model x Category subgroups, receipt-linked Rogan-Gladen calibration,
          harness ablations, prompt diffs, and CI gates.
        </p>
      </div>

      {error && <ErrorBanner error={error} onDismiss={() => setError(null)} />}

      {receipts.length === 0 ? (
        <EmptyState
          icon={<BarChart3 className="h-6 w-6" />}
          title="No receipts available to compare"
          description="Run an evaluation or Quick Compare and save verified receipts first."
        />
      ) : (
        <>
          {/* Sticky Liquid Glass Control Strip */}
          <div className="glass-chrome sticky top-14 z-20 space-y-3 rounded-md p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <label className="flex items-center gap-1.5 text-[13px]">
                  <span style={{ color: "var(--text-secondary)" }}>Baseline</span>
                  <select
                    aria-label="Baseline receipt"
                    value={baselineId}
                    onChange={(e) => setBaselineId(e.target.value)}
                    className="input-control px-2.5 py-1 text-[13px]"
                  >
                    {selectedIds.map((id) => (
                      <option key={id} value={id}>
                        {id}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="flex items-center gap-1.5 text-[13px]">
                  <span style={{ color: "var(--text-secondary)" }}>Metric</span>
                  <select
                    aria-label="Primary metric"
                    value={primaryMetric}
                    onChange={(e) => setSelectedMetric(e.target.value)}
                    className="input-control px-2.5 py-1 text-[13px]"
                  >
                    {(metricOptions.length > 0 ? metricOptions : ["exact_match"]).map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                  </select>
                </label>

                <div
                  role="group"
                  aria-label="Cluster bootstrap mode"
                  className="inline-flex divide-x overflow-hidden rounded border"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  {(
                    [
                      { id: "auto", label: "Auto" },
                      { id: "iid", label: "i.i.d." },
                      { id: "cluster", label: "Cluster Bootstrap" },
                    ] as const
                  ).map((m) => {
                    const active = bootstrapMode === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setBootstrapMode(m.id)}
                        className="cursor-pointer px-2.5 py-1 text-[13px] font-medium"
                        style={{
                          backgroundColor: active
                            ? "var(--accent-cyan-soft)"
                            : "var(--bg-surface)",
                          color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                        }}
                      >
                        {m.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={comparing || selectedIds.length === 0}
                  onClick={() => void executeCompare(selectedIds, baselineId, bootstrapMode)}
                  className="cursor-pointer rounded border px-3 py-1.5 text-[13px] font-semibold disabled:opacity-40"
                  style={{
                    backgroundColor: "var(--accent-cyan)",
                    borderColor: "var(--accent-cyan)",
                    color: "var(--text-inverse)",
                  }}
                >
                  {comparing ? "Comparing..." : "Compare selected"}
                </button>
                <button
                  type="button"
                  disabled={selectedIds.length === 0}
                  onClick={() => void openExportPack()}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded border px-3 py-1.5 text-[13px] font-medium disabled:opacity-40"
                  style={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                >
                  <Download className="h-3.5 w-3.5" />
                  Export Pack
                </button>
                <button
                  type="button"
                  disabled={selectedIds.length === 0}
                  onClick={openGateDrawer}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded border px-3 py-1.5 text-[13px] font-medium disabled:opacity-40"
                  style={{
                    backgroundColor: "var(--bg-surface)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                >
                  <ShieldCheck className="h-3.5 w-3.5" />
                  Run CI Gate
                </button>
              </div>
            </div>

            {/* Compact Receipt Picker + Exploratory Toggle */}
            <div className="flex flex-wrap items-center gap-3 border-t pt-2.5 text-[13px]" style={{ borderColor: "var(--border-subtle)" }}>
              <label className="flex cursor-pointer items-center gap-1.5" style={{ color: "var(--text-secondary)" }}>
                <input
                  type="checkbox"
                  checked={includeNonReportable}
                  onChange={(e) => setIncludeNonReportable(e.target.checked)}
                  className="h-4 w-4 accent-[var(--accent-cyan)]"
                />
                <span>Include non-reportable / exploratory runs</span>
              </label>

              <div className="flex flex-wrap items-center gap-2">
                {visibleReceipts.map((r) => {
                  const checked = selectedIds.includes(r.dir_name);
                  const prim = Object.values(r.metrics)[0];
                  return (
                    <label
                      key={r.dir_name}
                      className="flex cursor-pointer items-center gap-1.5 rounded border px-2.5 py-1"
                      style={{
                        backgroundColor: checked ? "var(--accent-cyan-soft)" : "var(--bg-surface)",
                        borderColor: checked ? "var(--accent-cyan)" : "var(--border-subtle)",
                        color: "var(--text-primary)",
                      }}
                    >
                      <input
                        type="checkbox"
                        aria-label={`Include ${r.dir_name}`}
                        checked={checked}
                        onChange={() => toggleReceipt(r.dir_name)}
                        className="h-3.5 w-3.5 accent-[var(--accent-cyan)]"
                      />
                      <span className="font-semibold">{r.model_id}</span>
                      <span className="font-mono-num" style={{ color: "var(--text-muted)" }}>
                        {r.dir_name}
                        {prim ? ` (${formatMetric(prim.value)})` : ""}
                      </span>
                      {r.safety_gate_passed === false && (
                        <Badge variant="rose">
                          {`SAFETY GATE FAILED (${r.critical_harm_count ?? 0} critical)`}
                        </Badge>
                      )}
                    </label>
                  );
                })}
              </div>
            </div>

            {/* 4 Progressive Tabs */}
            <div
              role="tablist"
              aria-label="Compare lab views"
              className="flex flex-wrap gap-1 border-t pt-2.5"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              {(
                [
                  { id: "overview", label: "Overview & Frontier" },
                  { id: "subgroups", label: "Subgroups & Calibration" },
                  { id: "ablations", label: "Harness Ablation & Prompt Diff" },
                  { id: "diffs", label: "Diffs, Gate & Ship" },
                ] as const
              ).map((t) => {
                const active = activeTab === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    onClick={() => setActiveTab(t.id)}
                    className="cursor-pointer rounded border px-3 py-1.5 text-[13px] font-semibold"
                    style={{
                      backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-surface)",
                      borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                      color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                    }}
                  >
                    {t.label}
                  </button>
                );
              })}
            </div>
          </div>

          {activeTab === "overview" && (
            <OverviewFrontierTab comparison={comparison} primaryMetric={primaryMetric} />
          )}
          {activeTab === "subgroups" && (
            <SubgroupsCalibrationTab comparison={comparison} primaryMetric={primaryMetric} />
          )}
          {activeTab === "ablations" && (
            <AblationsPromptDiffTab
              ablationResult={ablationResult}
              fallbackDiffs={comparison?.prompt_rubric_diffs}
              comparing={comparing}
              onRunAblation={() => void executeAblation()}
            />
          )}
          {activeTab === "diffs" && (
            <DiffsGateShipTab
              comparison={comparison}
              pairFilters={pairFilters}
              setPairFilters={setPairFilters}
              pairSliceSlugs={pairSliceSlugs}
              setPairSliceSlugs={setPairSliceSlugs}
              pairSliceResults={pairSliceResults}
              exportingPairKey={exportingPairKey}
              triageByReceipt={triageByReceipt}
              onExportPairSlice={(pk, b, c, m, f) => void handleExportPairSlice(pk, b, c, m, f)}
              onOpenExportPack={() => void openExportPack()}
              onOpenGateDrawer={openGateDrawer}
            />
          )}
        </>
      )}

      {/* CI Regression Gate Drawer */}
      <SlideDrawer
        open={gateDrawerOpen}
        onClose={() => setGateDrawerOpen(false)}
        title="CI Regression Gate"
        subtitle="5-check integrity, selection-bias, safety, budget, and non-inferiority gate"
      >
        <div className="space-y-4 p-5">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="text-ui-sm block space-y-1">
              <span style={{ color: "var(--text-secondary)" }}>Candidate receipt</span>
              <select
                value={gateCandidateId}
                onChange={(e) => setGateCandidateId(e.target.value)}
                className="input-control w-full px-3 py-2"
              >
                {selectedIds.map((id) => (
                  <option key={id} value={id}>
                    {id}
                  </option>
                ))}
              </select>
            </label>
            <label className="text-ui-sm block space-y-1">
              <span style={{ color: "var(--text-secondary)" }}>Max regression</span>
              <input
                value={gateMaxRegression}
                onChange={(e) => setGateMaxRegression(e.target.value)}
                className="input-control font-mono-num w-full px-3 py-2"
              />
            </label>
            <label className="text-ui-sm block space-y-1">
              <span style={{ color: "var(--text-secondary)" }}>Min score floor (optional)</span>
              <input
                value={gateMinScore}
                onChange={(e) => setGateMinScore(e.target.value)}
                placeholder="e.g. 0.75"
                className="input-control font-mono-num w-full px-3 py-2"
              />
            </label>
            <label className="text-ui-sm block space-y-1">
              <span style={{ color: "var(--text-secondary)" }}>Max critical harm</span>
              <input
                value={gateMaxHarm}
                onChange={(e) => setGateMaxHarm(e.target.value)}
                className="input-control font-mono-num w-full px-3 py-2"
              />
            </label>
            <label className="text-ui-sm block space-y-1">
              <span style={{ color: "var(--text-secondary)" }}>Max cost USD (optional)</span>
              <input
                value={gateMaxCost}
                onChange={(e) => setGateMaxCost(e.target.value)}
                placeholder="e.g. 5.00"
                className="input-control font-mono-num w-full px-3 py-2"
              />
            </label>
            <label className="text-ui-sm flex items-center gap-2 pt-5">
              <input
                type="checkbox"
                checked={gateAllowUnreportable}
                onChange={(e) => setGateAllowUnreportable(e.target.checked)}
                className="h-4 w-4 accent-[var(--accent-cyan)]"
              />
              <span>Allow unreportable receipts</span>
            </label>
          </div>

          <button
            type="button"
            disabled={gateRunning || !gateCandidateId}
            onClick={() => void executeGate()}
            className="text-ui-base inline-flex cursor-pointer items-center gap-2 rounded-md px-4 py-2 font-semibold hover:opacity-90 disabled:opacity-50"
            style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
          >
            <ShieldCheck className="h-4 w-4" />
            {gateRunning ? "Evaluating 5 checks..." : "Evaluate CI Gate"}
          </button>

          {gateResult && (
            <div className="space-y-4">
              <div
                className="flex items-center justify-between rounded-md border p-3.5 text-[14px] font-semibold"
                style={{
                  borderColor: gateResult.passed ? "var(--accent-emerald)" : "var(--accent-rose)",
                  color: gateResult.passed ? "var(--accent-emerald)" : "var(--accent-rose)",
                }}
              >
                <span>
                  Verdict: {gateResult.passed ? "PASS" : "FAIL"} (exit {gateResult.exit_code})
                </span>
                <span className="font-mono-num text-[13px]">{gateResult.metric}</span>
              </div>

              <div className="divide-y rounded-md border" style={{ borderColor: "var(--border-subtle)" }}>
                {gateResult.checks.map((chk) => (
                  <div key={chk.name} className="flex items-start gap-2.5 p-3 text-[13px]">
                    {chk.passed ? (
                      <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" style={{ color: "var(--accent-emerald)" }} />
                    ) : (
                      <XCircle className="mt-0.5 h-4 w-4 shrink-0" style={{ color: "var(--accent-rose)" }} />
                    )}
                    <div>
                      <p className="font-mono-num font-semibold">{chk.name}</p>
                      <p style={{ color: "var(--text-secondary)" }}>{chk.message}</p>
                    </div>
                  </div>
                ))}
              </div>

              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-ui-sm font-medium">CLI Reproduction Command</span>
                  <CopyButton value={gateResult.cli_command} label="Copy CLI" />
                </div>
                <CodeBlock code={gateResult.cli_command} title="CI Gate CLI" />
              </div>
            </div>
          )}
        </div>
      </SlideDrawer>

      {/* Export Publication Pack Drawer */}
      <SlideDrawer
        open={exportDrawerOpen}
        onClose={() => setExportDrawerOpen(false)}
        title="Export Publication Pack"
        subtitle="Markdown/LaTeX tables, offline HTML report, and OSF reproducibility bundle"
      >
        <div className="space-y-5 p-5">
          {selectedHasNonReportable && (
            <div
              className="flex items-start gap-3 rounded-md border p-3.5 text-ui-sm"
              style={{ borderColor: "var(--accent-rose)", backgroundColor: "var(--bg-elevated)" }}
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" style={{ color: "var(--accent-rose)" }} />
              <div>
                <p className="font-semibold" style={{ color: "var(--accent-rose)" }}>
                  Selection-biased receipt selected (reportable: false)
                </p>
                <p style={{ color: "var(--text-secondary)" }}>
                  {includeNonReportable
                    ? "Exploratory mode is enabled: outputs will include [EXPLORATORY / SELECTION-BIASED] disclosures."
                    : "Non-reportable receipts are excluded by default unless you enable the exploratory toggle."}
                </p>
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={downloadingFormat !== null || selectedIds.length === 0}
              onClick={() => void handleDownloadHtml()}
              className="text-ui-sm inline-flex cursor-pointer items-center gap-2 rounded-md px-3.5 py-2 font-semibold disabled:opacity-40"
              style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
            >
              <Download className="h-4 w-4" />
              {downloadingFormat === "html" ? "Generating HTML..." : "Download Standalone HTML Report"}
            </button>
            <button
              type="button"
              disabled={downloadingFormat !== null || selectedIds.length === 0}
              onClick={() => void handleDownloadBundle()}
              className="text-ui-sm inline-flex cursor-pointer items-center gap-2 rounded-md border px-3.5 py-2 font-semibold disabled:opacity-40"
              style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
            >
              <Download className="h-4 w-4" />
              {downloadingFormat === "zip" ? "Packaging ZIP..." : "Download Reproducibility Bundle (.zip)"}
            </button>
          </div>

          <div className="space-y-3 border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setExportTab("markdown")}
                  className="text-ui-sm cursor-pointer rounded-md border px-3 py-1 font-medium"
                  style={{
                    borderColor: exportTab === "markdown" ? "var(--accent-cyan)" : "var(--border-subtle)",
                    backgroundColor: exportTab === "markdown" ? "var(--bg-selected)" : "var(--bg-surface)",
                    color: exportTab === "markdown" ? "var(--accent-cyan)" : "var(--text-secondary)",
                  }}
                >
                  Markdown Table
                </button>
                <button
                  type="button"
                  onClick={() => setExportTab("latex")}
                  className="text-ui-sm cursor-pointer rounded-md border px-3 py-1 font-medium"
                  style={{
                    borderColor: exportTab === "latex" ? "var(--accent-cyan)" : "var(--border-subtle)",
                    backgroundColor: exportTab === "latex" ? "var(--bg-selected)" : "var(--bg-surface)",
                    color: exportTab === "latex" ? "var(--accent-cyan)" : "var(--text-secondary)",
                  }}
                >
                  LaTeX (booktabs)
                </button>
              </div>
              {exportTablesData && (
                <CopyButton
                  value={exportTab === "markdown" ? exportTablesData.markdown : exportTablesData.latex}
                  label={`Copy ${exportTab === "markdown" ? "Markdown" : "LaTeX"}`}
                />
              )}
            </div>

            {loadingExportTables ? (
              <LoadingSkeleton lines={4} />
            ) : exportTablesData ? (
              <>
                {exportTablesData.warnings.length > 0 && (
                  <div
                    className="rounded-md border p-3 text-ui-sm"
                    style={{ borderColor: "var(--accent-amber)", color: "var(--accent-amber)" }}
                  >
                    {exportTablesData.warnings.map((w) => (
                      <p key={w}>{w}</p>
                    ))}
                  </div>
                )}
                <CodeBlock
                  code={exportTab === "markdown" ? exportTablesData.markdown : exportTablesData.latex}
                  title={exportTab === "markdown" ? "Markdown comparison" : "LaTeX booktabs"}
                />
              </>
            ) : (
              <p className="text-ui-sm" style={{ color: "var(--text-secondary)" }}>
                Select one or more receipts to preview publication tables.
              </p>
            )}
          </div>
        </div>
      </SlideDrawer>
    </div>
  );
}
