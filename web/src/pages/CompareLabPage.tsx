import { AlertTriangle, BarChart3, Download } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import {
  CategoryBreakdownTable,
  GroupedBarErrorChart,
  PairedDeltaChart,
  ParetoScatterChart,
  RadarProfileChart,
} from "../components/charts/AnalyticsCharts";
import {
  Card,
  CodeBlock,
  CopyButton,
  EmptyState,
  ErrorBanner,
  LoadingSkeleton,
  SlideDrawer,
  StatusBadge,
} from "../components/common";
import type {
  CompareResponse,
  ExportTablesResponse,
  PairwiseTriageFilter,
  ReceiptListItem,
  SampleTriageItem,
  SliceExportResponse,
} from "../types/evalStudio";
import { formatMetric, formatUsd } from "../utils/format";

const PAIRWISE_FILTER_OPTIONS: { id: PairwiseTriageFilter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "model_a_won", label: "Model A Won" },
  { id: "model_b_won", label: "Model B Won" },
  { id: "disagreements", label: "Disagreements" },
  { id: "both_failed", label: "Both Failed" },
];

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
  const [receipts, setReceipts] = useState<ReceiptListItem[]>([]);
  const [includeNonReportable, setIncludeNonReportable] = useState(false);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [baselineId, setBaselineId] = useState<string>("");
  const [comparison, setComparison] = useState<CompareResponse | null>(null);
  const [loadingList, setLoadingList] = useState(true);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState<string | null>(null);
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
  const [bootstrapMode, setBootstrapMode] = useState<"auto" | "iid" | "cluster">("auto");

  useEffect(() => {
    const controller = new AbortController();
    api
      .listReceipts(controller.signal)
      .then((res) => {
        setReceipts(res.receipts);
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

  const toggleReceipt = (id: string) => {
    setSelectedIds((prev) => {
      const next = prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id];
      if (!next.includes(baselineId)) {
        setBaselineId(next[0] ?? "");
      }
      return next;
    });
  };

  const runComparison = async () => {
    if (selectedIds.length === 0) return;
    setComparing(true);
    setError(null);
    try {
      const res = await api.compareReceipts({
        receipt_ids: selectedIds,
        baseline_id: baselineId || selectedIds[0],
        bootstrap_iters: 1000,
        bootstrap_mode: bootstrapMode,
      });
      setComparison(res);
      if (typeof api.getReceiptSamples === "function") {
        const uniqueIds = Array.from(
          new Set(res.pairwise.flatMap((p) => [p.baseline_id, p.challenger_id]))
        );
        const triageEntries = await Promise.all(
          uniqueIds.map(async (id) => {
            const sampleRes = await api.getReceiptSamples(id, { limit: 200 }).catch(() => null);
            return [id, sampleRes?.triage_by_sample ?? {}] as const;
          })
        );
        setTriageByReceipt(Object.fromEntries(triageEntries));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Comparison failed.");
    } finally {
      setComparing(false);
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

  const visibleReceipts = includeNonReportable
    ? receipts
    : receipts.filter((r) => r.reportable !== false);
  const hiddenNonReportableCount = receipts.filter((r) => r.reportable === false).length;
  const hasSelectedNonReportable =
    comparison?.runs.some(
      (r) =>
        r.reportable === false ||
        (r.audit_flags ?? []).includes("selection_biased_metric_rerun")
    ) ?? false;

  const selectedReceipts = receipts.filter((r) => selectedIds.includes(r.dir_name));
  const selectedHasNonReportable =
    hasSelectedNonReportable ||
    selectedReceipts.some(
      (r) =>
        r.reportable === false ||
        (r.audit_flags ?? []).includes("selection_biased_metric_rerun")
    );

  const primaryMetric =
    comparison?.runs[0] ? Object.keys(comparison.runs[0].metrics)[0] ?? "exact_match" : "exact_match";

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1
            className="text-[26px] font-semibold tracking-[-0.03em]"
            style={{ color: "var(--text-primary)" }}
          >
            Statistical model comparison
          </h1>
          <p className="text-ui-base mt-1 max-w-[64ch]" style={{ color: "var(--text-secondary)" }}>
            Compare receipts with 95% confidence intervals, paired bootstrap deltas, McNemar tests, and item-level diffs.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div
            className="inline-flex divide-x overflow-hidden rounded-md border"
            style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-surface)" }}
            role="group"
            aria-label="Bootstrap mode"
          >
            {(
              [
                { id: "auto", label: "Auto" },
                { id: "iid", label: "i.i.d." },
                { id: "cluster", label: "Cluster Bootstrap" },
              ] as const
            ).map((opt) => {
              const active = bootstrapMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setBootstrapMode(opt.id)}
                  className="telemetry-transition text-ui-sm cursor-pointer px-3 py-2 font-medium"
                  style={{
                    backgroundColor: active ? "var(--bg-selected)" : "transparent",
                    color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          <button
            type="button"
            disabled={selectedIds.length === 0}
            onClick={() => void openExportPack()}
            className="telemetry-transition text-ui-base inline-flex cursor-pointer items-center gap-2 rounded-md border px-4 py-2 font-semibold hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
            style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
          >
            <Download className="h-4 w-4" />
            Export Pack
          </button>
          <button
            type="button"
            disabled={selectedIds.length === 0 || comparing}
            onClick={() => void runComparison()}
            className="telemetry-transition text-ui-base cursor-pointer rounded-md px-4 py-2 font-semibold hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-40"
            style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
          >
            {comparing ? "Computing statistics..." : `Compare selected (${selectedIds.length})`}
          </button>
        </div>
      </div>

      {error && <ErrorBanner error={error} />}

      {hasSelectedNonReportable && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-md border px-4 py-3 text-ui-sm font-medium"
          style={{
            borderColor: "var(--accent-rose)",
            backgroundColor: "var(--accent-rose-soft)",
            color: "var(--accent-rose)",
          }}
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <span className="font-semibold">Exploratory comparison warning: </span>
            One or more selected receipts carry{" "}
            <span className="font-mono-num">selection_biased_metric_rerun</span> and are marked
            non-reportable.
          </div>
        </div>
      )}

      <Card
        title="Select receipts and baseline"
        subtitle="Check two or more runs to compare and designate one baseline reference"
        padding="none"
        actions={
          hiddenNonReportableCount > 0 || includeNonReportable ? (
            <label className="text-ui-sm inline-flex cursor-pointer items-center gap-2">
              <input
                type="checkbox"
                checked={includeNonReportable}
                onChange={(e) => {
                  const next = e.target.checked;
                  setIncludeNonReportable(next);
                  if (!next) {
                    const allowed = new Set(
                      receipts.filter((r) => r.reportable !== false).map((r) => r.dir_name)
                    );
                    setSelectedIds((prev) => prev.filter((id) => allowed.has(id)));
                  }
                }}
                className="h-4 w-4 accent-[var(--accent-rose)]"
              />
              <span style={{ color: "var(--text-secondary)" }}>
                Include non-reportable / exploratory runs ({hiddenNonReportableCount})
              </span>
            </label>
          ) : undefined
        }
      >
        {loadingList ? (
          <LoadingSkeleton variant="row" lines={4} />
        ) : receipts.length === 0 ? (
          <EmptyState
            icon={<BarChart3 className="h-7 w-7" />}
            title="No receipts available to compare"
            description="Run at least two evaluations first so statistical comparisons can be computed."
          />
        ) : (
          <div className="overflow-x-auto">
            <table className="text-ui-sm w-full text-left">
              <thead>
                <tr className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                  <th className="w-12 px-5 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                    Include
                  </th>
                  <th className="px-4 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                    Model ID
                  </th>
                  <th className="px-4 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                    Task
                  </th>
                  <th className="px-4 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                    Cost
                  </th>
                  <th
                    className="px-5 py-3 text-right font-medium"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    Baseline
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                {visibleReceipts.map((r) => {
                  const checked = selectedIds.includes(r.dir_name);
                  const isBase = baselineId === r.dir_name;
                  return (
                    <tr
                      key={r.dir_name}
                      style={{
                        backgroundColor: checked ? "var(--bg-elevated)" : "transparent",
                      }}
                    >
                      <td className="px-5 py-3">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleReceipt(r.dir_name)}
                          aria-label={`Include ${r.dir_name}`}
                          className="h-4 w-4 cursor-pointer accent-[var(--accent-cyan)]"
                        />
                      </td>
                      <td className="font-mono-num px-4 py-3 font-medium">
                        <div className="flex flex-wrap items-center gap-2">
                          <span>{r.model_id}</span>
                          {r.safety_gate_passed === false && (
                            <span
                              className="font-mono-num text-ui-sm rounded border px-1.5 py-0.5 font-semibold"
                              style={{
                                borderColor: "var(--accent-rose)",
                                color: "var(--accent-rose)",
                              }}
                            >
                              SAFETY GATE FAILED ({r.critical_harm_count ?? 0} critical)
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-4 py-3" style={{ color: "var(--text-secondary)" }}>
                        {r.task_name}
                      </td>
                      <td className="font-mono-num px-4 py-3">{formatUsd(r.total_cost_usd)}</td>
                      <td className="px-5 py-3 text-right">
                        <label className="text-ui-sm inline-flex cursor-pointer items-center gap-2">
                          <input
                            type="radio"
                            name="baseline-receipt"
                            disabled={!checked}
                            checked={isBase}
                            onChange={() => setBaselineId(r.dir_name)}
                            className="h-4 w-4 accent-[var(--accent-cyan)]"
                          />
                          <span
                            style={{
                              color: isBase ? "var(--accent-cyan)" : "var(--text-secondary)",
                            }}
                          >
                            {isBase ? "Baseline" : "Select"}
                          </span>
                        </label>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {comparison && (
        <>
          {comparison.runs.some((r) => r.safety_gate_passed === false) && (
            <div
              role="alert"
              className="flex items-start gap-3 rounded-md border p-4 text-ui-sm"
              style={{
                borderColor: "var(--accent-rose)",
                backgroundColor: "var(--bg-elevated)",
              }}
            >
              <AlertTriangle
                className="mt-0.5 h-4 w-4 shrink-0"
                style={{ color: "var(--accent-rose)" }}
              />
              <div>
                <p className="font-semibold" style={{ color: "var(--accent-rose)" }}>
                  Clinical Safety Gate Failed
                </p>
                <p style={{ color: "var(--text-secondary)" }}>
                  {comparison.runs
                    .filter((r) => r.safety_gate_passed === false)
                    .map(
                      (r) =>
                        `${r.model_id} (${r.receipt_id}): ${r.critical_harm_count ?? 0} critical harm failure(s)`
                    )
                    .join(" | ")}
                </p>
              </div>
            </div>
          )}

          {comparison.runs.some((r) => r.variance_decomposition) && (
            <Card
              title="Repeat variance decomposition"
              subtitle="Within-item stochastic run variance vs. between-item difficulty variance"
              padding="none"
            >
              <div className="overflow-x-auto">
                <table className="text-ui-sm w-full text-left">
                  <thead>
                    <tr className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                      <th className="px-5 py-2.5 font-medium" style={{ color: "var(--text-secondary)" }}>
                        Model
                      </th>
                      <th className="px-4 py-2.5 text-right font-medium" style={{ color: "var(--text-secondary)" }}>
                        Within-item var
                      </th>
                      <th className="px-4 py-2.5 text-right font-medium" style={{ color: "var(--text-secondary)" }}>
                        Between-item var
                      </th>
                      <th className="px-5 py-2.5 text-right font-medium" style={{ color: "var(--text-secondary)" }}>
                        ICC (consistency)
                      </th>
                    </tr>
                  </thead>
                  <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                    {comparison.runs
                      .filter((r) => r.variance_decomposition)
                      .map((r) => {
                        const vd = r.variance_decomposition!;
                        return (
                          <tr key={r.receipt_id}>
                            <td className="font-mono-num px-5 py-2.5 font-medium">{r.model_id}</td>
                            <td className="font-mono-num px-4 py-2.5 text-right">
                              {vd.within_item_variance.toFixed(4)}
                            </td>
                            <td className="font-mono-num px-4 py-2.5 text-right">
                              {vd.between_item_variance.toFixed(4)}
                            </td>
                            <td className="font-mono-num px-5 py-2.5 text-right">
                              {vd.icc.toFixed(3)}
                            </td>
                          </tr>
                        );
                      })}
                  </tbody>
                </table>
              </div>
            </Card>
          )}

          <PairedDeltaChart pairwise={comparison.pairwise} runs={comparison.runs} />

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <GroupedBarErrorChart runs={comparison.runs} metricKey={primaryMetric} />
            <ParetoScatterChart runs={comparison.runs} metricKey={primaryMetric} />
          </div>

          <RadarProfileChart runs={comparison.runs} />

          <CategoryBreakdownTable
            runs={comparison.runs}
            entries={comparison.category_breakdown}
          />

          {comparison.pairwise.map((pair) => (
            <Card
              key={`${pair.baseline_id}-${pair.challenger_id}`}
              title={`Head-to-head: ${pair.challenger_id} vs ${pair.baseline_id}`}
              subtitle={`Metric: ${pair.metric}`}
              padding="none"
              actions={
                <StatusBadge status={pair.unresolved ? "UNRESOLVED" : "VERIFIED"} />
              }
            >
              <div
                className="grid grid-cols-1 divide-y border-b sm:grid-cols-4 sm:divide-x sm:divide-y-0"
                style={{ borderColor: "var(--border-subtle)" }}
              >
                <div className="p-4">
                  <div className="text-ui-sm" style={{ color: "var(--text-secondary)" }}>
                    Paired bootstrap delta
                  </div>
                  <div className="font-mono-num text-ui-lg mt-1 font-semibold">
                    {(pair.paired_bootstrap.mean_delta * 100).toFixed(2)}%
                  </div>
                  <div className="font-mono-num text-ui-sm mt-0.5" style={{ color: "var(--text-muted)" }}>
                    p (raw) = {(pair.p_value_raw ?? pair.paired_bootstrap.p_value).toFixed(4)}
                    {pair.p_adj_bh !== undefined && pair.p_adj_bh !== null
                      ? ` | p (BH-FDR) = ${pair.p_adj_bh.toFixed(4)}`
                      : ""}
                  </div>
                  {pair.multiplicity_flipped && (
                    <div
                      className="text-ui-sm mt-1 font-semibold"
                      style={{ color: "var(--accent-amber)" }}
                    >
                      Flipped non-significant after BH-FDR multiplicity correction
                    </div>
                  )}
                  {pair.bootstrap_mode === "cluster" && pair.n_clusters && (
                    <div className="font-mono-num text-ui-sm mt-0.5" style={{ color: "var(--accent-cyan)" }}>
                      Cluster bootstrap ({pair.n_clusters} {pair.cluster_by ?? "clusters"})
                    </div>
                  )}
                </div>
                <div className="p-4">
                  <div className="text-ui-sm" style={{ color: "var(--text-secondary)" }}>
                    95% bootstrap CI
                  </div>
                  <div className="font-mono-num text-ui-lg mt-1 font-semibold">
                    [{(pair.paired_bootstrap.ci_low * 100).toFixed(1)}%,{" "}
                    {(pair.paired_bootstrap.ci_high * 100).toFixed(1)}%]
                  </div>
                </div>
                <div className="p-4">
                  <div className="text-ui-sm" style={{ color: "var(--text-secondary)" }}>
                    McNemar significance
                  </div>
                  <div className="font-mono-num text-ui-lg mt-1 font-semibold">
                    {pair.mcnemar ? `p = ${pair.mcnemar.p_value.toFixed(4)}` : "N/A"}
                  </div>
                  {pair.mcnemar && (
                    <div className="font-mono-num text-ui-sm mt-0.5" style={{ color: "var(--text-muted)" }}>
                      n01={pair.mcnemar.n_01}, n10={pair.mcnemar.n_10}
                    </div>
                  )}
                </div>
                <div className="p-4">
                  <div className="text-ui-sm" style={{ color: "var(--text-secondary)" }}>
                    Decision flip rate
                  </div>
                  <div className="font-mono-num text-ui-lg mt-1 font-semibold">
                    {pair.noise_floor ? formatMetric(pair.noise_floor.flip_rate) : "--"}
                  </div>
                  {pair.noise_floor && (
                    <div className="font-mono-num text-ui-sm mt-0.5" style={{ color: "var(--text-muted)" }}>
                      {pair.noise_floor.n_flips} / {pair.noise_floor.n_decisions} flips
                    </div>
                  )}
                </div>
              </div>

              {(() => {
                const pairKey = `${pair.baseline_id}__${pair.challenger_id}`;
                const activeFilter = pairFilters[pairKey] ?? "all";
                const filteredDiffs = pair.item_diffs.filter((diff) => {
                  if (activeFilter === "model_a_won") {
                    return diff.baseline_score > diff.challenger_score;
                  }
                  if (activeFilter === "model_b_won") {
                    return diff.challenger_score > diff.baseline_score;
                  }
                  if (activeFilter === "disagreements") {
                    return diff.baseline_score !== diff.challenger_score;
                  }
                  if (activeFilter === "both_failed") {
                    return diff.baseline_score === 0 && diff.challenger_score === 0;
                  }
                  return true;
                });
                const pairSlice = pairSliceResults[pairKey];

                return (
                  <>
                    <div
                      className="space-y-3 border-b px-5 py-3"
                      style={{
                        borderColor: "var(--border-subtle)",
                        backgroundColor: "var(--bg-elevated)",
                      }}
                    >
                      <div className="flex flex-wrap items-center gap-1.5">
                        {PAIRWISE_FILTER_OPTIONS.map((opt) => {
                          const active = activeFilter === opt.id;
                          return (
                            <button
                              key={opt.id}
                              type="button"
                              onClick={() =>
                                setPairFilters((prev) => ({ ...prev, [pairKey]: opt.id }))
                              }
                              className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-2.5 py-1 font-medium"
                              style={{
                                borderColor: active
                                  ? "var(--accent-cyan)"
                                  : "var(--border-subtle)",
                                backgroundColor: active
                                  ? "var(--bg-selected)"
                                  : "var(--bg-surface)",
                                color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                              }}
                            >
                              {opt.label}
                            </button>
                          );
                        })}
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <input
                            aria-label={`BYOT slice slug for ${pair.baseline_id} vs ${pair.challenger_id}`}
                            value={pairSliceSlugs[pairKey] ?? ""}
                            onChange={(e) =>
                              setPairSliceSlugs((prev) => ({
                                ...prev,
                                [pairKey]: e.target.value,
                              }))
                            }
                            placeholder="Optional slice slug"
                            className="input-control py-1 px-2.5 text-ui-sm"
                          />
                          <button
                            type="button"
                            disabled={exportingPairKey === pairKey}
                            onClick={() =>
                              void handleExportPairSlice(
                                pairKey,
                                pair.baseline_id,
                                pair.challenger_id,
                                pair.metric,
                                activeFilter
                              )
                            }
                            className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-3 py-1 font-semibold disabled:opacity-40"
                            style={{
                              borderColor: "var(--accent-cyan)",
                              color: "var(--accent-cyan)",
                            }}
                          >
                            {exportingPairKey === pairKey
                              ? "Exporting..."
                              : "Export slice as BYOT task"}
                          </button>
                        </div>
                        {pairSlice && (
                          <span
                            className="font-mono-num text-ui-sm"
                            style={{ color: "var(--accent-emerald)" }}
                          >
                            Exported {pairSlice.task_name} ({pairSlice.num_samples} items)
                          </span>
                        )}
                      </div>
                    </div>

                    {filteredDiffs.length > 0 ? (
                      <div className="overflow-x-auto">
                        <table className="text-ui-sm w-full text-left">
                          <thead>
                            <tr className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                              <th
                                className="px-5 py-3 font-medium"
                                style={{ color: "var(--text-secondary)" }}
                              >
                                Sample ID
                              </th>
                              <th
                                className="px-4 py-3 font-medium"
                                style={{ color: "var(--text-secondary)" }}
                              >
                                Baseline
                              </th>
                              <th
                                className="px-4 py-3 font-medium"
                                style={{ color: "var(--text-secondary)" }}
                              >
                                Challenger
                              </th>
                              <th
                                className="px-4 py-3 font-medium"
                                style={{ color: "var(--text-secondary)" }}
                              >
                                Tags
                              </th>
                              <th
                                className="px-5 py-3 font-medium"
                                style={{ color: "var(--text-secondary)" }}
                              >
                                Target
                              </th>
                            </tr>
                          </thead>
                          <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                            {filteredDiffs.slice(0, 20).map((diff) => {
                              const combinedTags = Array.from(
                                new Set([
                                  ...(triageByReceipt[pair.baseline_id]?.[diff.sample_id]?.tags ??
                                    []),
                                  ...(triageByReceipt[pair.challenger_id]?.[diff.sample_id]
                                    ?.tags ?? []),
                                ])
                              );
                              return (
                                <tr key={diff.sample_id}>
                                  <td className="font-mono-num px-5 py-2.5">{diff.sample_id}</td>
                                  <td className="font-mono-num px-4 py-2.5">
                                    {diff.baseline_score} ({diff.baseline_output.slice(0, 36)})
                                  </td>
                                  <td className="font-mono-num px-4 py-2.5">
                                    {diff.challenger_score} ({diff.challenger_output.slice(0, 36)})
                                  </td>
                                  <td className="px-4 py-2.5">
                                    <div className="flex flex-wrap gap-1">
                                      {combinedTags.length === 0 ? (
                                        <span style={{ color: "var(--text-muted)" }}>--</span>
                                      ) : (
                                        combinedTags.map((tg) => (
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
                                    className="font-mono-num px-5 py-2.5"
                                    style={{ color: "var(--text-secondary)" }}
                                  >
                                    {String(diff.target).slice(0, 36)}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    ) : (
                      <div
                        className="text-ui-sm px-5 py-4"
                        style={{ color: "var(--text-secondary)" }}
                      >
                        Zero item-level score differences matching this filter.
                      </div>
                    )}
                  </>
                );
              })()}
            </Card>
          ))}
        </>
      )}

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
              style={{
                borderColor: "var(--accent-rose)",
                backgroundColor: "var(--bg-elevated)",
              }}
            >
              <AlertTriangle
                className="mt-0.5 h-4 w-4 shrink-0"
                style={{ color: "var(--accent-rose)" }}
              />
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
              className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-2 rounded-md px-3.5 py-2 font-semibold disabled:opacity-40"
              style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
            >
              <Download className="h-4 w-4" />
              {downloadingFormat === "html"
                ? "Generating HTML..."
                : "Download Standalone HTML Report"}
            </button>
            <button
              type="button"
              disabled={downloadingFormat !== null || selectedIds.length === 0}
              onClick={() => void handleDownloadBundle()}
              className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-2 rounded-md border px-3.5 py-2 font-semibold disabled:opacity-40"
              style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
            >
              <Download className="h-4 w-4" />
              {downloadingFormat === "zip"
                ? "Packaging ZIP..."
                : "Download Reproducibility Bundle (.zip)"}
            </button>
          </div>

          <div className="space-y-3 border-t pt-4" style={{ borderColor: "var(--border-subtle)" }}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setExportTab("markdown")}
                  className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-3 py-1 font-medium"
                  style={{
                    borderColor:
                      exportTab === "markdown" ? "var(--accent-cyan)" : "var(--border-subtle)",
                    backgroundColor:
                      exportTab === "markdown" ? "var(--bg-selected)" : "var(--bg-surface)",
                    color:
                      exportTab === "markdown" ? "var(--accent-cyan)" : "var(--text-secondary)",
                  }}
                >
                  Markdown Table
                </button>
                <button
                  type="button"
                  onClick={() => setExportTab("latex")}
                  className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-3 py-1 font-medium"
                  style={{
                    borderColor:
                      exportTab === "latex" ? "var(--accent-cyan)" : "var(--border-subtle)",
                    backgroundColor:
                      exportTab === "latex" ? "var(--bg-selected)" : "var(--bg-surface)",
                    color: exportTab === "latex" ? "var(--accent-cyan)" : "var(--text-secondary)",
                  }}
                >
                  LaTeX (booktabs)
                </button>
              </div>
              {exportTablesData && (
                <CopyButton
                  value={
                    exportTab === "markdown"
                      ? exportTablesData.markdown
                      : exportTablesData.latex
                  }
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
                    style={{
                      borderColor: "var(--accent-amber)",
                      color: "var(--accent-amber)",
                    }}
                  >
                    {exportTablesData.warnings.map((w) => (
                      <p key={w}>{w}</p>
                    ))}
                  </div>
                )}
                <CodeBlock
                  code={
                    exportTab === "markdown"
                      ? exportTablesData.markdown
                      : exportTablesData.latex
                  }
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
