import type { CompareResponse } from "../../types/evalStudio";
import { formatMetric, formatUsd } from "../../utils/format";
import { GroupedBarErrorChart, PairedDeltaChart } from "../charts/AnalyticsCharts";
import { Badge } from "../common";
import { MiniSparkline, RadialGauge, VisualMetricBar } from "../ui/GraphicalGauges";
import { ParetoFrontierChart } from "./ParetoFrontierChart";

interface OverviewFrontierTabProps {
  comparison: CompareResponse | null;
  primaryMetric: string;
}

export function OverviewFrontierTab({ comparison, primaryMetric }: OverviewFrontierTabProps) {
  if (!comparison) {
    return (
      <div
        className="rounded-md border p-6 text-[13px]"
        style={{
          backgroundColor: "var(--bg-surface)",
          borderColor: "var(--border-subtle)",
          color: "var(--text-secondary)",
        }}
      >
        Select at least one receipt and click <strong>Compare selected</strong> to render Pareto
        frontiers, paired delta forest plots, and safety gate verdicts.
      </div>
    );
  }

  const runsWithRepeatVariance = comparison.runs.filter((r) => r.variance_decomposition != null);
  const runScores = comparison.runs.map((r) => {
    const entry = r.metrics[primaryMetric] ?? Object.values(r.metrics)[0];
    return entry ? entry.value : 0;
  });
  const bestScore = runScores.length > 0 ? Math.max(...runScores) : 0;
  const safeRunsCount = comparison.runs.filter((r) => r.safety_gate_passed !== false).length;
  const unsafeRunsCount = comparison.runs.length - safeRunsCount;
  const reportableCount = comparison.runs.filter((r) => r.reportable !== false).length;
  const safetyPassRate =
    comparison.runs.length > 0 ? Math.round((safeRunsCount / comparison.runs.length) * 100) : 100;

  return (
    <div className="space-y-5">
      {/* Graphical Telemetry Summary Header */}
      <div className="card-luminous grid grid-cols-1 gap-4 p-4 md:grid-cols-2 xl:grid-cols-4">
        <RadialGauge
          value={Math.max(0, Math.min(100, bestScore * 100))}
          label={`Peak ${primaryMetric}`}
          sublabel={`${comparison.runs.length} compared arm(s)`}
          displayValue={formatMetric(bestScore)}
          tone="cyan"
          size={68}
        />

        <RadialGauge
          value={safetyPassRate}
          label="Safety Gate Pass Rate"
          sublabel={`${safeRunsCount}/${comparison.runs.length} arms clear`}
          displayValue={`${safetyPassRate}%`}
          tone={unsafeRunsCount > 0 ? "rose" : "emerald"}
          size={68}
        />

        <div className="flex flex-col justify-center gap-1.5">
          <span className="text-[13px] font-medium" style={{ color: "var(--text-secondary)" }}>
            Arm Score Profile
          </span>
          <MiniSparkline
            values={runScores}
            label="Compared arm scores"
            tone="cyan"
            width={160}
            height={36}
          />
        </div>

        <div className="flex flex-col justify-center gap-1.5">
          <span className="text-[13px] font-medium" style={{ color: "var(--text-secondary)" }}>
            Gate &amp; Reportability Mix
          </span>
          <VisualMetricBar
            label="Comparison arm status"
            segments={[
              { key: "safe", label: "Safe", value: safeRunsCount, tone: "emerald" },
              { key: "unsafe", label: "Gate Fail", value: unsafeRunsCount, tone: "rose" },
              { key: "reportable", label: "Reportable", value: reportableCount, tone: "cyan" },
            ]}
          />
        </div>
      </div>

      {/* Primary Endpoint & Clinical Safety Gate Verdict Strip */}
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {comparison.runs.map((run) => {
          const entry = run.metrics[primaryMetric] ?? Object.values(run.metrics)[0];
          const safe = run.safety_gate_passed !== false;
          const scoreVal = entry ? entry.value : 0;
          return (
            <div
              key={run.receipt_id}
              className="card-luminous p-4"
              style={{
                borderColor: safe ? "var(--border-subtle)" : "var(--accent-rose)",
              }}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div
                    className="truncate text-ui-base font-semibold"
                    style={{ color: "var(--text-primary)" }}
                  >
                    {run.model_id}
                  </div>
                  <div className="font-mono-num truncate text-[13px]" style={{ color: "var(--text-muted)" }}>
                    {run.dir_name} · {run.task_name}
                  </div>
                </div>
                {safe ? (
                  <Badge variant="emerald">SAFETY PASS</Badge>
                ) : (
                  <Badge variant="rose">
                    {`SAFETY GATE FAILED (${run.critical_harm_count ?? 0} critical)`}
                  </Badge>
                )}
              </div>

              <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-3">
                  <RadialGauge
                    value={Math.max(0, Math.min(100, scoreVal * 100))}
                    label=""
                    displayValue={entry ? formatMetric(entry.value) : "N/A"}
                    tone={safe ? "cyan" : "rose"}
                    size={58}
                    strokeWidth={5.5}
                  />
                  <div>
                    {entry && (
                      <div className="font-mono-num text-[13px]" style={{ color: "var(--text-secondary)" }}>
                        [{formatMetric(entry.ci_low)}, {formatMetric(entry.ci_high)}]
                      </div>
                    )}
                    <div className="font-mono-num text-[13px]" style={{ color: "var(--text-muted)" }}>
                      {formatUsd(run.total_cost_usd)}
                      {run.mean_latency_ms != null ? ` · ${run.mean_latency_ms.toFixed(0)}ms` : ""}
                    </div>
                  </div>
                </div>
              </div>

              {run.reportable === false && (
                <div className="mt-2">
                  <Badge variant="amber">EXPLORATORY / SELECTION-BIASED</Badge>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Pareto Frontier (Cost USD vs Latency ms) */}
      <ParetoFrontierChart frontier={comparison.pareto_frontier} />

      {/* Paired Delta Forest Plot + BH-FDR Multiplicity */}
      {comparison.pairwise.length > 0 && (
        <section
          className="space-y-3 rounded-md border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <PairedDeltaChart pairwise={comparison.pairwise} runs={comparison.runs} />
          <div className="grid gap-2 md:grid-cols-2">
            {comparison.pairwise.map((pair) => (
              <div
                key={`${pair.baseline_id}-${pair.challenger_id}-${pair.metric}`}
                className="rounded border px-3 py-2 text-[13px]"
                style={{
                  backgroundColor: "var(--bg-elevated)",
                  borderColor: "var(--border-subtle)",
                }}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-semibold" style={{ color: "var(--text-primary)" }}>
                    {pair.challenger_id} vs {pair.baseline_id}
                  </span>
                  <span className="font-mono-num" style={{ color: "var(--accent-cyan)" }}>
                    delta {(pair.paired_bootstrap.mean_delta * 100).toFixed(2)}%
                  </span>
                </div>
                <div className="font-mono-num mt-1 text-[13px]" style={{ color: "var(--text-secondary)" }}>
                  p_raw={pair.p_value_raw != null ? pair.p_value_raw.toFixed(4) : "N/A"} · p_BH=
                  {pair.p_adj_bh != null ? pair.p_adj_bh.toFixed(4) : "N/A"}
                  {pair.bootstrap_mode === "cluster" && pair.n_clusters != null
                    ? ` · ${pair.n_clusters} ${pair.cluster_by ?? "clusters"}`
                    : ""}
                </div>
                {pair.multiplicity_flipped && (
                  <p className="mt-1 font-medium" style={{ color: "var(--accent-amber)" }}>
                    Flipped non-significant after BH-FDR multiplicity correction
                  </p>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Grouped Bar + 95% CI Error Bars */}
      <GroupedBarErrorChart runs={comparison.runs} metricKey={primaryMetric} />

      {/* Repeat Variance Decomposition */}
      {runsWithRepeatVariance.length > 0 && (
        <section
          className="rounded-md border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
            Repeat variance decomposition
          </h3>
          <div className="mt-3 grid gap-3 md:grid-cols-2">
            {runsWithRepeatVariance.map((r) => {
              const vd = r.variance_decomposition!;
              return (
                <div
                  key={r.receipt_id}
                  className="rounded border p-3 text-[13px]"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
                    {r.model_id} ({r.receipt_id})
                  </div>
                  <div className="font-mono-num mt-1" style={{ color: "var(--text-secondary)" }}>
                    Within={vd.within_item_variance.toFixed(4)} · Between=
                    {vd.between_item_variance.toFixed(4)} · ICC={vd.icc.toFixed(3)} (k=
                    {vd.mean_repeats.toFixed(1)})
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
