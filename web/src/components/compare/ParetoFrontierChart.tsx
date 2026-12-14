import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ParetoFrontier, ParetoPoint } from "../../types/evalStudio";
import { formatMetric, formatUsd } from "../../utils/format";

interface ParetoFrontierChartProps {
  frontier?: ParetoFrontier | null;
}

export function ParetoFrontierChart({ frontier }: ParetoFrontierChartProps) {
  const [axisKind, setAxisKind] = useState<"cost" | "latency">("cost");

  const points: ParetoPoint[] = useMemo(() => {
    if (!frontier) return [];
    return axisKind === "cost" ? frontier.cost_frontier : frontier.latency_frontier;
  }, [frontier, axisKind]);

  const optimalLine = useMemo(() => {
    return points
      .filter((p) => p.pareto_optimal && p.reportable)
      .slice()
      .sort((a, b) => a.x_value - b.x_value)
      .map((p) => ({ x: p.x_value, y: p.score * 100 }));
  }, [points]);

  const chartPoints = useMemo(
    () =>
      points.map((p) => ({
        ...p,
        x: p.x_value,
        y: p.score * 100,
      })),
    [points]
  );

  if (!frontier || (frontier.cost_frontier.length === 0 && frontier.latency_frontier.length === 0)) {
    return null;
  }

  return (
    <section
      className="rounded-md border p-4"
      style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
            Pareto frontier ({frontier.metric})
          </h3>
          <p className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
            Higher accuracy and lower {axisKind === "cost" ? "USD spend" : "median latency"} define
            the non-dominated frontier.
          </p>
        </div>
        <div
          role="group"
          aria-label="Pareto X axis"
          className="inline-flex divide-x overflow-hidden rounded border"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          {(
            [
              { id: "cost", label: "Cost (USD)" },
              { id: "latency", label: "Median Latency (ms)" },
            ] as const
          ).map((opt) => {
            const active = axisKind === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => setAxisKind(opt.id)}
                className="cursor-pointer px-3 py-1.5 text-[13px] font-medium"
                style={{
                  backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-elevated)",
                  color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                }}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>

      {chartPoints.length === 0 ? (
        <p className="text-[13px]" style={{ color: "var(--text-muted)" }}>
          No {axisKind === "cost" ? "cost" : "latency"} measurements recorded on the selected
          receipts.
        </p>
      ) : (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_280px]">
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 20, bottom: 16, left: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--border-subtle)" />
                <XAxis
                  type="number"
                  dataKey="x"
                  name={axisKind === "cost" ? "Cost (USD)" : "Latency (ms)"}
                  tick={{ fill: "var(--text-secondary)", fontSize: 13 }}
                  tickFormatter={(v: number) =>
                    axisKind === "cost" ? `$${v.toFixed(3)}` : `${v.toFixed(0)}ms`
                  }
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  name="Score (%)"
                  domain={[0, 100]}
                  tick={{ fill: "var(--text-secondary)", fontSize: 13 }}
                  tickFormatter={(v: number) => `${v}%`}
                />
                <Tooltip
                  cursor={{ strokeDasharray: "3 3" }}
                  content={({ active, payload }) => {
                    if (!active || !payload || !payload[0]) return null;
                    const p = payload[0].payload as ParetoPoint;
                    const badge = !p.reportable
                      ? "UNREPORTABLE"
                      : p.pareto_optimal
                        ? "PARETO OPTIMAL"
                        : "DOMINATED";
                    return (
                      <div
                        className="rounded border p-2.5 text-[13px]"
                        style={{
                          backgroundColor: "var(--bg-elevated)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                      >
                        <div className="font-semibold">{p.model_id}</div>
                        <div className="font-mono-num" style={{ color: "var(--text-secondary)" }}>
                          {p.receipt_id} · Score {formatMetric(p.score)}
                        </div>
                        <div className="font-mono-num" style={{ color: "var(--accent-cyan)" }}>
                          {axisKind === "cost"
                            ? formatUsd(p.x_value)
                            : `${p.x_value.toFixed(1)} ms`}
                        </div>
                        <div
                          className="mt-1 font-semibold"
                          style={{
                            color: !p.reportable
                              ? "var(--accent-amber)"
                              : p.pareto_optimal
                                ? "var(--accent-emerald)"
                                : "var(--text-muted)",
                          }}
                        >
                          {badge}
                        </div>
                      </div>
                    );
                  }}
                />
                {optimalLine.length >= 2 && (
                  <Line
                    data={optimalLine}
                    type="linear"
                    dataKey="y"
                    stroke="var(--accent-emerald)"
                    strokeWidth={2}
                    dot={false}
                    isAnimationActive={false}
                  />
                )}
                <Scatter
                  name="Optimal"
                  data={chartPoints.filter((p) => p.pareto_optimal && p.reportable)}
                  fill="var(--accent-emerald)"
                />
                <Scatter
                  name="Dominated"
                  data={chartPoints.filter((p) => !p.pareto_optimal || !p.reportable)}
                  fill="var(--accent-cyan)"
                />
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          <div className="space-y-2 overflow-y-auto">
            {points.map((p) => {
              const statusLabel = !p.reportable
                ? "UNREPORTABLE"
                : p.pareto_optimal
                  ? "PARETO OPTIMAL"
                  : `DOMINATED (${p.dominated_by.join(", ")})`;
              const statusColor = !p.reportable
                ? "var(--accent-amber)"
                : p.pareto_optimal
                  ? "var(--accent-emerald)"
                  : "var(--text-muted)";
              return (
                <div
                  key={`${p.x_kind}-${p.receipt_id}`}
                  className="rounded border px-3 py-2 text-[13px]"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-subtle)",
                  }}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate font-semibold" style={{ color: "var(--text-primary)" }}>
                      {p.model_id}
                    </span>
                    <span className="font-mono-num" style={{ color: "var(--accent-cyan)" }}>
                      {formatMetric(p.score)}
                    </span>
                  </div>
                  <div
                    className="font-mono-num mt-0.5 flex items-center justify-between text-[13px]"
                    style={{ color: "var(--text-secondary)" }}
                  >
                    <span className="truncate">{p.receipt_id}</span>
                    <span>
                      {axisKind === "cost" ? formatUsd(p.x_value) : `${p.x_value.toFixed(1)} ms`}
                    </span>
                  </div>
                  <div className="mt-1 font-semibold" style={{ color: statusColor }}>
                    {statusLabel}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
