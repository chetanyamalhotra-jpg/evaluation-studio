import { AlertTriangle } from "lucide-react";
import type { AblationResponse, PromptRubricDiff } from "../../types/evalStudio";
import { formatMetric, formatUsd } from "../../utils/format";
import { Badge } from "../common";
import { PromptRubricDiffViewer } from "./PromptRubricDiffViewer";

interface AblationsPromptDiffTabProps {
  ablationResult: AblationResponse | null;
  fallbackDiffs?: PromptRubricDiff[];
  comparing: boolean;
  onRunAblation: () => void;
}

export function AblationsPromptDiffTab({
  ablationResult,
  fallbackDiffs,
  comparing,
  onRunAblation,
}: AblationsPromptDiffTabProps) {
  const diffs = ablationResult?.prompt_rubric_diffs ?? fallbackDiffs ?? [];

  return (
    <div className="space-y-5">
      {!ablationResult ? (
        <section
          className="flex flex-wrap items-center justify-between gap-3 rounded-md border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
            Run controlled harness ablation across the selected receipts to inspect varying
            factors, BH-FDR deltas, and efficiency lift (`Score/USD` and `Score/1k tok`).
          </div>
          <button
            type="button"
            disabled={comparing}
            onClick={onRunAblation}
            className="cursor-pointer rounded border px-3 py-1.5 text-[13px] font-semibold disabled:opacity-50"
            style={{
              backgroundColor: "var(--accent-cyan-soft)",
              borderColor: "var(--accent-cyan)",
              color: "var(--accent-cyan)",
            }}
          >
            {comparing ? "Running..." : "Run ablation"}
          </button>
        </section>
      ) : (
        <section
          className="space-y-3 rounded-md border p-4"
          style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
                Harness Ablation Matrix ({ablationResult.metric})
              </h3>
              <p className="font-mono-num text-[13px]" style={{ color: "var(--text-secondary)" }}>
                Model locked: {String(ablationResult.model_locked)} · Varying:{" "}
                {ablationResult.varying_factors.join(", ") || "none"} · Mode:{" "}
                {ablationResult.bootstrap_mode}
              </p>
            </div>
            <button
              type="button"
              disabled={comparing}
              onClick={onRunAblation}
              className="cursor-pointer rounded border px-3 py-1.5 text-[13px] font-semibold disabled:opacity-50"
              style={{
                backgroundColor: "var(--accent-cyan-soft)",
                borderColor: "var(--accent-cyan)",
                color: "var(--accent-cyan)",
              }}
            >
              {comparing ? "Running..." : "Run ablation"}
            </button>
          </div>

          {!ablationResult.model_locked && (
            <div
              role="alert"
              className="flex items-start gap-2 rounded border px-3 py-2 text-[13px]"
              style={{
                backgroundColor: "rgba(245, 158, 11, 0.12)",
                borderColor: "var(--accent-amber)",
                color: "var(--accent-amber)",
              }}
            >
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <div>
                <strong>Mixed-Model Confounder Detected:</strong>{" "}
                {ablationResult.warnings.join(" ")}
              </div>
            </div>
          )}

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[13px]">
              <thead>
                <tr style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                  <th className="py-2 pr-3 font-semibold" style={{ color: "var(--text-secondary)" }}>
                    Arm
                  </th>
                  <th className="px-3 py-2 font-semibold" style={{ color: "var(--text-secondary)" }}>
                    Factors
                  </th>
                  <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                    Score
                  </th>
                  <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                    Delta (BH-FDR)
                  </th>
                  <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                    Cost
                  </th>
                  <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                    Score/USD
                  </th>
                  <th className="py-2 pl-3 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                    Score/1k tok
                  </th>
                </tr>
              </thead>
              <tbody>
                {ablationResult.rows.map((row) => {
                  const factorsTxt =
                    Object.entries(row.varying_values)
                      .map(([k, v]) => `${k}=${String(v)}`)
                      .join(", ") || "baseline";
                  return (
                    <tr
                      key={row.receipt_id}
                      style={{ borderBottom: "1px solid var(--border-subtle)" }}
                    >
                      <td className="py-2.5 pr-3">
                        <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
                          {row.receipt_id}
                        </div>
                        <div className="font-mono-num text-[13px]" style={{ color: "var(--text-muted)" }}>
                          {row.model_id}
                        </div>
                      </td>
                      <td className="font-mono-num px-3 py-2.5" style={{ color: "var(--text-secondary)" }}>
                        {factorsTxt}
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--accent-cyan)" }}>
                        {formatMetric(row.score)}
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--text-primary)" }}>
                        {row.is_baseline ? (
                          <Badge variant="neutral">Baseline</Badge>
                        ) : (
                          <>
                            {row.delta_vs_baseline != null
                              ? `${row.delta_vs_baseline >= 0 ? "+" : ""}${(row.delta_vs_baseline * 100).toFixed(2)}%`
                              : "--"}
                            {row.p_adj_bh != null ? ` (p=${row.p_adj_bh.toFixed(3)})` : ""}
                          </>
                        )}
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--text-secondary)" }}>
                        {formatUsd(row.total_cost_usd)}
                      </td>
                      <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--text-secondary)" }}>
                        {row.score_delta_per_dollar != null
                          ? row.score_delta_per_dollar.toFixed(2)
                          : "--"}
                      </td>
                      <td className="font-mono-num py-2.5 pl-3 text-right" style={{ color: "var(--text-secondary)" }}>
                        {row.score_delta_per_1k_tokens != null
                          ? row.score_delta_per_1k_tokens.toFixed(2)
                          : "--"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <PromptRubricDiffViewer diffs={diffs} />
    </div>
  );
}
