import { ArrowRight } from "lucide-react";
import { Link } from "react-router-dom";
import type { CompareResponse } from "../../types/evalStudio";
import { formatMetric } from "../../utils/format";
import { CategoryBreakdownTable } from "../charts/AnalyticsCharts";
import { SubgroupHeatmap } from "./SubgroupHeatmap";

interface SubgroupsCalibrationTabProps {
  comparison: CompareResponse | null;
  primaryMetric: string;
}

export function SubgroupsCalibrationTab({
  comparison,
  primaryMetric,
}: SubgroupsCalibrationTabProps) {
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
        Run <strong>Compare selected</strong> to inspect Model x Category subgroups and
        receipt-linked clinician calibration.
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <SubgroupHeatmap matrix={comparison.subgroup_matrix} />

      {/* Receipt-Linked Clinician Calibration & Rogan-Gladen Bias-Corrected Accuracy */}
      <section
        className="rounded-md border p-4"
        style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
      >
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
              Clinician calibration and Rogan-Gladen bias-corrected accuracy
            </h3>
            <p className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
              Adjusts automated judge pass rates using clinician-verified sensitivity and
              specificity from Diagnose.
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-[13px]">
            <thead>
              <tr style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                <th className="py-2 pr-3 font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Model / Run
                </th>
                <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Auto Score
                </th>
                <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Graded n
                </th>
                <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Gwet AC1
                </th>
                <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Sens / Spec
                </th>
                <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Bias-Corr. Acc (95% CI)
                </th>
                <th className="px-3 py-2 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Human Harm
                </th>
                <th className="py-2 pl-3 text-right font-semibold" style={{ color: "var(--text-secondary)" }}>
                  Action
                </th>
              </tr>
            </thead>
            <tbody>
              {comparison.runs.map((run) => {
                const entry = run.metrics[primaryMetric] ?? Object.values(run.metrics)[0];
                const cal = run.clinician_calibration;
                const graded = cal?.graded_count ?? 0;
                const rgText =
                  cal?.rogan_gladen_accuracy != null && cal.rogan_gladen_ci
                    ? `${formatMetric(cal.rogan_gladen_accuracy)} [${formatMetric(cal.rogan_gladen_ci[0])}, ${formatMetric(cal.rogan_gladen_ci[1])}]`
                    : cal?.rogan_gladen_accuracy != null
                      ? formatMetric(cal.rogan_gladen_accuracy)
                      : "--";

                return (
                  <tr
                    key={run.receipt_id}
                    style={{ borderBottom: "1px solid var(--border-subtle)" }}
                  >
                    <td className="py-2.5 pr-3">
                      <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
                        {run.model_id}
                      </div>
                      <div className="font-mono-num text-[13px]" style={{ color: "var(--text-muted)" }}>
                        {run.dir_name}
                      </div>
                    </td>
                    <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--text-primary)" }}>
                      {entry ? formatMetric(entry.value) : "N/A"}
                    </td>
                    <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--text-secondary)" }}>
                      {graded}
                    </td>
                    <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--text-primary)" }}>
                      {cal?.gwets_ac1 != null ? cal.gwets_ac1.toFixed(3) : "--"}
                    </td>
                    <td className="font-mono-num px-3 py-2.5 text-right" style={{ color: "var(--text-secondary)" }}>
                      {cal?.sensitivity != null && cal?.specificity != null
                        ? `${(cal.sensitivity * 100).toFixed(0)}% / ${(cal.specificity * 100).toFixed(0)}%`
                        : "--"}
                    </td>
                    <td
                      className="font-mono-num px-3 py-2.5 text-right font-semibold"
                      style={{ color: graded > 0 ? "var(--accent-emerald)" : "var(--text-muted)" }}
                    >
                      {rgText}
                    </td>
                    <td
                      className="font-mono-num px-3 py-2.5 text-right"
                      style={{
                        color:
                          (cal?.human_critical_harm_count ?? 0) > 0
                            ? "var(--accent-rose)"
                            : "var(--text-secondary)",
                      }}
                    >
                      {cal?.human_critical_harm_count ?? 0}
                    </td>
                    <td className="py-2.5 pl-3 text-right">
                      <Link
                        to={`/receipts?receipt=${encodeURIComponent(run.dir_name)}&view=review`}
                        className="inline-flex items-center gap-1 rounded border px-2.5 py-1 text-[13px] font-medium hover:opacity-85"
                        style={{
                          backgroundColor: "var(--bg-elevated)",
                          borderColor: "var(--border-subtle)",
                          color: "var(--accent-cyan)",
                        }}
                      >
                        Grade in Diagnose <ArrowRight className="h-3.5 w-3.5" />
                      </Link>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {comparison.category_breakdown.length > 0 && (
        <CategoryBreakdownTable
          entries={comparison.category_breakdown}
          runs={comparison.runs}
        />
      )}
    </div>
  );
}
