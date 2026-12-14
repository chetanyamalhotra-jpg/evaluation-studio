import { useState } from "react";
import type { SubgroupCell, SubgroupMatrix } from "../../types/evalStudio";
import { formatMetric } from "../../utils/format";

interface SubgroupHeatmapProps {
  matrix?: SubgroupMatrix | null;
}

function cellBackground(score: number): string {
  if (score >= 0.85) return "rgba(16, 185, 129, 0.22)";
  if (score >= 0.65) return "rgba(6, 182, 212, 0.2)";
  if (score >= 0.45) return "rgba(245, 158, 11, 0.2)";
  return "rgba(244, 63, 94, 0.2)";
}

export function SubgroupHeatmap({ matrix }: SubgroupHeatmapProps) {
  const [selectedCell, setSelectedCell] = useState<{
    modelId: string;
    receiptId: string;
    cell: SubgroupCell;
  } | null>(null);

  if (!matrix || matrix.categories.length === 0) {
    return (
      <section
        className="rounded-md border p-4"
        style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
      >
        <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
          Model x Category subgroup heatmap
        </h3>
        <p className="mt-1 text-[13px]" style={{ color: "var(--text-secondary)" }}>
          No subgroup metadata (`category`, `mode_b_category`, `specialty`, `domain`, or `section`)
          was detected on the selected receipts.
        </p>
      </section>
    );
  }

  return (
    <section
      className="space-y-3 rounded-md border p-4"
      style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
            Model x Category subgroup heatmap ({matrix.metric})
          </h3>
          <p className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
            Detected subgroup field: <code>{matrix.detected_field}</code>. Click any cell for 95%
            bootstrap CI and baseline delta.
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
              {matrix.categories.map((cat) => (
                <th
                  key={cat}
                  className="px-3 py-2 text-right font-semibold"
                  style={{ color: "var(--text-secondary)" }}
                >
                  {cat}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.rows.map((row) => (
              <tr
                key={row.receipt_id}
                style={{ borderBottom: "1px solid var(--border-subtle)" }}
              >
                <td className="py-2.5 pr-3">
                  <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
                    {row.model_id}
                  </div>
                  <div className="font-mono-num text-[13px]" style={{ color: "var(--text-muted)" }}>
                    {row.receipt_id}
                    {row.is_baseline ? " (baseline)" : ""}
                  </div>
                </td>
                {matrix.categories.map((cat) => {
                  const cell = row.cells[cat];
                  if (!cell) {
                    return (
                      <td
                        key={cat}
                        className="font-mono-num px-3 py-2.5 text-right"
                        style={{ color: "var(--text-muted)" }}
                      >
                        --
                      </td>
                    );
                  }
                  return (
                    <td key={cat} className="p-1.5 text-right">
                      <button
                        type="button"
                        onClick={() =>
                          setSelectedCell({
                            modelId: row.model_id,
                            receiptId: row.receipt_id,
                            cell,
                          })
                        }
                        className="font-mono-num w-full cursor-pointer rounded border px-2.5 py-1.5 text-right"
                        style={{
                          backgroundColor: cellBackground(cell.score),
                          borderColor: "var(--border-subtle)",
                          color: "var(--text-primary)",
                        }}
                      >
                        <div className="font-semibold">{formatMetric(cell.score)}</div>
                        <div className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
                          n={cell.n}
                          {cell.critical_harm_count > 0 ? ` · ${cell.critical_harm_count} crit` : ""}
                        </div>
                      </button>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {selectedCell && (
        <div
          className="font-mono-num rounded border px-3 py-2 text-[13px]"
          style={{
            backgroundColor: "var(--bg-elevated)",
            borderColor: "var(--border-subtle)",
            color: "var(--text-primary)",
          }}
        >
          <strong>{selectedCell.modelId}</strong> ({selectedCell.receiptId}) on{" "}
          <strong>{selectedCell.cell.category}</strong>: {formatMetric(selectedCell.cell.score)} [
          {formatMetric(selectedCell.cell.ci_low)}, {formatMetric(selectedCell.cell.ci_high)}], n=
          {selectedCell.cell.n}
          {selectedCell.cell.delta_vs_baseline != null
            ? `, delta vs baseline ${(selectedCell.cell.delta_vs_baseline * 100).toFixed(2)}%`
            : ""}
          {selectedCell.cell.critical_harm_count > 0
            ? `, critical harms=${selectedCell.cell.critical_harm_count}`
            : ""}
        </div>
      )}
    </section>
  );
}
