import { Download, ShieldCheck } from "lucide-react";
import type {
  CompareResponse,
  PairwiseTriageFilter,
  SampleTriageItem,
  SliceExportResponse,
} from "../../types/evalStudio";

const PAIRWISE_FILTER_OPTIONS: { id: PairwiseTriageFilter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "model_a_won", label: "Model A Won" },
  { id: "model_b_won", label: "Model B Won" },
  { id: "disagreements", label: "Disagreements" },
  { id: "both_failed", label: "Both Failed" },
];

interface DiffsGateShipTabProps {
  comparison: CompareResponse | null;
  pairFilters: Record<string, PairwiseTriageFilter>;
  setPairFilters: React.Dispatch<React.SetStateAction<Record<string, PairwiseTriageFilter>>>;
  pairSliceSlugs: Record<string, string>;
  setPairSliceSlugs: React.Dispatch<React.SetStateAction<Record<string, string>>>;
  pairSliceResults: Record<string, SliceExportResponse>;
  exportingPairKey: string | null;
  triageByReceipt: Record<string, Record<string, SampleTriageItem>>;
  onExportPairSlice: (
    pairKey: string,
    baseline: string,
    challenger: string,
    metric: string,
    filter: PairwiseTriageFilter
  ) => void;
  onOpenExportPack: () => void;
  onOpenGateDrawer: () => void;
}

export function DiffsGateShipTab({
  comparison,
  pairFilters,
  setPairFilters,
  pairSliceSlugs,
  setPairSliceSlugs,
  pairSliceResults,
  exportingPairKey,
  triageByReceipt,
  onExportPairSlice,
  onOpenExportPack,
  onOpenGateDrawer,
}: DiffsGateShipTabProps) {
  return (
    <div className="space-y-5">
      {/* Ship & CI Gate Action Bar */}
      <section
        className="flex flex-wrap items-center justify-between gap-3 rounded-md border p-4"
        style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
      >
        <div className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
          Inspect item-level disagreements, export targeted failure slices into BYOT packs,
          verify CI regression gates, or download publication artifacts.
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={onOpenGateDrawer}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded border px-3 py-1.5 text-[13px] font-semibold"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
              color: "var(--text-primary)",
            }}
          >
            <ShieldCheck className="h-4 w-4" style={{ color: "var(--accent-emerald)" }} />
            Run CI Gate
          </button>
          <button
            type="button"
            onClick={onOpenExportPack}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded border px-3 py-1.5 text-[13px] font-semibold"
            style={{
              backgroundColor: "var(--accent-cyan-soft)",
              borderColor: "var(--accent-cyan)",
              color: "var(--accent-cyan)",
            }}
          >
            <Download className="h-4 w-4" />
            Export Pack
          </button>
        </div>
      </section>

      {!comparison || comparison.pairwise.length === 0 ? (
        <section
          className="rounded-md border p-6 text-[13px]"
          style={{
            backgroundColor: "var(--bg-surface)",
            borderColor: "var(--border-subtle)",
            color: "var(--text-secondary)",
          }}
        >
          Select at least two receipts and click <strong>Compare selected</strong> to inspect
          head-to-head sample diffs and export disagreement slices.
        </section>
      ) : (
        comparison.pairwise.map((pair) => {
          const pairKey = `${pair.baseline_id}::${pair.challenger_id}::${pair.metric}`;
          const activeFilter = pairFilters[pairKey] ?? "all";
          const filteredItems = pair.item_diffs.filter((item) => {
            if (activeFilter === "model_a_won") return item.baseline_score > item.challenger_score;
            if (activeFilter === "model_b_won") return item.challenger_score > item.baseline_score;
            if (activeFilter === "disagreements") {
              return item.baseline_score !== item.challenger_score;
            }
            if (activeFilter === "both_failed") {
              return item.baseline_score < 0.5 && item.challenger_score < 0.5;
            }
            return true;
          });
          const sliceRes = pairSliceResults[pairKey];

          return (
            <section
              key={pairKey}
              className="space-y-3 rounded-md border p-4"
              style={{
                backgroundColor: "var(--bg-surface)",
                borderColor: "var(--border-subtle)",
              }}
            >
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
                    Item diff ledger: {pair.baseline_id} vs {pair.challenger_id} ({pair.metric})
                  </h3>
                  <p className="font-mono-num text-[13px]" style={{ color: "var(--text-secondary)" }}>
                    Showing {filteredItems.length} of {pair.item_diffs.length} aligned samples
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div
                    role="group"
                    aria-label="Pairwise filter"
                    className="inline-flex flex-wrap divide-x overflow-hidden rounded border"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    {PAIRWISE_FILTER_OPTIONS.map((opt) => {
                      const active = activeFilter === opt.id;
                      return (
                        <button
                          key={opt.id}
                          type="button"
                          onClick={() =>
                            setPairFilters((prev) => ({ ...prev, [pairKey]: opt.id }))
                          }
                          className="cursor-pointer px-2.5 py-1 text-[13px] font-medium"
                          style={{
                            backgroundColor: active
                              ? "var(--accent-cyan-soft)"
                              : "var(--bg-elevated)",
                            color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                          }}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={pairSliceSlugs[pairKey] ?? ""}
                  onChange={(e) =>
                    setPairSliceSlugs((prev) => ({ ...prev, [pairKey]: e.target.value }))
                  }
                  placeholder="Optional slice slug..."
                  className="rounded border px-2.5 py-1 text-[13px]"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--text-primary)",
                  }}
                />
                <button
                  type="button"
                  disabled={exportingPairKey === pairKey}
                  onClick={() =>
                    onExportPairSlice(
                      pairKey,
                      pair.baseline_id,
                      pair.challenger_id,
                      pair.metric,
                      activeFilter
                    )
                  }
                  className="cursor-pointer rounded border px-3 py-1 text-[13px] font-semibold disabled:opacity-50"
                  style={{
                    backgroundColor: "var(--bg-elevated)",
                    borderColor: "var(--border-subtle)",
                    color: "var(--accent-cyan)",
                  }}
                >
                  {exportingPairKey === pairKey ? "Exporting..." : "Export slice as BYOT task"}
                </button>
                {sliceRes && (
                  <span className="font-mono-num text-[13px]" style={{ color: "var(--accent-emerald)" }}>
                    Exported {sliceRes.task_name} ({sliceRes.num_samples} items)
                  </span>
                )}
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-left text-[13px]">
                  <thead>
                    <tr style={{ borderBottom: "1px solid var(--border-subtle)" }}>
                      <th className="py-2 pr-3 font-semibold" style={{ color: "var(--text-secondary)" }}>
                        Sample
                      </th>
                      <th className="px-3 py-2 font-semibold" style={{ color: "var(--text-secondary)" }}>
                        Prompt / Target
                      </th>
                      <th className="px-3 py-2 font-semibold" style={{ color: "var(--text-secondary)" }}>
                        Baseline ({pair.baseline_id})
                      </th>
                      <th className="py-2 pl-3 font-semibold" style={{ color: "var(--text-secondary)" }}>
                        Challenger ({pair.challenger_id})
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredItems.slice(0, 100).map((item) => {
                      const tagsA =
                        triageByReceipt[pair.baseline_id]?.[item.sample_id]?.tags ?? [];
                      const tagsB =
                        triageByReceipt[pair.challenger_id]?.[item.sample_id]?.tags ?? [];
                      const allTags = Array.from(new Set([...tagsA, ...tagsB]));
                      return (
                        <tr
                          key={item.sample_id}
                          style={{ borderBottom: "1px solid var(--border-subtle)" }}
                        >
                          <td className="font-mono-num py-2.5 pr-3 align-top">
                            <div className="font-semibold" style={{ color: "var(--text-primary)" }}>
                              {item.sample_id}
                            </div>
                            {allTags.length > 0 && (
                              <div className="mt-1 flex flex-wrap gap-1">
                                {allTags.map((t) => (
                                  <span
                                    key={t}
                                    className="rounded border px-1.5 py-0.5 text-[13px]"
                                    style={{
                                      borderColor: "var(--accent-amber)",
                                      color: "var(--accent-amber)",
                                    }}
                                  >
                                    {t}
                                  </span>
                                ))}
                              </div>
                            )}
                          </td>
                          <td className="px-3 py-2.5 align-top" style={{ color: "var(--text-secondary)" }}>
                            <div className="line-clamp-2">{item.input_text}</div>
                            <div className="font-mono-num mt-1" style={{ color: "var(--text-muted)" }}>
                              Target: {String(item.target)}
                            </div>
                          </td>
                          <td className="px-3 py-2.5 align-top">
                            <div
                              className="font-mono-num font-semibold"
                              style={{
                                color:
                                  item.baseline_score >= 0.5
                                    ? "var(--accent-emerald)"
                                    : "var(--accent-rose)",
                              }}
                            >
                              {item.baseline_score.toFixed(2)}
                            </div>
                            <div className="font-mono-num line-clamp-2" style={{ color: "var(--text-primary)" }}>
                              {item.baseline_output}
                            </div>
                          </td>
                          <td className="py-2.5 pl-3 align-top">
                            <div
                              className="font-mono-num font-semibold"
                              style={{
                                color:
                                  item.challenger_score >= 0.5
                                    ? "var(--accent-emerald)"
                                    : "var(--accent-rose)",
                              }}
                            >
                              {item.challenger_score.toFixed(2)}
                            </div>
                            <div className="font-mono-num line-clamp-2" style={{ color: "var(--text-primary)" }}>
                              {item.challenger_output}
                            </div>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          );
        })
      )}
    </div>
  );
}
