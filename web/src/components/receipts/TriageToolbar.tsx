import { Play, Search, Stethoscope } from "lucide-react";
import type { SingleTriageFilter, SliceExportResponse, TriageSummaryResponse } from "../../types/evalStudio";

export const TRIAGE_FILTER_OPTIONS: Array<{ id: SingleTriageFilter; label: string }> = [
  { id: "all", label: "All" },
  { id: "critical_harm", label: "Critical Harm" },
  { id: "needs_human_review", label: "Judge Split (Human Review)" },
  { id: "judge_pass_exact_fail", label: "Judge Pass / Exact Fail" },
  { id: "clinical_norm_rescue", label: "Clinical Norm Rescue" },
  { id: "truncated_thinking", label: "Truncated" },
  { id: "latency_outlier", label: "Latency Outlier" },
  { id: "errors_only", label: "Errors" },
  { id: "tagged", label: "Tagged" },
];

export interface TriageToolbarProps {
  triageFilter: SingleTriageFilter;
  onChangeTriageFilter: (next: SingleTriageFilter) => void;
  triageSummary: TriageSummaryResponse | null;
  statusFilter: "all" | "passed" | "failed" | "truncated";
  onChangeStatusFilter: (next: "all" | "passed" | "failed" | "truncated") => void;
  searchQuery: string;
  onChangeSearchQuery: (next: string) => void;
  reviewMode: boolean;
  onToggleReviewMode: () => void;
  sliceSlug: string;
  onChangeSliceSlug: (next: string) => void;
  exportingSlice: boolean;
  onExportSlice: () => void;
  sliceExported: SliceExportResponse | null;
  onRunExportedSlice: (taskPath: string) => void;
}

export function TriageToolbar({
  triageFilter,
  onChangeTriageFilter,
  triageSummary,
  statusFilter,
  onChangeStatusFilter,
  searchQuery,
  onChangeSearchQuery,
  reviewMode,
  onToggleReviewMode,
  sliceSlug,
  onChangeSliceSlug,
  exportingSlice,
  onExportSlice,
  sliceExported,
  onRunExportedSlice,
}: TriageToolbarProps) {
  return (
    <div
      className="glass-chrome sticky top-14 z-20 space-y-3 rounded-md border p-3.5"
      style={{ borderColor: "var(--border-subtle)" }}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {TRIAGE_FILTER_OPTIONS.map((opt) => {
            const active = triageFilter === opt.id;
            const count = triageSummary?.filter_counts?.[opt.id];
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => onChangeTriageFilter(opt.id)}
                className={`telemetry-transition cursor-pointer rounded-md border px-2.5 py-1 text-[13px] font-medium ${
                  active ? "glass-control" : ""
                }`}
                style={{
                  borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                  color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                }}
              >
                {opt.label}
                {typeof count === "number" ? ` (${count})` : ""}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onToggleReviewMode}
          aria-pressed={reviewMode}
          className={`telemetry-transition inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 text-[13px] font-semibold ${
            reviewMode ? "glass-control" : ""
          }`}
          style={{
            borderColor: reviewMode ? "var(--accent-emerald)" : "var(--border-subtle)",
            color: reviewMode ? "var(--accent-emerald)" : "var(--text-primary)",
          }}
        >
          <Stethoscope className="h-4 w-4" />
          {reviewMode ? "Review Mode: ON" : "Review Mode"}
        </button>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search
              className="pointer-events-none absolute top-2.5 left-2.5 h-4 w-4"
              style={{ color: "var(--text-muted)" }}
            />
            <input
              value={searchQuery}
              onChange={(e) => onChangeSearchQuery(e.target.value)}
              placeholder="Search prompt, response, or sample ID..."
              aria-label="Search samples"
              className="input-control w-64 py-1.5 pr-3 pl-8 text-[13px]"
            />
          </div>
          <select
            aria-label="Filter sample status"
            value={statusFilter}
            onChange={(e) =>
              onChangeStatusFilter(
                e.target.value as "all" | "passed" | "failed" | "truncated"
              )
            }
            className="input-control px-2.5 py-1.5 text-[13px]"
          >
            <option value="all">All statuses</option>
            <option value="passed">Passed</option>
            <option value="failed">Failed</option>
            <option value="truncated">Truncated</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            aria-label="BYOT slice task slug"
            value={sliceSlug}
            onChange={(e) => onChangeSliceSlug(e.target.value)}
            placeholder="slice-slug"
            className="input-control font-mono-num w-44 px-2.5 py-1.5 text-[13px]"
          />
          <button
            type="button"
            disabled={exportingSlice || !sliceSlug.trim()}
            onClick={onExportSlice}
            className="telemetry-transition cursor-pointer rounded-md border px-3 py-1.5 text-[13px] font-semibold hover:opacity-90 disabled:opacity-40"
            style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
          >
            {exportingSlice ? "Exporting..." : "Export slice as BYOT task"}
          </button>
          {sliceExported && (
            <>
              <span className="font-mono-num text-[13px]" style={{ color: "var(--accent-emerald)" }}>
                Exported {sliceExported.task_name} ({sliceExported.num_samples} items)
              </span>
              <button
                type="button"
                onClick={() => onRunExportedSlice(sliceExported.task_path)}
                className="inline-flex cursor-pointer items-center gap-1 rounded-md px-2.5 py-1.5 text-[13px] font-semibold"
                style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
              >
                <Play className="h-3.5 w-3.5" /> Run Exported Slice
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
