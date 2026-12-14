import { Activity, ArrowRight, CheckCircle2, X, XCircle } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { useJobTray } from "../../context/JobTrayContext";
import { formatUsd } from "../../utils/format";

export function JobTray() {
  const { jobs, dismissJob } = useJobTray();
  const navigate = useNavigate();

  if (jobs.length === 0) {
    return null;
  }

  return (
    <aside
      aria-label="Active job tray"
      className="fixed right-4 bottom-4 z-40 flex w-80 max-w-[calc(100vw-2rem)] flex-col gap-2"
    >
      {jobs.map((job) => {
        const pct = job.total > 0 ? Math.min(100, Math.round((job.completed / job.total) * 100)) : 0;
        const isDone = job.status === "completed";
        const isErr = job.status === "failed" || job.status === "budget_exceeded";

        return (
          <div
            key={job.jobId}
            className="glass-floating rounded-md p-3 text-[13px]"
            style={{ color: "var(--text-primary)" }}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex min-w-0 items-center gap-2">
                {isDone ? (
                  <CheckCircle2
                    className="h-4 w-4 shrink-0"
                    style={{ color: "var(--accent-emerald)" }}
                  />
                ) : isErr ? (
                  <XCircle className="h-4 w-4 shrink-0" style={{ color: "var(--accent-rose)" }} />
                ) : (
                  <Activity
                    className="h-4 w-4 shrink-0"
                    style={{ color: "var(--accent-cyan)" }}
                  />
                )}
                <span className="truncate font-semibold">{job.label}</span>
              </div>
              <button
                type="button"
                aria-label={`Dismiss job ${job.label}`}
                onClick={() => dismissJob(job.jobId)}
                className="cursor-pointer rounded p-0.5 hover:opacity-80"
                style={{ color: "var(--text-muted)" }}
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="font-mono-num mt-1.5 flex items-center justify-between text-[13px]">
              <span style={{ color: "var(--text-secondary)" }}>
                {job.completed}/{job.total} ({pct}%)
              </span>
              <span style={{ color: "var(--accent-cyan)" }}>
                {formatUsd(job.spentUsd)}
                {job.lastLatencyMs != null ? ` · ${job.lastLatencyMs.toFixed(0)}ms` : ""}
              </span>
            </div>

            <div
              className="mt-2 h-1.5 w-full overflow-hidden rounded-sm"
              style={{ backgroundColor: "var(--bg-elevated)" }}
            >
              <div
                className="h-full"
                style={{
                  width: `${pct}%`,
                  backgroundColor: isErr
                    ? "var(--accent-rose)"
                    : isDone
                      ? "var(--accent-emerald)"
                      : "var(--accent-cyan)",
                }}
              />
            </div>

            {job.error && (
              <p className="mt-1.5 truncate text-[13px]" style={{ color: "var(--accent-rose)" }}>
                {job.error}
              </p>
            )}

            {isDone && job.kind === "ablation" && job.receiptIds && job.receiptIds.length > 0 ? (
              <button
                type="button"
                onClick={() => {
                  navigate(
                    `/compare?runs=${encodeURIComponent(job.receiptIds!.join(","))}&tab=ablations`
                  );
                  dismissJob(job.jobId);
                }}
                className="mt-2 inline-flex cursor-pointer items-center gap-1 text-[13px] font-semibold hover:opacity-85"
                style={{ color: "var(--accent-emerald)" }}
              >
                Inspect sweep <ArrowRight className="h-3.5 w-3.5" />
              </button>
            ) : (
              isDone &&
              job.receiptDir && (
                <button
                  type="button"
                  onClick={() => {
                    navigate(`/receipts?receipt=${encodeURIComponent(job.receiptDir!)}`);
                    dismissJob(job.jobId);
                  }}
                  className="mt-2 inline-flex cursor-pointer items-center gap-1 text-[13px] font-semibold hover:opacity-85"
                  style={{ color: "var(--accent-emerald)" }}
                >
                  Open receipt <ArrowRight className="h-3.5 w-3.5" />
                </button>
              )
            )}
          </div>
        );
      })}
    </aside>
  );
}
