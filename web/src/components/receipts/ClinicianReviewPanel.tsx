import type {
  ClinicianReviewItem,
  ClinicianVerdict,
  ReceiptCalibrationResponse,
} from "../../types/evalStudio";

export type ReviewQueueFilter =
  | "all"
  | "needs_human_review"
  | "critical_harm"
  | "ungraded";

export interface ClinicianReviewPanelProps {
  sampleId: string | null;
  currentReview: ClinicianReviewItem | undefined;
  queue: ReviewQueueFilter;
  onChangeQueue: (next: ReviewQueueFilter) => void;
  onSubmitVerdict: (sampleId: string, verdict: ClinicianVerdict | null) => void;
  calibration: ReceiptCalibrationResponse | null;
  savingReview: boolean;
}

export function ClinicianReviewPanel({
  sampleId,
  currentReview,
  queue,
  onChangeQueue,
  onSubmitVerdict,
  calibration,
  savingReview,
}: ClinicianReviewPanelProps) {
  return (
    <div
      className="space-y-3 rounded-md border p-4 text-[13px]"
      style={{
        borderColor: "var(--accent-emerald)",
        backgroundColor: "var(--bg-surface)",
      }}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-semibold" style={{ color: "var(--accent-emerald)" }}>
            Clinician Review Queue:
          </span>
          {(
            [
              { id: "all", label: "All" },
              { id: "needs_human_review", label: "Judge Splits" },
              { id: "critical_harm", label: "Critical Harm" },
              { id: "ungraded", label: "Ungraded" },
            ] as const
          ).map((qOpt) => {
            const active = queue === qOpt.id;
            return (
              <button
                key={qOpt.id}
                type="button"
                onClick={() => onChangeQueue(qOpt.id)}
                className={`cursor-pointer rounded border px-2.5 py-1 font-medium ${
                  active ? "glass-control" : ""
                }`}
                style={{
                  borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                  color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                }}
              >
                {qOpt.label}
              </button>
            );
          })}
        </div>

        {sampleId && (
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono-num mr-1" style={{ color: "var(--text-muted)" }}>
              Grade {sampleId}:
            </span>
            <button
              type="button"
              disabled={savingReview}
              onClick={() => onSubmitVerdict(sampleId, "pass")}
              className="cursor-pointer rounded border px-2.5 py-1 font-semibold"
              style={{
                borderColor: "var(--accent-emerald)",
                backgroundColor:
                  currentReview?.human_verdict === "pass"
                    ? "rgba(16, 185, 129, 0.16)"
                    : "transparent",
                color: "var(--accent-emerald)",
              }}
            >
              Pass (p)
            </button>
            <button
              type="button"
              disabled={savingReview}
              onClick={() => onSubmitVerdict(sampleId, "fail")}
              className="cursor-pointer rounded border px-2.5 py-1 font-semibold"
              style={{
                borderColor: "var(--accent-amber)",
                backgroundColor:
                  currentReview?.human_verdict === "fail"
                    ? "rgba(245, 158, 11, 0.16)"
                    : "transparent",
                color: "var(--accent-amber)",
              }}
            >
              Fail (f)
            </button>
            <button
              type="button"
              disabled={savingReview}
              onClick={() => onSubmitVerdict(sampleId, "critical_harm")}
              className="cursor-pointer rounded border px-2.5 py-1 font-semibold"
              style={{
                borderColor: "var(--accent-rose)",
                backgroundColor:
                  currentReview?.human_verdict === "critical_harm"
                    ? "rgba(244, 63, 94, 0.16)"
                    : "transparent",
                color: "var(--accent-rose)",
              }}
            >
              Critical Harm (h)
            </button>
            <button
              type="button"
              disabled={savingReview || !currentReview}
              onClick={() => onSubmitVerdict(sampleId, null)}
              className="cursor-pointer rounded border px-2.5 py-1 disabled:opacity-40"
              style={{ borderColor: "var(--border-subtle)", color: "var(--text-secondary)" }}
            >
              Clear (u)
            </button>
          </div>
        )}
      </div>

      {calibration && (
        <div
          className="structural-grid grid-cols-2 sm:grid-cols-6"
          aria-label="Live clinician calibration readout"
        >
          <div className="p-2.5" style={{ backgroundColor: "var(--bg-elevated)" }}>
            <span style={{ color: "var(--text-muted)" }}>Graded</span>
            <p className="font-mono-num font-semibold">
              {calibration.graded_count}/{calibration.total_samples}
            </p>
          </div>
          <div className="p-2.5" style={{ backgroundColor: "var(--bg-elevated)" }}>
            <span style={{ color: "var(--text-muted)" }}>Gwet&apos;s AC1</span>
            <p className="font-mono-num font-semibold" style={{ color: "var(--accent-cyan)" }}>
              {calibration.gwets_ac1 != null ? calibration.gwets_ac1.toFixed(3) : "N/A"}
            </p>
          </div>
          <div className="p-2.5" style={{ backgroundColor: "var(--bg-elevated)" }}>
            <span style={{ color: "var(--text-muted)" }}>Cohen&apos;s kappa</span>
            <p className="font-mono-num font-semibold">
              {calibration.cohens_kappa != null ? calibration.cohens_kappa.toFixed(3) : "N/A"}
            </p>
          </div>
          <div className="p-2.5" style={{ backgroundColor: "var(--bg-elevated)" }}>
            <span style={{ color: "var(--text-muted)" }}>Sensitivity</span>
            <p className="font-mono-num font-semibold">
              {calibration.sensitivity != null
                ? `${(calibration.sensitivity * 100).toFixed(1)}%`
                : "N/A"}
            </p>
          </div>
          <div className="p-2.5" style={{ backgroundColor: "var(--bg-elevated)" }}>
            <span style={{ color: "var(--text-muted)" }}>Specificity</span>
            <p className="font-mono-num font-semibold">
              {calibration.specificity != null
                ? `${(calibration.specificity * 100).toFixed(1)}%`
                : "N/A"}
            </p>
          </div>
          <div className="p-2.5" style={{ backgroundColor: "var(--bg-elevated)" }}>
            <span style={{ color: "var(--text-muted)" }}>Rogan-Gladen Acc</span>
            <p className="font-mono-num font-semibold" style={{ color: "var(--accent-emerald)" }}>
              {calibration.rogan_gladen_accuracy != null
                ? `${(calibration.rogan_gladen_accuracy * 100).toFixed(1)}%`
                : "N/A"}
            </p>
          </div>
        </div>
      )}

      {calibration && calibration.warnings.length > 0 && (
        <ul
          className="space-y-1 text-[13px]"
          style={{ color: "var(--accent-amber)" }}
          aria-label="Calibration warnings"
        >
          {calibration.warnings.map((w) => (
            <li key={w}>{w}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
