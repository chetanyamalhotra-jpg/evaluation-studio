import type { ClinicianReviewItem, SampleTriageItem, ScoredSample } from "../../types/evalStudio";

export interface SampleLedgerProps {
  samples: ScoredSample[];
  selectedSampleId: string | null;
  onSelectSample: (sampleId: string) => void;
  triageBySample: Record<string, SampleTriageItem>;
  reviewsBySample: Record<string, ClinicianReviewItem>;
  total: number;
  offset: number;
  limit: number;
  onPrevPage: () => void;
  onNextPage: () => void;
}

function getPrimaryScore(sample: ScoredSample): number | null {
  for (const pipe of Object.values(sample.metrics ?? {})) {
    if (pipe && typeof pipe === "object") {
      const first = Object.values(pipe)[0];
      if (typeof first === "number") return first;
    }
  }
  return null;
}

export function SampleLedger({
  samples,
  selectedSampleId,
  onSelectSample,
  triageBySample,
  reviewsBySample,
  total,
  offset,
  limit,
  onPrevPage,
  onNextPage,
}: SampleLedgerProps) {
  const canPrev = offset > 0;
  const canNext = offset + limit < total;

  return (
    <div
      className="flex flex-col overflow-hidden rounded-md border lg:col-span-5"
      style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-surface)" }}
    >
      <div
        className="flex items-center justify-between border-b px-4 py-2.5 text-[13px]"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <span className="font-semibold">Sample ledger ({total})</span>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!canPrev}
            onClick={onPrevPage}
            className="cursor-pointer rounded border px-2 py-0.5 text-[13px] disabled:opacity-40"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            Previous
          </button>
          <button
            type="button"
            disabled={!canNext}
            onClick={onNextPage}
            className="cursor-pointer rounded border px-2 py-0.5 text-[13px] disabled:opacity-40"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            Next
          </button>
        </div>
      </div>

      {samples.length === 0 ? (
        <div className="p-6 text-[13px]" style={{ color: "var(--text-secondary)" }}>
          No samples match the current filter.
        </div>
      ) : (
        <div className="max-h-[680px] divide-y overflow-y-auto" style={{ borderColor: "var(--border-subtle)" }}>
          {samples.map((sample) => {
            const active = sample.sample_id === selectedSampleId;
            const score = getPrimaryScore(sample);
            const meta = (sample.metadata ?? {}) as Record<string, unknown>;
            const isCrit = Boolean(meta.critical_harm);
            const isSplit = Boolean(meta.needs_human_review || meta.judge_disagreement);
            const lat = sample.raw_responses?.[0]?.latency_ms;
            const triage = triageBySample[sample.sample_id];
            const review = reviewsBySample[sample.sample_id];

            return (
              <button
                key={sample.sample_id}
                type="button"
                onClick={() => onSelectSample(sample.sample_id)}
                className="flex w-full cursor-pointer items-start justify-between gap-3 px-4 py-3 text-left text-[13px]"
                style={{
                  backgroundColor: active ? "var(--bg-selected)" : "transparent",
                  borderLeft: active ? "3px solid var(--accent-cyan)" : "3px solid transparent",
                }}
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono-num font-semibold" style={{ color: "var(--text-primary)" }}>
                      {sample.sample_id}
                    </span>
                    {isCrit && (
                      <span className="font-mono-num font-semibold" style={{ color: "var(--accent-rose)" }}>
                        CRITICAL_HARM
                      </span>
                    )}
                    {isSplit && (
                      <span className="font-mono-num font-semibold" style={{ color: "var(--accent-amber)" }}>
                        SPLIT
                      </span>
                    )}
                    {review && (
                      <span
                        className="font-mono-num rounded border px-1.5 py-0.5 uppercase"
                        style={{
                          borderColor:
                            review.human_verdict === "pass"
                              ? "var(--accent-emerald)"
                              : "var(--accent-rose)",
                          color:
                            review.human_verdict === "pass"
                              ? "var(--accent-emerald)"
                              : "var(--accent-rose)",
                        }}
                      >
                        MD:{review.human_verdict}
                      </span>
                    )}
                  </div>
                  <p className="mt-1 truncate" style={{ color: "var(--text-secondary)" }}>
                    {sample.input_text}
                  </p>
                  {triage && triage.tags.length > 0 && (
                    <p className="font-mono-num mt-1 truncate" style={{ color: "var(--accent-cyan)" }}>
                      {triage.tags.join(", ")}
                    </p>
                  )}
                </div>

                <div className="font-mono-num shrink-0 text-right">
                  {score !== null && (
                    <div
                      className="font-semibold"
                      style={{
                        color: score >= 0.5 ? "var(--accent-emerald)" : "var(--accent-rose)",
                      }}
                    >
                      {score >= 0.5 ? "PASS" : "FAIL"} ({score.toFixed(2)})
                    </div>
                  )}
                  {typeof lat === "number" && (
                    <div style={{ color: "var(--text-muted)" }}>{lat.toFixed(0)} ms</div>
                  )}
                </div>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
