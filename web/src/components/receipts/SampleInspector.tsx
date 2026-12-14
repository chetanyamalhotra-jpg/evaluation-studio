import { AlertTriangle, ChevronDown, ChevronRight } from "lucide-react";
import { useEffect, useState } from "react";
import type { SampleTriageItem, ScoredSample } from "../../types/evalStudio";

export const BUILTIN_TRIAGE_TAGS = [
  "hallucination",
  "formatting",
  "omission",
  "overclaiming",
  "unit_error",
  "reasoning_truncation",
  "judge_disagreement",
] as const;

export interface SampleInspectorProps {
  sample: ScoredSample | null;
  triage: SampleTriageItem | undefined;
  onToggleTag: (sampleId: string, tag: string) => void;
  onSaveNote: (sampleId: string, note: string) => void;
  savingTriage: boolean;
}

export function SampleInspector({
  sample,
  triage,
  onToggleTag,
  onSaveNote,
  savingTriage,
}: SampleInspectorProps) {
  const [noteDraft, setNoteDraft] = useState("");
  const [thinkOpen, setThinkOpen] = useState(false);

  useEffect(() => {
    setNoteDraft(triage?.note ?? "");
    setThinkOpen(false);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sample?.sample_id]);

  if (!sample) {
    return (
      <div
        className="flex items-center justify-center rounded-md border p-8 text-[13px] lg:col-span-7"
        style={{
          borderColor: "var(--border-subtle)",
          backgroundColor: "var(--bg-surface)",
          color: "var(--text-secondary)",
        }}
      >
        Select a sample from the ledger to inspect prompt, model output, reasoning trace, and triage tags.
      </div>
    );
  }

  const rawResp = sample.raw_responses?.[0];
  const meta = (sample.metadata ?? {}) as Record<string, unknown>;
  const isCrit = Boolean(meta.critical_harm);
  const harmSeverity = String(meta.harm_severity ?? "critical");
  const harmReason = String(meta.harm_reason ?? "");
  const judgeVerdicts = Array.isArray(meta.judge_verdicts)
    ? (meta.judge_verdicts as Array<{
        judge_model_id?: string;
        score?: number;
        rationale?: string;
      }>)
    : [];

  const usage = rawResp?.usage;
  const totalOutTokens = Math.max(1, (usage?.completion_tokens ?? 0) + (usage?.reasoning_tokens ?? 0));
  const thinkPct = usage?.reasoning_tokens
    ? Math.min(100, Math.round((usage.reasoning_tokens / totalOutTokens) * 100))
    : 0;

  const activeTags = triage?.tags ?? [];

  return (
    <div
      className="flex flex-col gap-4 rounded-md border p-5 text-[13px] lg:col-span-7"
      style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-surface)" }}
    >
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-b pb-3"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div>
          <h3 className="font-mono-num text-[15px] font-semibold">
            Sample: {sample.sample_id}
          </h3>
          <p className="font-mono-num" style={{ color: "var(--text-muted)" }}>
            doc={(sample.doc_hash ?? "").slice(0, 8)} | prompt={(sample.prompt_hash ?? "").slice(0, 8)}
            {typeof rawResp?.latency_ms === "number" ? ` | ${rawResp.latency_ms.toFixed(1)} ms` : ""}
          </p>
        </div>
      </div>

      {isCrit && (
        <div
          role="alert"
          className="flex items-start gap-2.5 rounded-md border p-3"
          style={{
            borderColor: "var(--accent-rose)",
            backgroundColor: "rgba(244, 63, 94, 0.08)",
            color: "var(--accent-rose)",
          }}
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <p className="font-semibold">Critical Harm Flagged ({harmSeverity})</p>
            {harmReason && <p style={{ color: "var(--text-primary)" }}>{harmReason}</p>}
          </div>
        </div>
      )}

      <div className="space-y-3">
        <div>
          <span className="font-semibold" style={{ color: "var(--text-secondary)" }}>
            Prompt
          </span>
          <pre
            className="font-mono-num mt-1 max-h-40 overflow-auto rounded border p-3 whitespace-pre-wrap"
            style={{
              borderColor: "var(--border-subtle)",
              backgroundColor: "var(--bg-code)",
            }}
          >
            {sample.input_text}
          </pre>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          <div>
            <span className="font-semibold" style={{ color: "var(--text-secondary)" }}>
              Reference target
            </span>
            <pre
              className="font-mono-num mt-1 max-h-36 overflow-auto rounded border p-3 whitespace-pre-wrap"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-code)",
              }}
            >
              {Array.isArray(sample.target) ? sample.target.join(", ") : String(sample.target)}
            </pre>
          </div>
          <div>
            <span className="font-semibold" style={{ color: "var(--text-secondary)" }}>
              Model output
            </span>
            <pre
              className="font-mono-num mt-1 max-h-36 overflow-auto rounded border p-3 whitespace-pre-wrap"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-code)",
              }}
            >
              {rawResp?.text || "(empty)"}
            </pre>
          </div>
        </div>
      </div>

      {rawResp?.reasoning_trace && (
        <div className="rounded border p-3" style={{ borderColor: "var(--border-subtle)" }}>
          <button
            type="button"
            onClick={() => setThinkOpen((v) => !v)}
            className="flex w-full cursor-pointer items-center justify-between font-semibold"
            style={{ color: "var(--accent-cyan)" }}
          >
            <span className="inline-flex items-center gap-1.5">
              {thinkOpen ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
              Reasoning trace ({usage?.reasoning_tokens ?? 0} thinking tokens, {thinkPct}% share)
            </span>
            {rawResp.thinking_truncated && (
              <span style={{ color: "var(--accent-amber)" }}>TRUNCATED</span>
            )}
          </button>
          {thinkOpen && (
            <pre
              className="font-mono-num mt-2 max-h-56 overflow-auto rounded border p-3 whitespace-pre-wrap"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-code)",
                color: "var(--text-secondary)",
              }}
            >
              {rawResp.reasoning_trace}
            </pre>
          )}
        </div>
      )}

      {judgeVerdicts.length > 0 && (
        <div className="space-y-2 rounded border p-3" style={{ borderColor: "var(--border-subtle)" }}>
          <p className="font-semibold">Per-judge verdicts ({judgeVerdicts.length})</p>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {judgeVerdicts.map((jv, idx) => (
              <div
                key={idx}
                className="rounded border p-2.5"
                style={{
                  borderColor: "var(--border-subtle)",
                  backgroundColor: "var(--bg-elevated)",
                }}
              >
                <div className="font-mono-num flex items-center justify-between font-semibold">
                  <span>{jv.judge_model_id ?? `Judge ${idx + 1}`}</span>
                  <span
                    style={{
                      color:
                        (jv.score ?? 0) >= 0.5 ? "var(--accent-emerald)" : "var(--accent-rose)",
                    }}
                  >
                    {typeof jv.score === "number" ? jv.score.toFixed(2) : "N/A"}
                  </span>
                </div>
                {jv.rationale && (
                  <p className="mt-1" style={{ color: "var(--text-secondary)" }}>
                    {jv.rationale}
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="space-y-2.5 border-t pt-3" style={{ borderColor: "var(--border-subtle)" }}>
        <p className="font-semibold">Failure triage &amp; reviewer notes</p>
        <div className="flex flex-wrap gap-1.5">
          {BUILTIN_TRIAGE_TAGS.map((tag, idx) => {
            const active = activeTags.includes(tag);
            return (
              <button
                key={tag}
                type="button"
                disabled={savingTriage}
                title={`Shortcut: ${idx + 1}`}
                onClick={() => onToggleTag(sample.sample_id, tag)}
                className={`font-mono-num cursor-pointer rounded border px-2.5 py-1 text-[13px] ${
                  active ? "glass-control" : ""
                }`}
                style={{
                  borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                  color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                }}
              >
                {tag}
              </button>
            );
          })}
        </div>

        <div className="flex gap-2">
          <input
            aria-label="Reviewer note"
            value={noteDraft}
            onChange={(e) => setNoteDraft(e.target.value)}
            placeholder="Add concise clinical failure note..."
            className="input-control flex-1 px-3 py-1.5 text-[13px]"
          />
          <button
            type="button"
            disabled={savingTriage}
            onClick={() => onSaveNote(sample.sample_id, noteDraft)}
            className="telemetry-transition cursor-pointer rounded-md border px-3 py-1.5 text-[13px] font-semibold hover:opacity-90"
            style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
          >
            Save note
          </button>
        </div>
      </div>

      <div
        className="font-mono-num border-t pt-2 text-[13px]"
        style={{ borderColor: "var(--border-subtle)", color: "var(--text-muted)" }}
      >
        Shortcuts: j/k navigate | 1-7 toggle tag | p/f/h/u grade in Review Mode
      </div>
    </div>
  );
}
