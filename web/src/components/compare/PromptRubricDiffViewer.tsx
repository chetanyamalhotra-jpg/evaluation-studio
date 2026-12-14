import type { PromptRubricDiff } from "../../types/evalStudio";

interface PromptRubricDiffViewerProps {
  diffs?: PromptRubricDiff[] | null;
}

const FIELD_LABELS: Record<string, string> = {
  system_prompt: "System Prompt",
  prompt_template: "Prompt Template",
  judge_rubric: "Judge Rubric",
};

export function PromptRubricDiffViewer({ diffs }: PromptRubricDiffViewerProps) {
  if (!diffs || diffs.length === 0) {
    return null;
  }

  return (
    <section
      className="space-y-4 rounded-md border p-4"
      style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
    >
      <div>
        <h3 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
          Prompt and rubric diff viewer
        </h3>
        <p className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
          Secret-redacted line diffs across System Prompt, Prompt Template, and Judge Rubric
          between baseline and candidate arms.
        </p>
      </div>

      <div className="space-y-4">
        {diffs.map((diff) => (
          <div
            key={`${diff.baseline_id}-${diff.candidate_id}`}
            className="rounded border p-3"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-[13px]">
              <span className="font-semibold" style={{ color: "var(--text-primary)" }}>
                {diff.candidate_id} vs {diff.baseline_id}
              </span>
              <span
                className="font-mono-num"
                style={{ color: diff.has_changes ? "var(--accent-cyan)" : "var(--text-muted)" }}
              >
                {diff.has_changes ? "Modified" : "Identical"}
              </span>
            </div>

            {!diff.has_changes ? (
              <p className="text-[13px]" style={{ color: "var(--text-muted)" }}>
                No prompt or rubric differences detected.
              </p>
            ) : (
              <div className="space-y-3">
                {diff.fields
                  .filter((f) => f.changed)
                  .map((field) => (
                    <div
                      key={field.field}
                      className="overflow-hidden rounded border"
                      style={{
                        borderColor: "var(--border-subtle)",
                        backgroundColor: "var(--bg-surface)",
                      }}
                    >
                      <div
                        className="flex items-center justify-between border-b px-3 py-1.5 text-[13px]"
                        style={{ borderColor: "var(--border-subtle)" }}
                      >
                        <span className="font-semibold" style={{ color: "var(--text-primary)" }}>
                          {FIELD_LABELS[field.field] ?? field.field}
                        </span>
                        <span className="font-mono-num" style={{ color: "var(--text-muted)" }}>
                          {field.baseline_hash ?? "none"} -&gt; {field.candidate_hash ?? "none"}
                        </span>
                      </div>

                      {field.hash_only_changed ? (
                        <div className="px-3 py-2 text-[13px]" style={{ color: "var(--accent-amber)" }}>
                          Hash changed on legacy receipt without stored prompt snapshot.
                        </div>
                      ) : (
                        <div className="font-mono-num overflow-x-auto py-1 text-[13px] leading-relaxed">
                          {field.lines.map((line, idx) => {
                            const bg =
                              line.kind === "added"
                                ? "rgba(16, 185, 129, 0.14)"
                                : line.kind === "removed"
                                  ? "rgba(244, 63, 94, 0.14)"
                                  : "transparent";
                            const fg =
                              line.kind === "added"
                                ? "var(--accent-emerald)"
                                : line.kind === "removed"
                                  ? "var(--accent-rose)"
                                  : "var(--text-secondary)";
                            const prefix =
                              line.kind === "added" ? "+ " : line.kind === "removed" ? "- " : "  ";
                            return (
                              <div
                                key={idx}
                                className="whitespace-pre-wrap px-3 py-0.5"
                                style={{ backgroundColor: bg, color: fg }}
                              >
                                {prefix}
                                {line.text}
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
