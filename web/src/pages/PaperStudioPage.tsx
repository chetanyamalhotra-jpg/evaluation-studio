import { AlertTriangle, ChevronDown, ChevronRight, FileText, Globe, Lock, Play, Table2, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import { Card, CodeBlock, ErrorBanner, StatusBadge } from "../components/common";
import { useSafeNavigate } from "../hooks/useSafeNav";
import type {
  ByopFetchResponse,
  CompiledSuiteSummary,
  ExtractedItem,
  PaperCompileResponse,
  PaperExtractionMode,
  PaperLockResponse,
  PaperSampleSummary,
  PaperTableSchema,
} from "../types/evalStudio";
import { shortHash } from "../utils/format";

export function PaperStudioPage() {
  const navigate = useSafeNavigate();
  const [samples, setSamples] = useState<PaperSampleSummary[]>([]);
  const [compiledSuites, setCompiledSuites] = useState<CompiledSuiteSummary[]>([]);
  const [paperPath, setPaperPath] = useState("");
  const [suiteName, setSuiteName] = useState("clinical_paper_suite");
  const [mode, setMode] = useState<"heuristic" | "mock" | "http-byok">("mock");
  const [extractionMode, setExtractionMode] = useState<PaperExtractionMode>("mode_a");
  const [fetchIdentifier, setFetchIdentifier] = useState("");
  const [fetchedPaper, setFetchedPaper] = useState<ByopFetchResponse | null>(null);
  const [tablesOpen, setTablesOpen] = useState(true);
  const [compiled, setCompiled] = useState<PaperCompileResponse | null>(null);
  const [editableItems, setEditableItems] = useState<ExtractedItem[]>([]);
  const [locked, setLocked] = useState<PaperLockResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refreshPapers = async () => {
    try {
      const res = await api.listPapers();
      setSamples(res.samples);
      setCompiledSuites(res.compiled_suites);
      if (res.samples.length > 0 && !paperPath) {
        setPaperPath(res.samples[0]!.path);
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to list papers.");
    }
  };

  useEffect(() => {
    void refreshPapers();
  }, []);

  const handleUpload = async (file: File | undefined) => {
    if (!file) return;
    setBusy(true);
    setError(null);
    try {
      const up = await api.uploadPaper(file);
      setPaperPath(up.paper_path);
      setSuiteName(up.filename.replace(/\.[^.]+$/, "") + "_suite");
      await refreshPapers();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Paper upload failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleFetchById = async () => {
    const trimmed = fetchIdentifier.trim();
    if (!trimmed) return;
    setBusy(true);
    setError(null);
    setCompiled(null);
    setLocked(null);
    try {
      const res = await api.fetchPaper(trimmed);
      setFetchedPaper(res);
      setPaperPath(res.saved_path);
      const slug = res.paper_id.replace(/[^A-Za-z0-9._-]+/g, "_");
      setSuiteName(`${slug}_suite`);
      await refreshPapers();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Paper fetch failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleCompile = async () => {
    if (!paperPath) return;
    setBusy(true);
    setError(null);
    setLocked(null);
    try {
      const res = await api.compilePaper({
        paper_path: paperPath,
        suite_name: suiteName,
        mode,
        extraction_mode: extractionMode,
      });
      setCompiled(res);
      setEditableItems(res.approved_items);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Compilation failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleLock = async () => {
    if (!compiled || editableItems.length === 0) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.lockPaperSuite({
        paper_path: compiled.source_path,
        suite_name: suiteName,
        extractor_model: compiled.extractor_model,
        verifier_model: compiled.verifier_model,
        items: editableItems,
      });
      setLocked(res);
      await refreshPapers();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "SHA-256 locking failed.");
    } finally {
      setBusy(false);
    }
  };

  const previewTables: PaperTableSchema[] =
    compiled?.tables && compiled.tables.length > 0
      ? compiled.tables
      : (fetchedPaper?.tables ?? []);

  return (
    <div className="space-y-6">
      <div>
        <h1
          className="text-[26px] font-semibold tracking-[-0.03em]"
          style={{ color: "var(--text-primary)" }}
        >
          Compile scientific papers into benchmarks
        </h1>
        <p className="text-ui-base mt-1 max-w-[64ch]" style={{ color: "var(--text-secondary)" }}>
          Extract citation-grounded questions, audit Stage 2 answerability verification, and lock immutable SHA-256 suites.
        </p>
      </div>

      {error && <ErrorBanner error={error} />}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card
          title="Source paper and compiler pipeline"
          subtitle="Upload .md, .txt, or .pdf manuscripts and select an extraction backend"
          className="lg:col-span-8"
        >
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <label className="text-ui-sm block space-y-1.5">
              <span style={{ color: "var(--text-secondary)" }}>Select paper</span>
              <select
                value={paperPath}
                onChange={(e) => setPaperPath(e.target.value)}
                className="input-control w-full px-3 py-2"
              >
                {samples.map((s) => (
                  <option key={s.path} value={s.path}>
                    {s.name} ({s.path})
                  </option>
                ))}
              </select>
            </label>

            <label className="text-ui-sm block space-y-1.5">
              <span style={{ color: "var(--text-secondary)" }}>Upload manuscript</span>
              <div
                className="input-control flex items-center gap-2 border-dashed px-3 py-1.5"
              >
                <Upload className="h-4 w-4 shrink-0" style={{ color: "var(--accent-cyan)" }} />
                <input
                  type="file"
                  accept=".md,.txt,.pdf"
                  onChange={(e) => void handleUpload(e.target.files?.[0])}
                  className="text-ui-sm w-full cursor-pointer"
                />
              </div>
            </label>

            <label className="text-ui-sm block space-y-1.5">
              <span style={{ color: "var(--text-secondary)" }}>Suite name</span>
              <input
                value={suiteName}
                onChange={(e) => setSuiteName(e.target.value)}
                className="input-control font-mono-num w-full px-3 py-2"
              />
            </label>

            <div className="text-ui-sm space-y-1.5">
              <span className="block" style={{ color: "var(--text-secondary)" }}>
                Import by ID (arXiv, PMID, PMCID)
              </span>
              <div className="flex gap-2">
                <input
                  value={fetchIdentifier}
                  onChange={(e) => setFetchIdentifier(e.target.value)}
                  placeholder="arxiv:2401.12345 or pmcid:PMC10987654"
                  className="input-control font-mono-num w-full px-3 py-2"
                />
                <button
                  type="button"
                  disabled={busy || !fetchIdentifier.trim()}
                  onClick={() => void handleFetchById()}
                  className="telemetry-transition text-ui-sm inline-flex shrink-0 cursor-pointer items-center gap-1.5 rounded-md border px-3 py-2 font-semibold hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
                  style={{
                    borderColor: "var(--accent-cyan)",
                    color: "var(--accent-cyan)",
                    backgroundColor: "var(--bg-elevated)",
                  }}
                >
                  <Globe className="h-4 w-4" /> Fetch Paper
                </button>
              </div>
            </div>

            <div className="text-ui-sm space-y-1.5 sm:col-span-2">
              <span className="block" style={{ color: "var(--text-secondary)" }}>
                Extraction rigor mode
              </span>
              <div
                role="radiogroup"
                aria-label="Extraction rigor mode"
                className="inline-flex w-full divide-x overflow-hidden rounded-md border"
                style={{ borderColor: "var(--border-subtle)" }}
              >
                {(
                  [
                    { id: "mode_a", label: "Mode A (Comprehension)" },
                    { id: "mode_b", label: "Mode B (Claims, Tables & Limitations)" },
                  ] as const
                ).map((em) => {
                  const active = extractionMode === em.id;
                  return (
                    <button
                      key={em.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => setExtractionMode(em.id)}
                      className="telemetry-transition text-ui-sm flex-1 cursor-pointer px-3 py-2 font-medium"
                      style={{
                        backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-elevated)",
                        color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                      }}
                    >
                      {em.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="text-ui-sm space-y-1.5">
              <span className="block" style={{ color: "var(--text-secondary)" }}>
                Compiler mode
              </span>
              <div
                role="radiogroup"
                aria-label="Compiler mode"
                className="inline-flex w-full divide-x overflow-hidden rounded-md border"
                style={{ borderColor: "var(--border-subtle)" }}
              >
                {(
                  [
                    { id: "mock", label: "Mock" },
                    { id: "heuristic", label: "Heuristic" },
                    { id: "http-byok", label: "HTTP BYOK" },
                  ] as const
                ).map((m) => {
                  const active = mode === m.id;
                  return (
                    <button
                      key={m.id}
                      type="button"
                      role="radio"
                      aria-checked={active}
                      onClick={() => setMode(m.id)}
                      className="telemetry-transition text-ui-sm flex-1 cursor-pointer px-3 py-2 font-medium"
                      style={{
                        backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-elevated)",
                        color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                      }}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <div className="mt-5 flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={busy || !paperPath}
              onClick={() => void handleCompile()}
              className="telemetry-transition text-ui-base inline-flex cursor-pointer items-center gap-2 rounded-md px-4 py-2 font-semibold hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
              style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
            >
              <FileText className="h-4 w-4" /> Run two-stage compiler
            </button>
            {compiled && editableItems.length > 0 && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void handleLock()}
                className="telemetry-transition text-ui-base inline-flex cursor-pointer items-center gap-2 rounded-md px-4 py-2 font-semibold hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50"
                style={{ backgroundColor: "var(--accent-emerald)", color: "var(--text-inverse)" }}
              >
                <Lock className="h-4 w-4" /> Lock SHA-256 suite
              </button>
            )}
          </div>
        </Card>

        <Card
          title="Locked paper suites"
          subtitle="Immutable compiled suites in tasks/compiled/"
          padding="none"
          className="lg:col-span-4"
        >
          {compiledSuites.length === 0 ? (
            <div className="text-ui-sm p-5" style={{ color: "var(--text-secondary)" }}>
              No locked suites compiled yet.
            </div>
          ) : (
            <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
              {compiledSuites.map((s) => (
                <div key={s.path} className="px-5 py-3.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-ui-sm font-semibold">{s.name}</span>
                    <span className="font-mono-num text-ui-sm" style={{ color: "var(--accent-emerald)" }}>
                      {s.item_count} items
                    </span>
                  </div>
                  <div
                    className="font-mono-num text-ui-sm mt-1"
                    style={{ color: "var(--text-muted)" }}
                  >
                    SHA-256: {shortHash(s.suite_sha256)}
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>

      {fetchedPaper?.abstract_only && (
        <div
          role="status"
          className="flex items-start gap-3 rounded-md border p-4 text-[13px]"
          style={{
            borderColor: "var(--accent-amber)",
            backgroundColor: "rgba(245, 158, 11, 0.08)",
            color: "var(--accent-amber)",
          }}
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
          <div>
            <p className="font-semibold">
              Abstract Only ({fetchedPaper.paper_id})
            </p>
            <p className="mt-0.5" style={{ color: "var(--text-secondary)" }}>
              {fetchedPaper.warnings[0] ??
                "Remote source returned title and abstract only; full text and tables were not available."}
            </p>
          </div>
        </div>
      )}

      {previewTables.length > 0 && (
        <Card
          title={`Extracted tables preview (${previewTables.length})`}
          subtitle="Structured tables parsed for Mode B cohort denominator verification"
          padding="none"
          actions={
            <button
              type="button"
              onClick={() => setTablesOpen((v) => !v)}
              className="text-ui-sm inline-flex cursor-pointer items-center gap-1 font-medium"
              style={{ color: "var(--accent-cyan)" }}
            >
              {tablesOpen ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
              {tablesOpen ? "Collapse" : "Expand"}
            </button>
          }
        >
          {tablesOpen && (
            <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
              {previewTables.map((tbl) => (
                <div key={tbl.table_id} className="space-y-2 p-5">
                  <div className="flex items-center gap-2 text-ui-sm font-semibold">
                    <Table2 className="h-4 w-4" style={{ color: "var(--accent-cyan)" }} />
                    <span>{tbl.table_id}</span>
                    {tbl.caption && (
                      <span style={{ color: "var(--text-secondary)" }}>{tbl.caption}</span>
                    )}
                    <span className="font-mono-num ml-auto" style={{ color: "var(--text-muted)" }}>
                      p.{tbl.page}
                    </span>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-[13px]">
                      <thead>
                        <tr className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                          {tbl.headers.map((h, hi) => (
                            <th
                              key={hi}
                              className="px-3 py-1.5 text-left font-medium"
                              style={{ color: "var(--text-secondary)" }}
                            >
                              {h}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {tbl.rows.slice(0, 5).map((row, ri) => (
                          <tr
                            key={ri}
                            className="border-b"
                            style={{ borderColor: "var(--border-subtle)" }}
                          >
                            {row.map((cell, ci) => (
                              <td key={ci} className="font-mono-num px-3 py-1.5">
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ))}
            </div>
          )}
        </Card>
      )}

      {compiled && (
        <div className="space-y-4">
          {compiled.category_counts && Object.keys(compiled.category_counts).length > 0 && (
            <div
              className="flex flex-wrap items-center gap-3 rounded-md border px-4 py-3 text-[13px]"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-surface)",
              }}
            >
              <span className="font-semibold" style={{ color: "var(--text-primary)" }}>
                Category Breakdown ({compiled.extraction_mode ?? extractionMode}):
              </span>
              {Object.entries(compiled.category_counts).map(([cat, count]) => (
                <span
                  key={cat}
                  className="font-mono-num rounded border px-2 py-0.5"
                  style={{
                    borderColor: "var(--border-subtle)",
                    color: "var(--accent-cyan)",
                  }}
                >
                  {cat}: {count}
                </span>
              ))}
              {compiled.cluster_id && (
                <span
                  className="font-mono-num ml-auto"
                  style={{ color: "var(--text-muted)" }}
                >
                  cluster_id={compiled.cluster_id}
                </span>
              )}
            </div>
          )}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <Card
            title={`Stage 2 approved items (${editableItems.length})`}
            subtitle="Verbatim citation-grounded items ready for SHA-256 locking"
            padding="none"
          >
            <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
              {editableItems.map((item, idx) => (
                <div key={item.item_id} className="space-y-2.5 p-5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono-num text-ui-sm font-semibold">{item.item_id}</span>
                    <StatusBadge status="APPROVED" />
                  </div>
                  <input
                    value={item.question}
                    onChange={(e) => {
                      const next = [...editableItems];
                      next[idx] = { ...item, question: e.target.value };
                      setEditableItems(next);
                    }}
                    className="input-control w-full px-3 py-2"
                  />
                  <div
                    className="font-mono-num text-ui-sm"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    Reference answer: {item.reference_answer} ({item.category})
                  </div>
                  {item.citations.map((c, ci) => (
                    <blockquote
                      key={ci}
                      className="text-ui-sm m-0 border-l-2 pl-3"
                      style={{
                        borderColor: "var(--accent-cyan)",
                        color: "var(--text-secondary)",
                      }}
                    >
                      p.{c.page} ({c.section}
                      {c.table_id ? ` | ${c.table_id}` : ""}): &ldquo;{c.quote}&rdquo;
                    </blockquote>
                  ))}
                </div>
              ))}
            </div>
          </Card>

          <Card
            title={`Stage 2 rejected items (${compiled.rejected_items.length})`}
            subtitle="Filtered by answerability, leakage, or missing verbatim citation gate"
            padding="none"
          >
            {compiled.rejected_items.length === 0 ? (
              <div className="text-ui-sm p-5" style={{ color: "var(--text-secondary)" }}>
                Zero items rejected in this compilation pass.
              </div>
            ) : (
              <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                {compiled.rejected_items.map((rej, idx) => (
                  <div key={idx} className="space-y-2 p-5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono-num text-ui-sm font-semibold">
                        {rej.item.item_id}
                      </span>
                      <StatusBadge status="REJECTED" />
                    </div>
                    <p className="text-ui-sm" style={{ color: "var(--text-primary)" }}>
                      {rej.item.question}
                    </p>
                    <ul
                      className="text-ui-sm list-disc space-y-1 pl-5"
                      style={{ color: "var(--accent-rose)" }}
                    >
                      {rej.reasons.map((r, ri) => (
                        <li key={ri}>{r}</li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            )}
          </Card>
          </div>
        </div>
      )}

      {locked && (
        <Card
          title="Locked runnable task YAML"
          subtitle={`Saved to ${locked.yaml_path} (Suite SHA-256: ${shortHash(locked.suite_sha256)})`}
          padding="none"
          actions={
            <button
              type="button"
              onClick={() => navigate(`/run?task=${encodeURIComponent(locked.yaml_path)}`)}
              className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 font-semibold hover:opacity-90"
              style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
            >
              <Play className="h-3.5 w-3.5" /> Evaluate Compiled Paper
            </button>
          }
        >
          <CodeBlock code={locked.yaml_text} language="yaml" flush />
        </Card>
      )}
    </div>
  );
}
