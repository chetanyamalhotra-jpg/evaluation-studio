import { AlertTriangle, CheckCircle2, Download, FlaskConical, Play, Save, Scale, Upload } from "lucide-react";
import { useEffect, useState } from "react";
import { api } from "../api/client";
import { Badge, Card, CodeBlock, ErrorBanner, StatusBadge } from "../components/common";
import { useSafeNavigate } from "../hooks/useSafeNav";
import type {
  CalibrateResponse,
  ColumnInspectResponse,
  StarterTemplateItem,
  TaskHealthResponse,
  TaskSummary,
  ValidateTaskResponse,
} from "../types/evalStudio";

const STARTER_YAML = `name: custom_clinical_qa
version: "1.0.0"
trust_tier: tier2_declarative
output_type: generate_until
doc_to_text: "Clinical Question: {{ input_text }}\\nAnswer:"
doc_to_target: "{{ target }}"
metrics:
  - exact_match
metadata:
  items:
    - sample_id: q1
      input_text: "Which vitamin deficiency causes scurvy?"
      target: "Vitamin C"
`;

const STARTER_CALIBRATION = `{"judge_label": 1, "human_label": 1}
{"judge_label": 1, "human_label": 1}
{"judge_label": 0, "human_label": 0}
{"judge_label": 0, "human_label": 0}
{"judge_label": 1, "human_label": 0}`;

export function TestWorkbenchPage() {
  const [tasks, setTasks] = useState<TaskSummary[]>([]);
  const [starters, setStarters] = useState<StarterTemplateItem[]>([]);
  const [availableFilters, setAvailableFilters] = useState<string[]>([]);
  const [hfRef, setHfRef] = useState("");
  const [hfSplit, setHfSplit] = useState("test");
  const [hfLimit, setHfLimit] = useState(50);
  const [importing, setImporting] = useState(false);
  const [filename, setFilename] = useState("custom_clinical_qa.yaml");
  const [yamlText, setYamlText] = useState(STARTER_YAML);
  const [validation, setValidation] = useState<ValidateTaskResponse | null>(null);
  const [savedPath, setSavedPath] = useState<string | null>(null);

  const navigate = useSafeNavigate();
  const [calJsonl, setCalJsonl] = useState(STARTER_CALIBRATION);
  const [calResult, setCalResult] = useState<CalibrateResponse | null>(null);
  const [activeTaskPath, setActiveTaskPath] = useState<string | null>(null);
  const [taskHealth, setTaskHealth] = useState<TaskHealthResponse | null>(null);
  const [columnInspect, setColumnInspect] = useState<ColumnInspectResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refreshTasks = async () => {
    try {
      const [res, reg, st] = await Promise.all([
        api.listTasks(),
        api.getRegistries(),
        api.listStarterTemplates(),
      ]);
      setTasks(res.tasks);
      setAvailableFilters(reg.filters);
      setStarters(st.starters);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load tasks.");
    }
  };

  const handleImportSource = async (source: string) => {
    const cleaned = source.trim();
    if (!cleaned) return;
    setError(null);
    setImporting(true);
    try {
      const res = await api.importTask({
        source: cleaned,
        split: hfSplit,
        limit: hfLimit,
      });
      await refreshTasks();
      await handleLoadTask(res.path);
      setSavedPath(res.path);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Dataset import failed.");
    } finally {
      setImporting(false);
    }
  };

  const insertFilterPreset = (filterName: string) => {
    if (yamlText.includes(`name: ${filterName}`)) return;
    if (yamlText.includes("filter_ensembles:")) {
      setYamlText((prev) =>
        prev.replace(
          "filter_ensembles:",
          `filter_ensembles:\n  - name: ${filterName}\n    steps:\n      - name: ${filterName}`
        )
      );
    } else {
      setYamlText((prev) =>
        `${prev.trimEnd()}\nfilter_ensembles:\n  - name: ${filterName}\n    steps:\n      - name: ${filterName}\n`
      );
    }
  };

  useEffect(() => {
    void refreshTasks();
  }, []);

  const handleLoadTask = async (path: string) => {
    setError(null);
    try {
      const detail = await api.getTaskDetail(path);
      setYamlText(detail.yaml_text);
      const base = path.split("/").pop() ?? "task.yaml";
      setFilename(base);
      setActiveTaskPath(path);
      if (typeof api.getTaskHealth === "function") {
        api.getTaskHealth(path).then(setTaskHealth).catch(() => setTaskHealth(null));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load task YAML.");
    }
  };

  const handleUploadDataset = async (file: File | undefined) => {
    if (!file) return;
    setError(null);
    try {
      const [res, insp] = await Promise.all([
        api.uploadDataset(file),
        typeof api.inspectDatasetColumns === "function"
          ? api.inspectDatasetColumns(file).catch(() => null)
          : Promise.resolve(null),
      ]);
      setColumnInspect(insp);
      const qCol = insp?.prompt_col ?? res.columns[0] ?? "input_text";
      const tCol = insp?.reference_col ?? res.columns[1] ?? "target";
      setYamlText(
        `name: ${file.name.replace(/\.[^.]+$/, "")}\nversion: "1.0.0"\ntrust_tier: tier1_zero_code\noutput_type: generate_until\ndataset_path: "${res.dataset_path}"\ndoc_to_text: "{{ ${qCol} }}"\ndoc_to_target: "{{ ${tCol} }}"\nmetrics:\n  - exact_match\n`
      );
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Dataset upload failed.");
    }
  };

  const handleValidate = async () => {
    setError(null);
    try {
      const res = await api.validateTask({ yaml_text: yamlText });
      setValidation(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Validation request failed.");
    }
  };

  const handleSave = async () => {
    setError(null);
    setSavedPath(null);
    try {
      const res = await api.saveTask({ filename, yaml_text: yamlText });
      setSavedPath(res.path);
      setActiveTaskPath(res.path);
      await refreshTasks();
      if (typeof api.getTaskHealth === "function") {
        api.getTaskHealth(res.path).then(setTaskHealth).catch(() => setTaskHealth(null));
      }
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to save task.");
    }
  };

  const handleCalibrate = async () => {
    setError(null);
    try {
      const res = await api.calibrateJudge({ jsonl_text: calJsonl, threshold: 0.4 });
      setCalResult(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Calibration failed.");
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1
          className="text-[26px] font-semibold tracking-[-0.03em]"
          style={{ color: "var(--text-primary)" }}
        >
          Author benchmarks and calibrate judges
        </h1>
        <p className="text-ui-base mt-1 max-w-[64ch]" style={{ color: "var(--text-secondary)" }}>
          Build Tier 1 datasets and Tier 2 YAML specifications, inspect sandboxed Jinja2 prompts, and verify judge alignment.
        </p>
      </div>

      {error && <ErrorBanner error={error} />}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card
          title="Declarative task YAML"
          subtitle="Sandboxed Jinja2 validation with automatic SSTI and secret scanning"
          padding="none"
          className="lg:col-span-7"
          actions={
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => void handleValidate()}
                className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 font-medium hover:bg-[var(--bg-elevated)]"
                style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
              >
                <CheckCircle2 className="h-4 w-4" /> Validate preview
              </button>
              <button
                type="button"
                onClick={() => void handleSave()}
                className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3.5 py-1.5 font-semibold hover:opacity-90"
                style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
              >
                <Save className="h-4 w-4" /> Save task
              </button>
            </div>
          }
        >
          <div
            className="grid grid-cols-1 gap-3 border-b p-4 sm:grid-cols-2"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <label className="text-ui-sm block space-y-1">
              <span style={{ color: "var(--text-secondary)" }}>Filename (saved in tasks/)</span>
              <input
                value={filename}
                onChange={(e) => setFilename(e.target.value)}
                className="input-control font-mono-num w-full px-3 py-1.5"
              />
            </label>
            <label className="text-ui-sm block space-y-1">
              <span style={{ color: "var(--text-secondary)" }}>Upload CSV / JSONL / Parquet</span>
              <div className="input-control flex items-center gap-2 border-dashed px-3 py-1.5">
                <Upload className="h-4 w-4 shrink-0" style={{ color: "var(--accent-cyan)" }} />
                <input
                  type="file"
                  accept=".csv,.jsonl,.json,.parquet"
                  onChange={(e) => void handleUploadDataset(e.target.files?.[0])}
                  className="text-ui-sm w-full cursor-pointer"
                />
              </div>
            </label>
          </div>

          <div
            className="grid grid-cols-1 gap-3 border-b p-4 sm:grid-cols-2"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="space-y-2">
              <div className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                Clinical starter packs (offline)
              </div>
              <div className="flex flex-wrap gap-2">
                {starters.map((st) => (
                  <button
                    key={st.id}
                    type="button"
                    disabled={importing}
                    onClick={() => void handleImportSource(`starter:${st.id}`)}
                    title={st.description}
                    className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-2.5 py-1 font-medium hover:bg-[var(--bg-elevated)] disabled:opacity-50"
                    style={{ borderColor: "var(--border-subtle)", color: "var(--accent-cyan)" }}
                  >
                    + {st.title}
                  </button>
                ))}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                Import Hugging Face dataset
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={hfRef}
                  onChange={(e) => setHfRef(e.target.value)}
                  placeholder="hf:org/dataset"
                  className="input-control font-mono-num min-w-0 flex-1 px-2.5 py-1.5"
                />
                <input
                  value={hfSplit}
                  onChange={(e) => setHfSplit(e.target.value)}
                  aria-label="Hugging Face split"
                  className="input-control font-mono-num w-20 px-2 py-1.5"
                />
                <input
                  type="number"
                  min={1}
                  max={2000}
                  value={hfLimit}
                  onChange={(e) => setHfLimit(Number(e.target.value) || 50)}
                  aria-label="Import row limit"
                  className="input-control font-mono-num w-20 px-2 py-1.5"
                />
                <button
                  type="button"
                  disabled={importing || !hfRef.trim()}
                  onClick={() => void handleImportSource(hfRef)}
                  className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 font-medium hover:bg-[var(--bg-elevated)] disabled:opacity-40"
                  style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
                >
                  <Download className="h-4 w-4" /> Import
                </button>
              </div>
            </div>
          </div>

          <div
            className="text-ui-sm flex flex-wrap items-center justify-between gap-2 border-b px-4 py-2.5"
            style={{ borderColor: "var(--border-subtle)" }}
          >
            <div className="flex flex-wrap items-center gap-2">
              <span style={{ color: "var(--text-secondary)" }}>Add filter preset:</span>
              {(availableFilters.length > 0 ? availableFilters : ["clinical_normalize"]).map(
                (fname) => (
                  <button
                    key={fname}
                    type="button"
                    onClick={() => insertFilterPreset(fname)}
                    className="telemetry-transition font-mono-num text-ui-sm cursor-pointer rounded-md border px-2.5 py-1 hover:bg-[var(--bg-elevated)]"
                    style={{
                      borderColor: "var(--border-subtle)",
                      color:
                        fname === "clinical_normalize"
                          ? "var(--accent-cyan)"
                          : "var(--text-primary)",
                    }}
                  >
                    + {fname}
                  </button>
                )
              )}
            </div>
            <button
              type="button"
              onClick={() => {
                if (!yamlText.includes("max_critical_harm_failures:")) {
                  setYamlText((prev) =>
                    `${prev.trimEnd()}\nseverity: critical\nmax_critical_harm_failures: 0\n`
                  );
                }
              }}
              className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-2.5 py-1 font-medium hover:bg-[var(--bg-elevated)]"
              style={{ borderColor: "var(--accent-rose)", color: "var(--accent-rose)" }}
            >
              + Critical-Harm Gate (max=0)
            </button>
          </div>

          <textarea
            rows={14}
            value={yamlText}
            onChange={(e) => setYamlText(e.target.value)}
            spellCheck={false}
            className="font-mono-num text-ui-sm block w-full resize-y border-0 p-4 leading-relaxed focus:outline-none"
            style={{
              backgroundColor: "var(--bg-code)",
              color: "var(--text-primary)",
            }}
          />

          {savedPath && (
            <div
              className="text-ui-sm border-t px-4 py-2.5"
              style={{
                borderColor: "var(--border-subtle)",
                color: "var(--accent-emerald)",
              }}
            >
              Saved task YAML to <span className="font-mono-num">{savedPath}</span>
            </div>
          )}
        </Card>

        <div className="space-y-6 lg:col-span-5">
          {(activeTaskPath || taskHealth || columnInspect) && (
            <Card
              title="Dataset health & dry-run"
              subtitle={activeTaskPath ? `Task: ${activeTaskPath}` : "Uploaded dataset column detection"}
            >
              <div className="space-y-3 text-[13px]">
                {columnInspect && (
                  <div
                    className="rounded border p-2.5"
                    style={{ borderColor: "var(--border-subtle)", backgroundColor: "var(--bg-elevated)" }}
                  >
                    <p className="font-semibold" style={{ color: "var(--accent-cyan)" }}>
                      Auto-mapped columns ({columnInspect.filename}, {columnInspect.total_previewed} preview rows)
                    </p>
                    <p className="font-mono-num mt-1" style={{ color: "var(--text-secondary)" }}>
                      prompt={columnInspect.prompt_col ?? "?"} | ref={columnInspect.reference_col ?? "?"}
                      {columnInspect.cluster_id_col ? ` | cluster=${columnInspect.cluster_id_col}` : ""}
                    </p>
                  </div>
                )}

                {taskHealth && (
                  <div className="space-y-2.5">
                    <div className="grid grid-cols-3 gap-2">
                      <div className="rounded border p-2" style={{ borderColor: "var(--border-subtle)" }}>
                        <span style={{ color: "var(--text-muted)" }}>Samples</span>
                        <p className="font-mono-num font-semibold">{taskHealth.total_samples}</p>
                      </div>
                      <div className="rounded border p-2" style={{ borderColor: "var(--border-subtle)" }}>
                        <span style={{ color: "var(--text-muted)" }}>Duplicates</span>
                        <p
                          className="font-mono-num font-semibold"
                          style={{
                            color:
                              taskHealth.duplicate_prompt_count > 0
                                ? "var(--accent-amber)"
                                : "var(--text-primary)",
                          }}
                        >
                          {taskHealth.duplicate_prompt_count}
                        </p>
                      </div>
                      <div className="rounded border p-2" style={{ borderColor: "var(--border-subtle)" }}>
                        <span style={{ color: "var(--text-muted)" }}>P95 Tokens</span>
                        <p className="font-mono-num font-semibold">
                          {taskHealth.prompt_length_stats.p95_tokens}
                        </p>
                      </div>
                    </div>

                    {taskHealth.cluster_summary.clustered && (
                      <p className="font-mono-num" style={{ color: "var(--text-secondary)" }}>
                        Clusters: {taskHealth.cluster_summary.n_clusters} via{" "}
                        {taskHealth.cluster_summary.detected_cluster_field}
                      </p>
                    )}

                    {taskHealth.recommend_clinical_normalize && (
                      <div
                        className="flex items-center justify-between gap-2 rounded border p-2.5"
                        style={{
                          borderColor: "var(--accent-amber)",
                          color: "var(--accent-amber)",
                        }}
                      >
                        <span className="inline-flex items-center gap-1.5">
                          <AlertTriangle className="h-4 w-4 shrink-0" />
                          {taskHealth.unit_bearing_reference_count} unit-bearing reference(s)
                        </span>
                        <button
                          type="button"
                          onClick={() => insertFilterPreset("clinical_normalize")}
                          className="cursor-pointer rounded border px-2 py-0.5 font-semibold"
                          style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
                        >
                          Enable clinical_normalize
                        </button>
                      </div>
                    )}
                  </div>
                )}

                {activeTaskPath && (
                  <div className="flex flex-wrap gap-2 pt-1">
                    <button
                      type="button"
                      onClick={() =>
                        navigate(`/run?task=${encodeURIComponent(activeTaskPath)}&limit=5`)
                      }
                      className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 font-semibold hover:opacity-90"
                      style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
                    >
                      <Play className="h-3.5 w-3.5" /> Dry-Run 5 Samples
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        navigate(`/run?task=${encodeURIComponent(activeTaskPath)}`)
                      }
                      className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 font-semibold hover:opacity-90"
                      style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
                    >
                      Evaluate Task
                    </button>
                  </div>
                )}
              </div>
            </Card>
          )}

          <Card
            title="Sandboxed Jinja2 preview"
            subtitle="Rendered Sample #0 prompt and static checks"
            padding="none"
          >
            {validation ? (
              <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                <div className="flex flex-wrap items-center gap-4 px-5 py-3">
                  <StatusBadge status={validation.valid ? "APPROVED" : "REJECTED"} />
                  <Badge variant={validation.secret_scan_clean ? "cyan" : "rose"} dot mono>
                    {validation.secret_scan_clean ? "SECRET_CLEAN" : "SECRET_DETECTED"}
                  </Badge>
                </div>
                {validation.errors.length > 0 && (
                  <ul
                    className="text-ui-sm list-disc space-y-1 px-8 py-3"
                    style={{ color: "var(--accent-rose)" }}
                  >
                    {validation.errors.map((e, i) => (
                      <li key={i}>{e}</li>
                    ))}
                  </ul>
                )}
                {validation.preview_prompt && (
                  <CodeBlock
                    code={validation.preview_prompt}
                    title="Rendered Sample #0 prompt"
                    flush
                  />
                )}
              </div>
            ) : (
              <div className="text-ui-sm p-5" style={{ color: "var(--text-secondary)" }}>
                Select Validate preview to inspect rendered Jinja2 prompts and schema diagnostics.
              </div>
            )}
          </Card>

          <Card
            title="Workspace task directory"
            subtitle="Select any benchmark to load into the editor"
            padding="none"
          >
            <div
              className="max-h-64 divide-y overflow-y-auto"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              {tasks.map((t) => (
                <button
                  key={t.path}
                  type="button"
                  onClick={() => void handleLoadTask(t.path)}
                  className="telemetry-transition text-ui-sm flex w-full cursor-pointer items-center justify-between gap-3 px-5 py-3 text-left hover:bg-[var(--bg-elevated)]"
                >
                  <span className="flex min-w-0 items-center gap-2 font-medium">
                    <FlaskConical
                      className="h-4 w-4 shrink-0"
                      style={{ color: "var(--accent-cyan)" }}
                    />
                    <span className="truncate">{t.name}</span>
                  </span>
                  <span
                    className="font-mono-num shrink-0"
                    style={{ color: "var(--text-muted)" }}
                  >
                    {t.source}
                  </span>
                </button>
              ))}
            </div>
          </Card>
        </div>
      </div>

      <Card
        title="LLM judge alignment calibration"
        subtitle="Cohen's kappa, Gwet's AC1, Krippendorff's alpha, TPR/TNR, and Rogan-Gladen bias-corrected accuracy"
        padding="none"
        actions={
          <button
            type="button"
            onClick={() => void handleCalibrate()}
            className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3.5 py-1.5 font-semibold hover:opacity-90"
            style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
          >
            <Scale className="h-4 w-4" /> Compute calibration
          </button>
        }
      >
        <div
          className="grid grid-cols-1 divide-y lg:grid-cols-2 lg:divide-x lg:divide-y-0"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <textarea
            rows={9}
            value={calJsonl}
            onChange={(e) => setCalJsonl(e.target.value)}
            spellCheck={false}
            className="font-mono-num text-ui-sm block w-full resize-none border-0 p-4 leading-relaxed focus:outline-none"
            style={{ backgroundColor: "var(--bg-code)", color: "var(--text-primary)" }}
          />
          <div>
            {calResult ? (
              <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                <div className="text-ui-sm flex items-center justify-between px-5 py-3">
                  <span style={{ color: "var(--text-secondary)" }}>Alignment status</span>
                  <StatusBadge status={calResult.status} />
                </div>
                <div className="text-ui-sm flex justify-between px-5 py-3">
                  <span style={{ color: "var(--text-secondary)" }}>Cohen&apos;s kappa</span>
                  <span className="font-mono-num font-semibold">
                    {calResult.cohens_kappa.toFixed(4)}
                  </span>
                </div>
                <div className="text-ui-sm flex justify-between px-5 py-3">
                  <span style={{ color: "var(--text-secondary)" }}>Gwet&apos;s AC1</span>
                  <span className="font-mono-num font-semibold" style={{ color: "var(--accent-cyan)" }}>
                    {calResult.gwets_ac1 !== undefined ? calResult.gwets_ac1.toFixed(4) : "--"}
                  </span>
                </div>
                <div className="text-ui-sm flex justify-between px-5 py-3">
                  <span style={{ color: "var(--text-secondary)" }}>Krippendorff&apos;s alpha</span>
                  <span className="font-mono-num">
                    {calResult.krippendorffs_alpha !== undefined && calResult.krippendorffs_alpha !== null
                      ? calResult.krippendorffs_alpha.toFixed(4)
                      : "--"}
                  </span>
                </div>
                <div className="text-ui-sm flex justify-between px-5 py-3">
                  <span style={{ color: "var(--text-secondary)" }}>Sensitivity (TPR) / Specificity (TNR)</span>
                  <span className="font-mono-num">
                    {calResult.sensitivity !== undefined && calResult.sensitivity !== null
                      ? `${(calResult.sensitivity * 100).toFixed(1)}%`
                      : "--"}{" "}
                    /{" "}
                    {calResult.specificity !== undefined && calResult.specificity !== null
                      ? `${(calResult.specificity * 100).toFixed(1)}%`
                      : "--"}
                  </span>
                </div>
                <div className="text-ui-sm flex justify-between px-5 py-3">
                  <span style={{ color: "var(--text-secondary)" }}>Bias-corrected accuracy (Rogan-Gladen)</span>
                  <span className="font-mono-num font-semibold" style={{ color: "var(--accent-emerald)" }}>
                    {calResult.rogan_gladen_accuracy !== undefined &&
                    calResult.rogan_gladen_accuracy !== null
                      ? `${(calResult.rogan_gladen_accuracy * 100).toFixed(1)}%`
                      : "N/A"}
                    {calResult.rogan_gladen_ci
                      ? ` [${(calResult.rogan_gladen_ci[0] * 100).toFixed(1)}%, ${(calResult.rogan_gladen_ci[1] * 100).toFixed(1)}%]`
                      : ""}
                  </span>
                </div>
                <div className="text-ui-sm flex justify-between px-5 py-3">
                  <span style={{ color: "var(--text-secondary)" }}>Raw agreement (n={calResult.n_samples})</span>
                  <span className="font-mono-num">
                    {(calResult.raw_agreement * 100).toFixed(1)}%
                  </span>
                </div>
                {calResult.warnings && calResult.warnings.length > 0 && (
                  <div
                    className="space-y-1 px-5 py-3 text-ui-sm"
                    style={{ color: "var(--accent-amber)" }}
                  >
                    {calResult.warnings.map((w) => (
                      <p key={w}>{w}</p>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="text-ui-sm p-5" style={{ color: "var(--text-secondary)" }}>
                Edit judge versus human JSONL pairs on the left and select Compute calibration.
              </div>
            )}
          </div>
        </div>
      </Card>
    </div>
  );
}
