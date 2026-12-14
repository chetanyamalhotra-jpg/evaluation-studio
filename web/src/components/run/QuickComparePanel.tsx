import { Calculator, FilePlus2, Play, Plus, Radar, Save, Trash2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { api } from "../../api/client";
import type {
  ProviderPreset,
  QuickCompareCellResult,
  QuickCompareEstimateResponse,
  QuickComparePromptItem,
  QuickCompareSaveReceiptsResponse,
  QuickCompareSaveTaskResponse,
  QuickCompareTargetSpec,
} from "../../types/evalStudio";
import { formatLatencyMs, formatTokens, formatUsd } from "../../utils/format";
import { Card, ErrorBanner, StatusBadge } from "../common";

const DEFAULT_PROMPTS: QuickComparePromptItem[] = [
  {
    sample_id: "qc-01",
    prompt: "Which vitamin deficiency causes scurvy?",
    reference_answer: "Vitamin C",
  },
  {
    sample_id: "qc-02",
    prompt: "What is the normal adult resting heart rate range?",
    reference_answer: "60-100 bpm",
  },
];

const DEFAULT_TARGETS: QuickCompareTargetSpec[] = [
  {
    label: "Target A",
    model_backend: "mock",
    model_id: "mock-deterministic",
    enable_thinking: false,
    think_end_token: "</think>",
  },
  {
    label: "Target B",
    model_backend: "mock",
    model_id: "mock-challenger",
    enable_thinking: false,
    think_end_token: "</think>",
  },
];

export interface QuickComparePanelProps {
  presets: ProviderPreset[];
  availableFilters: string[];
}

export function QuickComparePanel({
  presets,
  availableFilters,
}: QuickComparePanelProps) {
  const [prompts, setPrompts] = useState<QuickComparePromptItem[]>(DEFAULT_PROMPTS);
  const [targets, setTargets] = useState<QuickCompareTargetSpec[]>(DEFAULT_TARGETS);
  const [selectedFilters, setSelectedFilters] = useState<string[]>(["clinical_normalize"]);
  const [judgeModel, setJudgeModel] = useState("");
  const [juryModels, setJuryModels] = useState<Array<{ model_id: string; base_url: string }>>([]);
  const [juryAggregation, setJuryAggregation] = useState<"majority" | "mean">("majority");
  const [concurrency, setConcurrency] = useState(2);
  const [maxCostUsd, setMaxCostUsd] = useState("1.00");

  const [estimate, setEstimate] = useState<QuickCompareEstimateResponse | null>(null);
  const [compareId, setCompareId] = useState<string | null>(null);
  const [status, setStatus] = useState<string>("idle");
  const [cells, setCells] = useState<QuickCompareCellResult[]>([]);
  const [spentUsd, setSpentUsd] = useState(0);
  const [completedCells, setCompletedCells] = useState(0);
  const [totalCells, setTotalCells] = useState(0);

  const [savedReceipts, setSavedReceipts] =
    useState<QuickCompareSaveReceiptsResponse | null>(null);
  const [taskFilename, setTaskFilename] = useState("quick_compare_pack.yaml");
  const [savedTask, setSavedTask] = useState<QuickCompareSaveTaskResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [localPresets, setLocalPresets] = useState<ProviderPreset[]>([]);
  const [scanningLocal, setScanningLocal] = useState(false);
  const cleanupRef = useRef<(() => void) | null>(null);

  const allPresets = [...presets, ...localPresets];

  const handleScanLocal = async () => {
    setScanningLocal(true);
    try {
      const res = await api.discoverLocalEndpoints();
      const discovered: ProviderPreset[] = res.endpoints
        .filter((ep) => ep.reachable && ep.models.length > 0)
        .map((ep) => ({
          id: `local-${ep.provider}`,
          name: `${ep.name} ($0.00)`,
          default_base_url: ep.base_url,
          env_var: null,
          auth_header: "Authorization: Bearer (optional)",
          models: ep.models.map((m) => ({
            id: m.id,
            label: m.label,
            supports_thinking: false,
            input_usd_per_1m: 0.0,
            output_usd_per_1m: 0.0,
          })),
        }));
      setLocalPresets(discovered);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Local discovery failed.");
    } finally {
      setScanningLocal(false);
    }
  };

  useEffect(() => {
    return () => {
      cleanupRef.current?.();
    };
  }, []);

  const toggleFilter = (name: string) => {
    setSelectedFilters((prev) =>
      prev.includes(name) ? prev.filter((item) => item !== name) : [...prev, name]
    );
  };

  const updatePrompt = (idx: number, patch: Partial<QuickComparePromptItem>) => {
    setPrompts((prev) => prev.map((p, i) => (i === idx ? { ...p, ...patch } : p)));
  };

  const addPrompt = () => {
    if (prompts.length >= 10) return;
    const nextIdx = prompts.length + 1;
    setPrompts((prev) => [
      ...prev,
      {
        sample_id: `qc-${String(nextIdx).padStart(2, "0")}`,
        prompt: "",
        reference_answer: "",
      },
    ]);
  };

  const removePrompt = (idx: number) => {
    if (prompts.length <= 1) return;
    setPrompts((prev) => prev.filter((_, i) => i !== idx));
  };

  const updateTarget = (idx: number, patch: Partial<QuickCompareTargetSpec>) => {
    setTargets((prev) => prev.map((t, i) => (i === idx ? { ...t, ...patch } : t)));
  };

  const applyPresetToTarget = (idx: number, presetId: string) => {
    const preset = allPresets.find((p) => p.id === presetId);
    if (!preset) return;
    const firstModel = preset.models[0];
    updateTarget(idx, {
      model_backend: preset.id === "mock" ? "mock" : "http-byok",
      base_url: preset.default_base_url || undefined,
      provider: preset.id,
      model_id: firstModel ? firstModel.id : targets[idx]!.model_id,
      enable_thinking: firstModel ? firstModel.supports_thinking : false,
    });
  };

  const addTarget = () => {
    if (targets.length >= 3) return;
    setTargets((prev) => [
      ...prev,
      {
        label: `Target ${String.fromCharCode(65 + prev.length)}`,
        model_backend: "mock",
        model_id: `mock-model-${prev.length + 1}`,
        enable_thinking: false,
        think_end_token: "</think>",
      },
    ]);
  };

  const removeTarget = (idx: number) => {
    if (targets.length <= 2) return;
    setTargets((prev) => prev.filter((_, i) => i !== idx));
  };

  const buildPayload = () => {
    const validJury = juryModels
      .filter((j) => j.model_id.trim().length > 0)
      .map((j) => ({ model_id: j.model_id.trim(), base_url: j.base_url.trim() || undefined }));
    return {
      prompts: prompts
        .filter((p) => p.prompt.trim().length > 0)
        .map((p, idx) => ({
          sample_id: p.sample_id?.trim() || `qc-${String(idx + 1).padStart(2, "0")}`,
          prompt: p.prompt.trim(),
          reference_answer: p.reference_answer?.trim() || null,
        })),
      targets: targets.map((t) => ({
        ...t,
        base_url: t.base_url?.trim() || undefined,
        think_end_token: t.enable_thinking ? t.think_end_token || "</think>" : null,
      })),
      filters: selectedFilters,
      metrics: ["exact_match"],
      judge_model: validJury.length === 0 ? judgeModel.trim() || undefined : undefined,
      judge_jury: validJury,
      jury_aggregation: juryAggregation,
      max_cost_usd: maxCostUsd.trim() ? Number(maxCostUsd) : null,
      concurrency,
    };
  };

  const handleEstimate = async () => {
    setError(null);
    try {
      const payload = buildPayload();
      if (payload.prompts.length === 0) {
        setError("Enter at least one non-empty prompt.");
        return;
      }
      const res = await api.estimateQuickCompare(payload);
      setEstimate(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Quick Compare estimate failed.");
    }
  };

  const handleLaunch = async () => {
    const payload = buildPayload();
    if (payload.prompts.length === 0) {
      setError("Enter at least one non-empty prompt.");
      return;
    }
    cleanupRef.current?.();
    setError(null);
    setCells([]);
    setSavedReceipts(null);
    setSavedTask(null);
    setSpentUsd(0);
    setCompletedCells(0);
    setTotalCells(payload.prompts.length * payload.targets.length);
    setStatus("running");

    try {
      const launched = await api.launchQuickCompare(payload);
      setCompareId(launched.compare_id);
      cleanupRef.current = api.subscribeQuickCompareEvents(launched.compare_id, {
        onStarted: (ev) => {
          setTotalCells(ev.total_cells);
        },
        onCellCompleted: (ev) => {
          setCells((prev) => {
            const without = prev.filter(
              (c) =>
                !(
                  c.sample_id === ev.cell.sample_id &&
                  c.target_index === ev.cell.target_index
                )
            );
            return [...without, ev.cell];
          });
          setCompletedCells(ev.completed_cells);
          setTotalCells(ev.total_cells);
          setSpentUsd(ev.spent_usd);
        },
        onBudgetExceeded: (ev) => {
          setSpentUsd(ev.spent_usd);
          setStatus("budget_exceeded");
          setError(ev.error);
        },
        onCompleted: (ev) => {
          setSpentUsd(ev.spent_usd);
          setStatus("completed");
        },
        onError: (err) => {
          setStatus("failed");
          setError(err.message);
        },
      });
    } catch (err: unknown) {
      setStatus("failed");
      setError(err instanceof Error ? err.message : "Failed to launch Quick Compare.");
    }
  };

  const handleSaveReceipts = async () => {
    if (!compareId) return;
    setError(null);
    try {
      const res = await api.saveQuickCompareReceipts(compareId);
      setSavedReceipts(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to save receipts.");
    }
  };

  const handleSaveTask = async () => {
    if (!compareId) return;
    setError(null);
    try {
      const res = await api.saveQuickCompareTask(compareId, {
        filename: taskFilename,
        filters: selectedFilters,
        metrics: ["exact_match"],
      });
      setSavedTask(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to save BYOT task.");
    }
  };

  const filterList = availableFilters.length > 0 ? availableFilters : ["clinical_normalize"];
  const pct = totalCells > 0 ? Math.min(100, Math.round((completedCells / totalCells) * 100)) : 0;

  return (
    <div className="space-y-6">
      {error && <ErrorBanner error={error} />}

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card
          title={`Ad-hoc prompts (${prompts.length} / 10)`}
          subtitle="Enter 1 to 10 prompts with optional reference answers for instant scoring"
          padding="none"
          className="lg:col-span-7"
          actions={
            <button
              type="button"
              disabled={prompts.length >= 10}
              onClick={addPrompt}
              className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 font-medium hover:bg-[var(--bg-elevated)] disabled:opacity-40"
              style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
            >
              <Plus className="h-4 w-4" /> Add prompt
            </button>
          }
        >
          <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
            {prompts.map((item, idx) => (
              <div key={idx} className="space-y-2.5 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className="font-mono-num text-ui-sm font-semibold"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    {item.sample_id || `qc-${String(idx + 1).padStart(2, "0")}`}
                  </span>
                  {prompts.length > 1 && (
                    <button
                      type="button"
                      onClick={() => removePrompt(idx)}
                      className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1 px-2 py-1 hover:opacity-80"
                      style={{ color: "var(--accent-rose)" }}
                      aria-label={`Remove prompt ${idx + 1}`}
                    >
                      <Trash2 className="h-4 w-4" /> Remove
                    </button>
                  )}
                </div>
                <textarea
                  rows={2}
                  value={item.prompt}
                  onChange={(e) => updatePrompt(idx, { prompt: e.target.value })}
                  placeholder="Enter clinical or scientific evaluation prompt..."
                  className="input-control w-full px-3 py-2"
                />
                <input
                  value={item.reference_answer ?? ""}
                  onChange={(e) => updatePrompt(idx, { reference_answer: e.target.value })}
                  placeholder="Optional gold reference answer (leave blank to skip string match)"
                  className="input-control font-mono-num w-full px-3 py-1.5"
                />
              </div>
            ))}
          </div>
        </Card>

        <Card
          title={`Target models (${targets.length} / 3)`}
          subtitle="Select 2 to 3 endpoints, filters, and USD budget cap"
          padding="none"
          className="lg:col-span-5"
          actions={
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={scanningLocal}
                onClick={() => void handleScanLocal()}
                className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2.5 py-1.5 font-medium hover:bg-[var(--bg-elevated)] disabled:opacity-40"
                style={{ borderColor: "var(--border-subtle)", color: "var(--accent-cyan)" }}
              >
                <Radar className="h-4 w-4" />
                {scanningLocal ? "Scanning..." : "Scan local"}
              </button>
              <button
                type="button"
                disabled={targets.length >= 3}
                onClick={addTarget}
                className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-1.5 font-medium hover:bg-[var(--bg-elevated)] disabled:opacity-40"
                style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
              >
                <Plus className="h-4 w-4" /> Add target
              </button>
            </div>
          }
        >
          <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
            {targets.map((target, idx) => (
              <div key={idx} className="space-y-2.5 p-4">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-ui-sm font-semibold">Target {idx + 1}</span>
                  {targets.length > 2 && (
                    <button
                      type="button"
                      onClick={() => removeTarget(idx)}
                      className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1 px-2 py-1 hover:opacity-80"
                      style={{ color: "var(--accent-rose)" }}
                    >
                      <Trash2 className="h-4 w-4" /> Remove
                    </button>
                  )}
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <select
                    defaultValue=""
                    onChange={(e) => applyPresetToTarget(idx, e.target.value)}
                    className="input-control px-2.5 py-1.5"
                  >
                    <option value="">Load preset...</option>
                    {allPresets.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                  <select
                    value={target.model_backend}
                    onChange={(e) => updateTarget(idx, { model_backend: e.target.value })}
                    className="input-control px-2.5 py-1.5"
                  >
                    <option value="mock">mock (offline)</option>
                    <option value="http-byok">http-byok</option>
                  </select>
                </div>

                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  <input
                    value={target.model_id}
                    onChange={(e) => updateTarget(idx, { model_id: e.target.value })}
                    placeholder="deepseek-flash"
                    className="input-control font-mono-num px-2.5 py-1.5"
                  />
                  <input
                    value={target.base_url ?? ""}
                    onChange={(e) => updateTarget(idx, { base_url: e.target.value })}
                    placeholder="Base URL (optional)"
                    className="input-control font-mono-num px-2.5 py-1.5"
                  />
                </div>

                <label className="text-ui-sm inline-flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={Boolean(target.enable_thinking)}
                    onChange={(e) => updateTarget(idx, { enable_thinking: e.target.checked })}
                    className="h-4 w-4 accent-[var(--accent-cyan)]"
                  />
                  <span>Extract reasoning trace</span>
                </label>
              </div>
            ))}

            <div className="space-y-3 p-4">
              <div className="text-ui-sm space-y-1.5">
                <span className="block font-medium" style={{ color: "var(--text-secondary)" }}>
                  Response filters
                </span>
                <div className="flex flex-wrap gap-3">
                  {filterList.map((fname) => (
                    <label
                      key={fname}
                      className="text-ui-sm inline-flex cursor-pointer items-center gap-1.5"
                    >
                      <input
                        type="checkbox"
                        checked={selectedFilters.includes(fname)}
                        onChange={() => toggleFilter(fname)}
                        className="h-4 w-4 accent-[var(--accent-cyan)]"
                      />
                      <span
                        className="font-mono-num"
                        style={{
                          color:
                            fname === "clinical_normalize"
                              ? "var(--accent-cyan)"
                              : "var(--text-primary)",
                        }}
                      >
                        {fname}
                      </span>
                    </label>
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <label className="text-ui-sm block space-y-1">
                  <span style={{ color: "var(--text-secondary)" }}>Judge (opt)</span>
                  <input
                    value={judgeModel}
                    onChange={(e) => setJudgeModel(e.target.value)}
                    placeholder="mock"
                    className="input-control font-mono-num w-full px-2.5 py-1.5"
                  />
                </label>
                <label className="text-ui-sm block space-y-1">
                  <span style={{ color: "var(--text-secondary)" }}>Concurrency</span>
                  <input
                    type="number"
                    min={1}
                    max={16}
                    value={concurrency}
                    onChange={(e) => setConcurrency(Number(e.target.value) || 1)}
                    className="input-control font-mono-num w-full px-2.5 py-1.5"
                  />
                </label>
                <label className="text-ui-sm block space-y-1">
                  <span style={{ color: "var(--text-secondary)" }}>Max USD cap</span>
                  <input
                    type="number"
                    min={0}
                    step="0.05"
                    value={maxCostUsd}
                    onChange={(e) => setMaxCostUsd(e.target.value)}
                    className="input-control font-mono-num w-full px-2.5 py-1.5"
                  />
                </label>
              </div>
              <div className="space-y-2 border-t pt-3" style={{ borderColor: "var(--border-subtle)" }}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
                    Multi-Judge Jury ({juryModels.length}/3)
                  </span>
                  <div className="flex items-center gap-2">
                    {juryModels.length >= 2 && (
                      <select
                        aria-label="Quick Compare jury aggregation"
                        value={juryAggregation}
                        onChange={(e) =>
                          setJuryAggregation(e.target.value as "majority" | "mean")
                        }
                        className="input-control py-1 px-2 text-ui-sm"
                      >
                        <option value="majority">Majority</option>
                        <option value="mean">Mean</option>
                      </select>
                    )}
                    <button
                      type="button"
                      disabled={juryModels.length >= 3}
                      onClick={() =>
                        setJuryModels((prev) => [...prev, { model_id: "mock", base_url: "" }])
                      }
                      className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-2 py-1 font-medium disabled:opacity-40"
                      style={{ borderColor: "var(--border-subtle)", color: "var(--accent-cyan)" }}
                    >
                      + Jury judge
                    </button>
                  </div>
                </div>
                {juryModels.map((jm, jIdx) => (
                  <div key={jIdx} className="grid grid-cols-1 gap-2 sm:grid-cols-12">
                    <input
                      value={jm.model_id}
                      onChange={(e) =>
                        setJuryModels((prev) =>
                          prev.map((row, idx) =>
                            idx === jIdx ? { ...row, model_id: e.target.value } : row
                          )
                        )
                      }
                      placeholder={`Judge #${jIdx + 1} model`}
                      className="input-control font-mono-num px-2.5 py-1 sm:col-span-5"
                    />
                    <input
                      value={jm.base_url}
                      onChange={(e) =>
                        setJuryModels((prev) =>
                          prev.map((row, idx) =>
                            idx === jIdx ? { ...row, base_url: e.target.value } : row
                          )
                        )
                      }
                      placeholder="Base URL (opt)"
                      className="input-control font-mono-num px-2.5 py-1 sm:col-span-5"
                    />
                    <button
                      type="button"
                      onClick={() =>
                        setJuryModels((prev) => prev.filter((_, idx) => idx !== jIdx))
                      }
                      className="telemetry-transition text-ui-sm cursor-pointer rounded-md border px-2 py-1 sm:col-span-2"
                      style={{ borderColor: "var(--border-subtle)", color: "var(--accent-rose)" }}
                    >
                      Remove
                    </button>
                  </div>
                ))}
              </div>

              {estimate && (
                <div
                  className="text-ui-sm flex items-center justify-between border-t pt-3"
                  style={{ borderColor: "var(--border-subtle)" }}
                >
                  <span style={{ color: "var(--text-secondary)" }}>
                    Projected ({estimate.n_prompts} × {estimate.n_targets} cells)
                  </span>
                  <span
                    className="font-mono-num font-semibold"
                    style={{
                      color: estimate.exceeds_max_cost
                        ? "var(--accent-rose)"
                        : "var(--accent-cyan)",
                    }}
                  >
                    {formatUsd(estimate.total_usd)}
                  </span>
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <button
                  type="button"
                  onClick={() => void handleEstimate()}
                  className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3 py-2 font-medium hover:bg-[var(--bg-elevated)]"
                  style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
                >
                  <Calculator className="h-4 w-4" /> Estimate cost
                </button>
                <button
                  type="button"
                  disabled={status === "running"}
                  onClick={() => void handleLaunch()}
                  className="telemetry-transition text-ui-base inline-flex cursor-pointer items-center gap-2 rounded-md px-4 py-2 font-semibold hover:opacity-90 disabled:opacity-50"
                  style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
                >
                  <Play className="h-4 w-4" /> Run Quick Compare
                </button>
              </div>
            </div>
          </div>
        </Card>
      </div>

      {status !== "idle" && (
        <Card
          title="Side-by-side comparison matrix"
          subtitle="Live streamed responses, reasoning traces, latency, spend, and normalized scores"
          padding="none"
          actions={
            <div className="flex flex-wrap items-center gap-4">
              <StatusBadge status={status} />
              <span className="font-mono-num text-ui-sm">
                {completedCells}/{totalCells} ({pct}%) · {formatUsd(spentUsd)}
              </span>
            </div>
          }
        >
          <div className="h-[2px] w-full" style={{ backgroundColor: "var(--bg-elevated)" }}>
            <div
              className="h-full transition-[width] duration-200"
              style={{ width: `${pct}%`, backgroundColor: "var(--accent-cyan)" }}
            />
          </div>

          <div className="overflow-x-auto">
            <table className="text-ui-sm w-full text-left align-top">
              <thead>
                <tr className="border-b" style={{ borderColor: "var(--border-subtle)" }}>
                  <th className="w-64 px-5 py-3 font-medium" style={{ color: "var(--text-secondary)" }}>
                    Prompt and reference
                  </th>
                  {targets.map((t, idx) => (
                    <th
                      key={idx}
                      className="px-4 py-3 font-medium"
                      style={{ color: "var(--text-secondary)" }}
                    >
                      <span className="font-mono-num" style={{ color: "var(--accent-cyan)" }}>
                        {t.model_id}
                      </span>{" "}
                      ({t.model_backend})
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
                {prompts.map((p, pIdx) => {
                  const sid = p.sample_id?.trim() || `qc-${String(pIdx + 1).padStart(2, "0")}`;
                  return (
                    <tr key={sid}>
                      <td className="px-5 py-4">
                        <div className="font-mono-num font-semibold">{sid}</div>
                        <div className="mt-1">{p.prompt}</div>
                        {p.reference_answer && (
                          <div
                            className="font-mono-num mt-1.5"
                            style={{ color: "var(--accent-emerald)" }}
                          >
                            Gold: {p.reference_answer}
                          </div>
                        )}
                      </td>
                      {targets.map((_, tIdx) => {
                        const cell = cells.find(
                          (c) => c.sample_id === sid && c.target_index === tIdx
                        );
                        return (
                          <td key={tIdx} className="px-4 py-4">
                            {cell ? (
                              <div className="space-y-2">
                                {cell.error ? (
                                  <div style={{ color: "var(--accent-rose)" }}>{cell.error}</div>
                                ) : (
                                  <div>{cell.response_text || "(empty)"}</div>
                                )}
                                {cell.filtered_text && cell.filtered_text !== cell.response_text && (
                                  <div
                                    className="font-mono-num"
                                    style={{ color: "var(--text-secondary)" }}
                                  >
                                    Normalized: {cell.filtered_text}
                                  </div>
                                )}
                                {cell.reasoning_trace && (
                                  <details className="border-l-2 pl-2.5" style={{ borderColor: "var(--border-strong)" }}>
                                    <summary
                                      className="cursor-pointer font-medium"
                                      style={{ color: "var(--text-secondary)" }}
                                    >
                                      Reasoning trace
                                    </summary>
                                    <pre
                                      className="font-mono-num mt-1 whitespace-pre-wrap"
                                      style={{ color: "var(--text-muted)" }}
                                    >
                                      {cell.reasoning_trace}
                                    </pre>
                                  </details>
                                )}
                                <div
                                  className="font-mono-num flex flex-wrap gap-x-3 gap-y-1"
                                  style={{ color: "var(--text-muted)" }}
                                >
                                  <span>{formatLatencyMs(cell.latency_ms)}</span>
                                  <span>
                                    {formatTokens(cell.prompt_tokens + cell.completion_tokens)} tok
                                  </span>
                                  <span>{formatUsd(cell.cost_usd)}</span>
                                  {Object.entries(cell.metrics).map(([mk, mv]) => (
                                    <span key={mk} style={{ color: "var(--accent-cyan)" }}>
                                      {mk}={mv.toFixed(2)}
                                    </span>
                                  ))}
                                </div>
                              </div>
                            ) : (
                              <span style={{ color: "var(--text-muted)" }}>Pending...</span>
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {compareId && cells.length > 0 && (
            <div
              className="flex flex-wrap items-center justify-between gap-4 border-t px-5 py-4"
              style={{ borderColor: "var(--border-subtle)" }}
            >
              <div className="flex flex-wrap items-center gap-3">
                <button
                  type="button"
                  onClick={() => void handleSaveReceipts()}
                  className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3.5 py-2 font-semibold hover:opacity-90"
                  style={{
                    backgroundColor: "var(--accent-emerald)",
                    color: "var(--text-inverse)",
                  }}
                >
                  <Save className="h-4 w-4" /> Save as verified receipts
                </button>
                {savedReceipts && (
                  <span
                    className="font-mono-num text-ui-sm"
                    style={{ color: "var(--accent-emerald)" }}
                  >
                    Saved {savedReceipts.receipt_ids.length} receipts (verified:{" "}
                    {savedReceipts.verified.every(Boolean) ? "true" : "check vault"})
                  </span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={taskFilename}
                  onChange={(e) => setTaskFilename(e.target.value)}
                  aria-label="BYOT task filename"
                  className="input-control font-mono-num px-3 py-1.5"
                />
                <button
                  type="button"
                  onClick={() => void handleSaveTask()}
                  className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3.5 py-2 font-medium hover:bg-[var(--bg-elevated)]"
                  style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
                >
                  <FilePlus2 className="h-4 w-4" /> Save prompts as BYOT task
                </button>
                {savedTask && (
                  <span
                    className="font-mono-num text-ui-sm"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    Saved: {savedTask.task_path}
                  </span>
                )}
              </div>
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
