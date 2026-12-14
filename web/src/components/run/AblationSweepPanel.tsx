import { ArrowRight, Calculator, Play } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import { useJobTray } from "../../context/JobTrayContext";
import type {
  AblationSweepEstimateResponse,
  ProviderPreset,
  TaskSummary,
} from "../../types/evalStudio";
import { formatUsd } from "../../utils/format";
import { ErrorBanner, StatusBadge } from "../common";

interface AblationSweepPanelProps {
  tasks: TaskSummary[];
  presets: ProviderPreset[];
}

export function AblationSweepPanel({ tasks, presets }: AblationSweepPanelProps) {
  const { registerRunJob } = useJobTray();
  const [taskPath, setTaskPath] = useState(tasks[0]?.path ?? "");
  const [backend, setBackend] = useState<"mock" | "http-byok">("mock");
  const [modelId, setModelId] = useState("mock-deterministic");
  const [baseUrl, setBaseUrl] = useState("");
  const [thinkingValues, setThinkingValues] = useState<boolean[]>([false]);
  const [effortValues, setEffortValues] = useState<string[]>([]);
  const [filterPresets, setFilterPresets] = useState<string[]>(["none", "clinical_normalize"]);
  const [fewShotValues, setFewShotValues] = useState<number[]>([0]);
  const [limit, setLimit] = useState("");
  const [maxCostUsd, setMaxCostUsd] = useState("1.00");

  const [estimate, setEstimate] = useState<AblationSweepEstimateResponse | null>(null);
  const [estimating, setEstimating] = useState(false);
  const [status, setStatus] = useState<string>("idle");
  const [completedSamples, setCompletedSamples] = useState(0);
  const [totalSamples, setTotalSamples] = useState(0);
  const [spentUsd, setSpentUsd] = useState(0);
  const [receiptIds, setReceiptIds] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);
  const cleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    if (!taskPath && tasks[0]?.path) {
      setTaskPath(tasks[0].path);
    }
  }, [tasks, taskPath]);

  useEffect(() => () => cleanupRef.current?.(), []);

  const effEfforts: Array<string | null> = effortValues.length > 0 ? effortValues : [null];
  const effThinking = thinkingValues.length > 0 ? thinkingValues : [false];
  const effFilters = filterPresets.length > 0 ? filterPresets : ["none"];
  const effFewShot = fewShotValues.length > 0 ? fewShotValues : [0];

  const armCount = useMemo(
    () => effThinking.length * effEfforts.length * effFilters.length * effFewShot.length,
    [effThinking.length, effEfforts.length, effFilters.length, effFewShot.length]
  );

  const toggleItem = <T,>(list: T[], val: T, setter: (next: T[]) => void) => {
    setter(list.includes(val) ? list.filter((x) => x !== val) : [...list, val]);
  };

  const buildRequest = () => ({
    task_path: taskPath,
    model_backend: backend,
    model_id: modelId,
    base_url: baseUrl.trim() || undefined,
    thinking_values: effThinking,
    reasoning_efforts: effEfforts,
    filter_presets: effFilters,
    few_shot_values: effFewShot,
    limit: limit.trim() ? Number.parseInt(limit, 10) : null,
    max_cost_usd: maxCostUsd.trim() ? Number.parseFloat(maxCostUsd) : null,
  });

  const handleEstimate = async () => {
    if (!taskPath) return;
    setEstimating(true);
    setError(null);
    try {
      const res = await api.estimateAblationSweep(buildRequest());
      setEstimate(res);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to estimate ablation sweep.");
    } finally {
      setEstimating(false);
    }
  };

  const handleLaunch = async () => {
    if (!taskPath || armCount > 16) return;
    setError(null);
    setReceiptIds([]);
    setCompletedSamples(0);
    setTotalSamples(0);
    setSpentUsd(0);
    try {
      const launched = await api.launchAblationSweep(buildRequest());
      setStatus("running");
      registerRunJob({
        runId: launched.run_id,
        kind: "ablation",
        label: `Sweep (${launched.n_arms} arms)`,
        modelId,
        total: 0,
        maxCostUsd: Number.parseFloat(maxCostUsd) || 1.0,
      });
      cleanupRef.current?.();
      cleanupRef.current = api.subscribeRunEvents(launched.run_id, {
        onRunStarted: (ev) => setTotalSamples(ev.total_samples),
        onSampleScored: (ev) => {
          setCompletedSamples((c) => Math.max(c + 1, ev.index + 1));
          setTotalSamples(ev.total);
          setSpentUsd(ev.spent_usd);
        },
        onCompleted: (ev) => {
          setStatus("completed");
          setSpentUsd(ev.spent_usd);
          if (ev.receipt_ids && ev.receipt_ids.length > 0) {
            setReceiptIds(ev.receipt_ids);
          }
        },
        onBudgetExceeded: (ev) => {
          setStatus("budget_exceeded");
          setSpentUsd(ev.spent_usd);
          setError(ev.error);
        },
        onError: (err) => {
          setStatus("failed");
          setError(err.message);
        },
      });
    } catch (err: unknown) {
      setStatus("failed");
      setError(err instanceof Error ? err.message : "Failed to launch ablation sweep.");
    }
  };

  const applyPreset = (presetId: string) => {
    const preset = presets.find((p) => p.id === presetId);
    if (!preset) return;
    setBackend(preset.id === "mock" ? "mock" : "http-byok");
    setBaseUrl(preset.default_base_url);
    if (preset.models[0]) {
      setModelId(preset.models[0].id);
    }
  };

  return (
    <div className="space-y-5">
      {error && <ErrorBanner error={error} onDismiss={() => setError(null)} />}

      <section
        className="space-y-4 rounded-md border p-5"
        style={{ backgroundColor: "var(--bg-surface)", borderColor: "var(--border-subtle)" }}
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-ui-lg font-semibold" style={{ color: "var(--text-primary)" }}>
              Controlled harness ablation sweep
            </h2>
            <p className="text-[13px]" style={{ color: "var(--text-secondary)" }}>
              Lock one model and sweep thinking, reasoning effort, filters, and few-shot k under
              one shared budget cap.
            </p>
          </div>
          <span
            className="font-mono-num rounded border px-3 py-1 text-[13px] font-semibold"
            style={{
              borderColor: armCount > 16 ? "var(--accent-rose)" : "var(--accent-cyan)",
              color: armCount > 16 ? "var(--accent-rose)" : "var(--accent-cyan)",
            }}
          >
            {armCount} arms {armCount > 16 ? "(max 16)" : ""}
          </span>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <label className="text-ui-sm block space-y-1">
            <span style={{ color: "var(--text-secondary)" }}>Task YAML</span>
            <select
              aria-label="Sweep task"
              value={taskPath}
              onChange={(e) => setTaskPath(e.target.value)}
              className="input-control w-full px-3 py-2"
            >
              {tasks.map((t) => (
                <option key={t.path} value={t.path}>
                  {t.name} ({t.path})
                </option>
              ))}
            </select>
          </label>

          <label className="text-ui-sm block space-y-1">
            <span style={{ color: "var(--text-secondary)" }}>Locked Model Preset</span>
            <select
              aria-label="Locked model preset"
              onChange={(e) => applyPreset(e.target.value)}
              defaultValue=""
              className="input-control w-full px-3 py-2"
            >
              <option value="" disabled>
                Choose preset...
              </option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.name}
                </option>
              ))}
            </select>
          </label>

          <label className="text-ui-sm block space-y-1">
            <span style={{ color: "var(--text-secondary)" }}>Locked Model ID</span>
            <input
              value={modelId}
              onChange={(e) => setModelId(e.target.value)}
              className="input-control font-mono-num w-full px-3 py-2"
            />
          </label>
        </div>

        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-4">
          <div className="space-y-1.5">
            <span className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
              Thinking
            </span>
            <div className="flex flex-wrap gap-1.5">
              {[
                { val: false, label: "Off" },
                { val: true, label: "On" },
              ].map((opt) => {
                const active = thinkingValues.includes(opt.val);
                return (
                  <button
                    key={opt.label}
                    type="button"
                    onClick={() => toggleItem(thinkingValues, opt.val, setThinkingValues)}
                    className="cursor-pointer rounded border px-2.5 py-1 text-[13px] font-medium"
                    style={{
                      backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-elevated)",
                      borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                      color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                    }}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-1.5">
            <span className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
              Reasoning Effort
            </span>
            <div className="flex flex-wrap gap-1.5">
              {["low", "medium", "high"].map((eff) => {
                const active = effortValues.includes(eff);
                return (
                  <button
                    key={eff}
                    type="button"
                    onClick={() => toggleItem(effortValues, eff, setEffortValues)}
                    className="cursor-pointer rounded border px-2.5 py-1 text-[13px] font-medium"
                    style={{
                      backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-elevated)",
                      borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                      color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                    }}
                  >
                    {eff}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-1.5">
            <span className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
              Filter Preset
            </span>
            <div className="flex flex-wrap gap-1.5">
              {["none", "clinical_normalize"].map((flt) => {
                const active = filterPresets.includes(flt);
                return (
                  <button
                    key={flt}
                    type="button"
                    onClick={() => toggleItem(filterPresets, flt, setFilterPresets)}
                    className="cursor-pointer rounded border px-2.5 py-1 text-[13px] font-medium"
                    style={{
                      backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-elevated)",
                      borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                      color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                    }}
                  >
                    {flt}
                  </button>
                );
              })}
            </div>
          </div>

          <div className="space-y-1.5">
            <span className="text-ui-sm font-medium" style={{ color: "var(--text-secondary)" }}>
              Few-Shot K
            </span>
            <div className="flex flex-wrap gap-1.5">
              {[0, 3].map((k) => {
                const active = fewShotValues.includes(k);
                return (
                  <button
                    key={k}
                    type="button"
                    onClick={() => toggleItem(fewShotValues, k, setFewShotValues)}
                    className="cursor-pointer rounded border px-2.5 py-1 text-[13px] font-medium"
                    style={{
                      backgroundColor: active ? "var(--accent-cyan-soft)" : "var(--bg-elevated)",
                      borderColor: active ? "var(--accent-cyan)" : "var(--border-subtle)",
                      color: active ? "var(--accent-cyan)" : "var(--text-secondary)",
                    }}
                  >
                    k={k}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        <div className="grid gap-4 md:grid-cols-3">
          <label className="text-ui-sm block space-y-1">
            <span style={{ color: "var(--text-secondary)" }}>Sample limit (optional)</span>
            <input
              value={limit}
              onChange={(e) => setLimit(e.target.value)}
              placeholder="All samples"
              className="input-control font-mono-num w-full px-3 py-2"
            />
          </label>
          <label className="text-ui-sm block space-y-1">
            <span style={{ color: "var(--text-secondary)" }}>Max Total Cost (USD)</span>
            <input
              value={maxCostUsd}
              onChange={(e) => setMaxCostUsd(e.target.value)}
              className="input-control font-mono-num w-full px-3 py-2"
            />
          </label>
          <div className="flex items-end gap-2">
            <button
              type="button"
              disabled={estimating || !taskPath || armCount > 16}
              onClick={() => void handleEstimate()}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded border px-3 py-2 text-[13px] font-medium disabled:opacity-40"
              style={{
                backgroundColor: "var(--bg-elevated)",
                borderColor: "var(--border-subtle)",
                color: "var(--text-primary)",
              }}
            >
              <Calculator className="h-4 w-4" />
              {estimating ? "Estimating..." : "Estimate Sweep"}
            </button>
            <button
              type="button"
              disabled={!taskPath || armCount > 16 || status === "running"}
              onClick={() => void handleLaunch()}
              className="inline-flex cursor-pointer items-center gap-1.5 rounded border px-4 py-2 text-[13px] font-semibold disabled:opacity-40"
              style={{
                backgroundColor: "var(--accent-cyan)",
                borderColor: "var(--accent-cyan)",
                color: "var(--text-inverse)",
              }}
            >
              <Play className="h-4 w-4" />
              Launch Sweep
            </button>
          </div>
        </div>

        {estimate && (
          <div
            className="font-mono-num rounded border px-3.5 py-2.5 text-[13px]"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: estimate.exceeds_max_cost
                ? "var(--accent-rose)"
                : "var(--border-subtle)",
              color: "var(--text-primary)",
            }}
          >
            Pre-flight estimate: {estimate.n_arms} arms · {formatUsd(estimate.per_arm_usd)}/arm ·{" "}
            <strong>Total {formatUsd(estimate.total_usd)}</strong>
            {estimate.exceeds_max_cost ? " (EXCEEDS MAX COST CAP)" : ""}
          </div>
        )}

        {status !== "idle" && (
          <div
            className="flex flex-wrap items-center justify-between gap-3 rounded border px-3.5 py-2.5 text-[13px]"
            style={{
              backgroundColor: "var(--bg-elevated)",
              borderColor: "var(--border-subtle)",
            }}
          >
            <div className="flex items-center gap-2.5">
              <StatusBadge status={status} />
              <span className="font-mono-num" style={{ color: "var(--text-secondary)" }}>
                {completedSamples}/{totalSamples} samples · {formatUsd(spentUsd)}
              </span>
            </div>
            {receiptIds.length > 0 && (
              <Link
                to={`/compare?runs=${encodeURIComponent(receiptIds.join(","))}&tab=ablations`}
                className="inline-flex items-center gap-1 font-semibold"
                style={{ color: "var(--accent-emerald)" }}
              >
                Inspect Sweep in Compare Ablations <ArrowRight className="h-4 w-4" />
              </Link>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
