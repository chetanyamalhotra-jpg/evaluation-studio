import {
  ArrowRight,
  BookOpen,
  FlaskConical,
  GitCompare,
  Play,
} from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api/client";
import { Card, EmptyState, ErrorBanner, LoadingSkeleton } from "../components/common";
import {
  InteractiveEvalLoop,
  type EvalLoopMetrics,
} from "../components/home/InteractiveEvalLoop";
import { BrandLogo } from "../components/ui/BrandLogo";
import {
  MiniSparkline,
  RadialGauge,
  VisualMetricBar,
} from "../components/ui/GraphicalGauges";
import { useJobTray } from "../context/JobTrayContext";
import type { WorkspaceOverviewResponse } from "../types/evalStudio";
import { formatMetric, formatUsd } from "../utils/format";

export function WorkspaceHomePage() {
  const navigate = useNavigate();
  const { jobs } = useJobTray();
  const [overview, setOverview] = useState<WorkspaceOverviewResponse | null>(null);
  const [endpointsCount, setEndpointsCount] = useState(0);
  const [tasksCount, setTasksCount] = useState(0);
  const [papersCount, setPapersCount] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const controller = new AbortController();

    api
      .getWorkspaceOverview(controller.signal)
      .then(setOverview)
      .catch((err: unknown) => {
        if (err instanceof Error && err.name !== "AbortError") {
          setError(err.message);
        }
      })
      .finally(() => setLoading(false));

    if (typeof api.getByokStatus === "function") {
      api
        .getByokStatus(controller.signal)
        .then((res) => {
          setEndpointsCount(res.roles.filter((r) => r.configured).length);
        })
        .catch(() => undefined);
    }
    if (typeof api.listTasks === "function") {
      api
        .listTasks(controller.signal)
        .then((res) => {
          setTasksCount(res.tasks.length);
        })
        .catch(() => undefined);
    }
    if (typeof api.listPapers === "function") {
      api
        .listPapers(controller.signal)
        .then((res) => {
          setPapersCount(res.samples.length + res.compiled_suites.length);
        })
        .catch(() => undefined);
    }

    return () => controller.abort();
  }, []);

  if (loading) {
    return (
      <div className="space-y-6">
        <LoadingSkeleton lines={8} />
      </div>
    );
  }

  const liveJobCount = jobs.filter((j) => j.status === "running").length;
  const activeCount = liveJobCount + (overview?.active_and_resumable_runs.length ?? 0);
  const totalRuns7d = overview?.total_runs_7d ?? 0;
  const spend7d = overview?.spend_7d_usd ?? 0;
  const safetyAlerts = overview?.safety_gate_failures ?? [];
  const pendingReviews = overview?.pending_human_reviews ?? [];
  const totalSplits = pendingReviews.reduce((acc, item) => acc + item.split_count, 0);
  const runGroups = overview?.run_groups ?? [];

  const groupScores = runGroups
    .map((g) => g.best_score)
    .filter((s): s is number => s != null && Number.isFinite(s));
  const bestGroup = runGroups.find((g) => g.best_score != null) ?? null;
  const bestOverallScore = groupScores.length > 0 ? Math.max(...groupScores) : null;

  const totalPendingItems = pendingReviews.reduce((acc, p) => acc + p.total_samples, 0);
  const totalGradedItems = pendingReviews.reduce((acc, p) => acc + p.graded_count, 0);
  const reviewClearancePct =
    totalSplits === 0
      ? 100
      : totalPendingItems > 0
        ? Math.round((totalGradedItems / totalPendingItems) * 100)
        : 0;

  const safetyPassPct =
    totalRuns7d > 0
      ? Math.max(0, Math.round(((totalRuns7d - safetyAlerts.length) / totalRuns7d) * 100))
      : safetyAlerts.length > 0
        ? 0
        : 100;

  const spendBudgetRef = 5;
  const spendProgressPct = Math.min(100, Math.round((spend7d / spendBudgetRef) * 100));

  const loopMetrics: EvalLoopMetrics = {
    endpointsCount,
    tasksCount,
    papersCount,
    activeRunsCount: activeCount,
    recentRunsCount: totalRuns7d,
    pendingSplitsCount: totalSplits,
    safetyAlertCount: safetyAlerts.length,
    bestScore: bestOverallScore,
    bestMetricName: bestGroup?.primary_metric ?? null,
    runGroupsCount: runGroups.length,
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3.5">
          <BrandLogo size={42} showWordmark={false} />
          <div>
            <h1
              className="text-[26px] font-semibold tracking-[-0.03em]"
              style={{ color: "var(--text-primary)" }}
            >
              Workspace Mission Control
            </h1>
            <p className="text-ui-base mt-0.5 max-w-[66ch]" style={{ color: "var(--text-secondary)" }}>
              Monitor active evaluations, critical-harm alerts, pending clinician reviews, and auto-grouped run clusters.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => navigate("/run?mode=quick")}
            className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3.5 py-2 font-semibold hover:opacity-90"
            style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
          >
            <Play className="h-4 w-4" /> Quick Compare
          </button>
          <button
            type="button"
            onClick={() => navigate("/papers")}
            className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3.5 py-2 font-semibold hover:opacity-90"
            style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
          >
            <BookOpen className="h-4 w-4" /> Compile Paper Mode B
          </button>
          <button
            type="button"
            onClick={() => navigate("/tests")}
            className="telemetry-transition text-ui-sm inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-3.5 py-2 font-semibold hover:opacity-90"
            style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
          >
            <FlaskConical className="h-4 w-4" /> Import Clinical Starter
          </button>
        </div>
      </div>

      {error && <ErrorBanner error={error} />}

      <InteractiveEvalLoop metrics={loopMetrics} onNavigate={(path) => navigate(path)} />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="card-luminous flex flex-col justify-between gap-3 p-4">
          <RadialGauge
            value={activeCount > 0 ? Math.min(100, activeCount * 25) : 0}
            label="Active & Resumable Jobs"
            sublabel={`${totalRuns7d} completed (7d)`}
            displayValue={String(activeCount)}
            tone="cyan"
            size={68}
          />
          <VisualMetricBar
            label="Job activity"
            showLegend={false}
            segments={[
              { key: "active", label: "Active", value: activeCount, tone: "cyan" },
              { key: "recent", label: "7d", value: Math.max(0, totalRuns7d), tone: "emerald" },
            ]}
          />
        </div>

        <div className="card-luminous flex flex-col justify-between gap-3 p-4">
          <div className="flex items-center justify-between gap-2">
            <RadialGauge
              value={spendProgressPct}
              label={`7-Day Spend (${totalRuns7d} runs)`}
              sublabel={`Ref cap ${formatUsd(spendBudgetRef)}`}
              displayValue={formatUsd(spend7d)}
              tone="emerald"
              size={68}
            />
          </div>
          <div className="flex items-center justify-between gap-2">
            <span className="text-[13px]" style={{ color: "var(--text-muted)" }}>
              Cluster trend
            </span>
            <MiniSparkline
              values={groupScores.length > 0 ? [...groupScores].reverse() : [0.5, 0.5]}
              label="Run cluster score trend"
              tone="cyan"
              width={116}
              height={28}
            />
          </div>
        </div>

        <div className="card-luminous flex flex-col justify-between gap-3 p-4">
          <RadialGauge
            value={safetyPassPct}
            label="Safety Gate Alerts"
            sublabel={safetyAlerts.length > 0 ? `${safetyAlerts.length} failed gate(s)` : "All gates clear"}
            displayValue={String(safetyAlerts.length)}
            tone={safetyAlerts.length > 0 ? "rose" : "emerald"}
            size={68}
          />
          <VisualMetricBar
            label="Safety status"
            showLegend={false}
            segments={[
              {
                key: "clear",
                label: "Pass",
                value: Math.max(0, totalRuns7d - safetyAlerts.length),
                tone: "emerald",
              },
              { key: "fail", label: "Alert", value: safetyAlerts.length, tone: "rose" },
            ]}
          />
        </div>

        <div className="card-luminous flex flex-col justify-between gap-3 p-4">
          <RadialGauge
            value={reviewClearancePct}
            label="Pending Judge Splits"
            sublabel={
              totalSplits > 0
                ? `${totalGradedItems}/${totalPendingItems} graded`
                : "Queue clear"
            }
            displayValue={String(totalSplits)}
            tone={totalSplits > 0 ? "amber" : "emerald"}
            size={68}
          />
          <VisualMetricBar
            label="Review clearance"
            showLegend={false}
            segments={[
              { key: "graded", label: "Graded", value: totalGradedItems, tone: "emerald" },
              { key: "splits", label: "Splits", value: totalSplits, tone: "amber" },
            ]}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <Card
          luminous
          title="Auto-grouped run clusters"
          subtitle="Grouped automatically by ablation sweep, source paper, or task"
          padding="none"
          className="lg:col-span-7"
        >
          {!overview || overview.run_groups.length === 0 ? (
            <div className="p-6">
              <EmptyState
                title="No evaluation receipts yet"
                description="Launch a smoke evaluation or Quick Compare to populate grouped telemetry."
                action={
                  <button
                    type="button"
                    onClick={() => navigate("/run")}
                    className="telemetry-transition text-ui-sm cursor-pointer rounded-md px-3.5 py-2 font-semibold"
                    style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
                  >
                    Launch first run
                  </button>
                }
              />
            </div>
          ) : (
            <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
              {overview.run_groups.map((grp) => {
                const scorePct =
                  grp.best_score != null ? Math.max(4, Math.min(100, Math.round(grp.best_score * 100))) : 0;
                return (
                  <div
                    key={grp.group_key}
                    className="flex flex-wrap items-center justify-between gap-3 px-5 py-3.5 text-[13px]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-2">
                        <span
                          className="font-mono-num rounded border px-1.5 py-0.5 uppercase"
                          style={{
                            borderColor: "var(--border-subtle)",
                            color: "var(--accent-cyan)",
                          }}
                        >
                          {grp.group_type}
                        </span>
                        <span className="truncate font-semibold" style={{ color: "var(--text-primary)" }}>
                          {grp.label}
                        </span>
                        {grp.has_safety_failure && (
                          <span className="font-mono-num font-semibold" style={{ color: "var(--accent-rose)" }}>
                            SAFETY FAIL
                          </span>
                        )}
                      </div>
                      <p className="font-mono-num mt-1" style={{ color: "var(--text-muted)" }}>
                        {grp.receipt_ids.length} receipt(s)
                        {grp.best_score != null && grp.primary_metric
                          ? ` | Best ${grp.primary_metric}: ${formatMetric(grp.best_score)}`
                          : ""}
                      </p>
                      {grp.best_score != null && (
                        <div
                          className="mt-1.5 h-1.5 w-44 overflow-hidden rounded-full"
                          style={{ backgroundColor: "var(--bg-elevated)" }}
                          aria-hidden="true"
                        >
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${scorePct}%`,
                              backgroundColor: grp.has_safety_failure
                                ? "var(--accent-rose)"
                                : "var(--accent-cyan)",
                            }}
                          />
                        </div>
                      )}
                    </div>

                    <div className="flex shrink-0 items-center gap-2">
                      <button
                        type="button"
                        onClick={() =>
                          navigate(`/receipts?receipt=${encodeURIComponent(grp.receipt_ids[0] ?? "")}`)
                        }
                        className="cursor-pointer rounded border px-2.5 py-1 font-medium hover:opacity-85"
                        style={{ borderColor: "var(--border-subtle)", color: "var(--text-primary)" }}
                      >
                        Diagnose
                      </button>
                      {grp.receipt_ids.length >= 2 && (
                        <button
                          type="button"
                          onClick={() =>
                            navigate(
                              `/compare?runs=${encodeURIComponent(grp.receipt_ids.slice(0, 6).join(","))}`
                            )
                          }
                          className="inline-flex cursor-pointer items-center gap-1 rounded border px-2.5 py-1 font-medium hover:opacity-85"
                          style={{ borderColor: "var(--accent-cyan)", color: "var(--accent-cyan)" }}
                        >
                          <GitCompare className="h-3.5 w-3.5" /> Compare
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Card>

        <Card
          luminous
          title="Attention queue"
          subtitle="Safety gate failures, resumable runs, and pending clinician reviews"
          padding="none"
          className="lg:col-span-5"
        >
          {safetyAlerts.length === 0 &&
          pendingReviews.length === 0 &&
          (overview?.active_and_resumable_runs.length ?? 0) === 0 ? (
            <div className="p-6 text-[13px]" style={{ color: "var(--text-secondary)" }}>
              All safety gates clear and no pending clinician reviews.
            </div>
          ) : (
            <div className="divide-y" style={{ borderColor: "var(--border-subtle)" }}>
              {safetyAlerts.map((sf) => (
                <div
                  key={`sf-${sf.receipt_id}`}
                  className="flex items-center justify-between gap-3 px-5 py-3 text-[13px]"
                >
                  <div className="min-w-0">
                    <p className="truncate font-semibold" style={{ color: "var(--accent-rose)" }}>
                      Safety gate failed: {sf.receipt_id}
                    </p>
                    <p className="font-mono-num truncate" style={{ color: "var(--text-muted)" }}>
                      {sf.model_id} | {sf.critical_harm_count} critical harm(s)
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      navigate(
                        `/receipts?receipt=${encodeURIComponent(sf.receipt_id)}&triage=critical_harm`
                      )
                    }
                    className="inline-flex shrink-0 cursor-pointer items-center gap-1 font-semibold"
                    style={{ color: "var(--accent-rose)" }}
                  >
                    Inspect <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}

              {pendingReviews.map((pr) => (
                <div
                  key={`pr-${pr.receipt_id}`}
                  className="flex items-center justify-between gap-3 px-5 py-3 text-[13px]"
                >
                  <div className="min-w-0">
                    <p className="truncate font-semibold" style={{ color: "var(--accent-amber)" }}>
                      Review queue: {pr.receipt_id}
                    </p>
                    <p className="font-mono-num truncate" style={{ color: "var(--text-muted)" }}>
                      {pr.graded_count}/{pr.total_samples} graded | {pr.split_count} split(s)
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      navigate(
                        `/receipts?receipt=${encodeURIComponent(pr.receipt_id)}&view=review`
                      )
                    }
                    className="inline-flex shrink-0 cursor-pointer items-center gap-1 font-semibold"
                    style={{ color: "var(--accent-amber)" }}
                  >
                    Grade <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}

              {overview?.active_and_resumable_runs.map((run) => (
                <div
                  key={`run-${run.run_id}`}
                  className="flex items-center justify-between gap-3 px-5 py-3 text-[13px]"
                >
                  <div className="min-w-0">
                    <p className="truncate font-semibold" style={{ color: "var(--accent-cyan)" }}>
                      {run.status.toUpperCase()}: {run.task_name}
                    </p>
                    <p className="font-mono-num truncate" style={{ color: "var(--text-muted)" }}>
                      {run.completed_samples}/{run.total_samples} | {formatUsd(run.spent_usd)}
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() => navigate("/run")}
                    className="inline-flex shrink-0 cursor-pointer items-center gap-1 font-semibold"
                    style={{ color: "var(--accent-cyan)" }}
                  >
                    Open <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
