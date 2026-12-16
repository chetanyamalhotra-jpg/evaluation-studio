import {
  Activity,
  ArrowRight,
  BookOpen,
  FlaskConical,
  GitCompare,
  Play,
  Plug,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import { useId, useState, type ReactNode } from "react";
import { formatMetric } from "../../utils/format";
import { preloadRoute } from "../../utils/routePreload";
import { BrandLogo } from "../ui/BrandLogo";

export interface EvalLoopMetrics {
  endpointsCount: number;
  tasksCount: number;
  papersCount: number;
  activeRunsCount: number;
  recentRunsCount: number;
  pendingSplitsCount: number;
  safetyAlertCount: number;
  bestScore: number | null;
  bestMetricName: string | null;
  runGroupsCount: number;
}

export interface InteractiveEvalLoopProps {
  metrics: EvalLoopMetrics;
  onNavigate: (path: string) => void;
}

type StageId = "connect" | "curate" | "run" | "diagnose" | "analyze";
type StageTone = "cyan" | "emerald" | "amber" | "rose";

interface StageNodeDef {
  id: StageId;
  step: number;
  label: string;
  route: string;
  statText: string;
  detailText: string;
  actionLabel: string;
  tone: StageTone;
  ringPercent: number;
  icon: ReactNode;
  posStyle: { left: string; top: string };
}

const TONE_COLOR: Record<StageTone, string> = {
  cyan: "var(--accent-cyan)",
  emerald: "var(--accent-emerald)",
  amber: "var(--accent-amber)",
  rose: "var(--accent-rose)",
};

const TONE_SOFT: Record<StageTone, string> = {
  cyan: "var(--accent-cyan-soft)",
  emerald: "var(--accent-emerald-soft)",
  amber: "var(--accent-amber-soft)",
  rose: "var(--accent-rose-soft)",
};

interface EdgeDef {
  from: StageId;
  to: StageId;
  d: string;
}

const ORBITAL_EDGES: EdgeDef[] = [
  { from: "connect", to: "curate", d: "M 144 120 Q 285 45 480 56" },
  { from: "curate", to: "run", d: "M 480 56 Q 675 45 816 120" },
  { from: "run", to: "diagnose", d: "M 816 120 Q 845 255 710 355" },
  { from: "diagnose", to: "analyze", d: "M 710 355 Q 480 398 250 355" },
  { from: "analyze", to: "connect", d: "M 250 355 Q 115 255 144 120" },
];

function MiniStatusRing({
  percent,
  tone,
  pulse = false,
}: {
  percent: number;
  tone: StageTone;
  pulse?: boolean;
}) {
  const clamped = Math.max(8, Math.min(100, percent));
  const r = 11;
  const c = 2 * Math.PI * r;
  const dashOffset = c * (1 - clamped / 100);
  const stroke = TONE_COLOR[tone];

  return (
    <span className="relative inline-flex h-7 w-7 shrink-0 items-center justify-center">
      <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
        {pulse && (
          <circle
            cx="14"
            cy="14"
            r={r + 2}
            fill="none"
            stroke={stroke}
            strokeWidth="1.2"
            className="live-pulse-ring"
            style={{ transformOrigin: "14px 14px" }}
          />
        )}
        <circle
          cx="14"
          cy="14"
          r={r}
          fill="none"
          stroke="var(--border-subtle)"
          strokeWidth="2.5"
        />
        <circle
          cx="14"
          cy="14"
          r={r}
          fill="none"
          stroke={stroke}
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={dashOffset}
          transform="rotate(-90 14 14)"
        />
      </svg>
    </span>
  );
}

export function InteractiveEvalLoop({ metrics, onNavigate }: InteractiveEvalLoopProps) {
  const rawId = useId();
  const uid = rawId.replace(/:/g, "");
  const [hoveredId, setHoveredId] = useState<StageId | null>(null);

  const flowGradId = `es-loop-flow-${uid}`;
  const feedbackGradId = `es-loop-fb-${uid}`;
  const arrowId = `es-loop-arrow-${uid}`;
  const feedbackArrowId = `es-loop-fb-arrow-${uid}`;

  const diagnoseTone: StageTone =
    metrics.safetyAlertCount > 0
      ? "rose"
      : metrics.pendingSplitsCount > 0
        ? "amber"
        : "emerald";

  const stages: StageNodeDef[] = [
    {
      id: "connect",
      step: 1,
      label: "Connect",
      route: "/settings",
      statText:
        metrics.endpointsCount > 0 ? `${metrics.endpointsCount} configured` : "BYOK & Local",
      detailText:
        metrics.endpointsCount > 0
          ? `${metrics.endpointsCount} provider key(s) active for target, judge, and extractor roles.`
          : "Configure BYOK API credentials or scan local Ollama / vLLM / LM Studio endpoints.",
      actionLabel: "Configure providers",
      tone: metrics.endpointsCount > 0 ? "emerald" : "cyan",
      ringPercent: metrics.endpointsCount > 0 ? 100 : 35,
      icon: <Plug className="h-4 w-4" />,
      posStyle: { left: "15%", top: "28%" },
    },
    {
      id: "curate",
      step: 2,
      label: "Curate & Compile",
      route: "/tests",
      statText: `${metrics.tasksCount} tasks / ${metrics.papersCount} papers`,
      detailText: `${metrics.tasksCount} declarative task specs and ${metrics.papersCount} BYOP paper assets ready for evaluation.`,
      actionLabel: "Open test workbench",
      tone: "cyan",
      ringPercent: metrics.tasksCount + metrics.papersCount > 0 ? 84 : 25,
      icon: <FlaskConical className="h-4 w-4" />,
      posStyle: { left: "50%", top: "13%" },
    },
    {
      id: "run",
      step: 3,
      label: "Run & Ablate",
      route: "/run",
      statText: `${metrics.activeRunsCount} active / ${metrics.recentRunsCount} (7d)`,
      detailText: `${metrics.activeRunsCount} live or resumable job(s) and ${metrics.recentRunsCount} total evaluation runs in the last 7 days.`,
      actionLabel: "Launch evaluation",
      tone: metrics.activeRunsCount > 0 ? "cyan" : "emerald",
      ringPercent: metrics.activeRunsCount > 0 ? 72 : Math.min(100, 30 + metrics.recentRunsCount * 10),
      icon: <Activity className="h-4 w-4" />,
      posStyle: { left: "85%", top: "28%" },
    },
    {
      id: "diagnose",
      step: 4,
      label: "Diagnose & Review",
      route: "/receipts",
      statText: `${metrics.pendingSplitsCount} splits / ${metrics.safetyAlertCount} alerts`,
      detailText:
        metrics.safetyAlertCount > 0
          ? `${metrics.safetyAlertCount} safety gate alert(s) and ${metrics.pendingSplitsCount} pending clinician split(s) need triage.`
          : `${metrics.pendingSplitsCount} pending clinician split(s) and zero critical safety alerts.`,
      actionLabel: "Inspect receipts",
      tone: diagnoseTone,
      ringPercent: metrics.safetyAlertCount > 0 ? 40 : metrics.pendingSplitsCount > 0 ? 68 : 100,
      icon: <ShieldAlert className="h-4 w-4" />,
      posStyle: { left: "74%", top: "82.5%" },
    },
    {
      id: "analyze",
      step: 5,
      label: "Analyze & Ship",
      route: "/compare",
      statText:
        metrics.bestScore != null
          ? `${metrics.bestMetricName ?? "Best"}: ${formatMetric(metrics.bestScore)}`
          : `${metrics.runGroupsCount} run groups`,
      detailText:
        metrics.bestScore != null
          ? `Peak cluster score ${formatMetric(metrics.bestScore)} across ${metrics.runGroupsCount} auto-grouped run cluster(s).`
          : `Compare Pareto cost/latency frontiers, subgroup heatmaps, and CI regression gates.`,
      actionLabel: "Open compare lab",
      tone: "emerald",
      ringPercent:
        metrics.bestScore != null ? Math.max(15, Math.round(metrics.bestScore * 100)) : 45,
      icon: <GitCompare className="h-4 w-4" />,
      posStyle: { left: "26%", top: "82.5%" },
    },
  ];

  const activeStage = stages.find((s) => s.id === hoveredId) ?? null;

  return (
    <section aria-label="Interactive closed-loop evaluation workflow">
      {/* Desktop Orbital Diagram */}
      <div className="card-luminous relative hidden h-[430px] overflow-hidden p-4 lg:block">
        <svg
          viewBox="0 0 960 430"
          preserveAspectRatio="none"
          className="pointer-events-none absolute inset-0 h-full w-full"
          aria-hidden="true"
        >
          <defs>
            <linearGradient id={flowGradId} x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#06B6D4" />
              <stop offset="100%" stopColor="#10B981" />
            </linearGradient>
            <linearGradient id={feedbackGradId} x1="100%" y1="100%" x2="0%" y2="0%">
              <stop offset="0%" stopColor="#0F766E" />
              <stop offset="50%" stopColor="#06B6D4" />
              <stop offset="100%" stopColor="#10B981" />
            </linearGradient>
            <marker
              id={arrowId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#06B6D4" />
            </marker>
            <marker
              id={feedbackArrowId}
              viewBox="0 0 10 10"
              refX="8"
              refY="5"
              markerWidth="6"
              markerHeight="6"
              orient="auto-start-reverse"
            >
              <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#10B981" />
            </marker>
          </defs>

          {/* Subtle orbital guide rings */}
          <ellipse
            cx="480"
            cy="218"
            rx="340"
            ry="158"
            fill="none"
            stroke="var(--border-subtle)"
            strokeWidth="1"
            strokeDasharray="4 6"
            opacity="0.65"
          />
          <circle
            cx="480"
            cy="220"
            r="146"
            fill="none"
            stroke="var(--border-subtle)"
            strokeWidth="1"
            opacity="0.45"
          />

          {/* 5 Clockwise Orbital Connectors */}
          {ORBITAL_EDGES.map((edge) => {
            const isConnected =
              hoveredId != null && (edge.from === hoveredId || edge.to === hoveredId);
            const opacity = hoveredId == null ? 0.62 : isConnected ? 1 : 0.24;

            return (
              <path
                key={`${edge.from}-${edge.to}`}
                d={edge.d}
                fill="none"
                stroke={isConnected ? `url(#${flowGradId})` : "var(--border-strong)"}
                strokeWidth={isConnected ? 2.8 : 1.75}
                opacity={opacity}
                markerEnd={`url(#${arrowId})`}
              />
            );
          })}

          {/* Highlighted Closed-Loop Feedback Arc (Failure Slice Regression Loop) */}
          <path
            d="M 670 335 C 580 265, 580 165, 520 96"
            fill="none"
            stroke={`url(#${feedbackGradId})`}
            strokeWidth="2.5"
            opacity={hoveredId == null || hoveredId === "diagnose" || hoveredId === "curate" ? 0.45 : 0.2}
          />
          <path
            d="M 670 335 C 580 265, 580 165, 520 96"
            fill="none"
            stroke="#10B981"
            strokeWidth="2.5"
            strokeDasharray="8 10"
            className="eval-loop-flow-arc"
            opacity={hoveredId == null || hoveredId === "diagnose" || hoveredId === "curate" ? 0.92 : 0.28}
            markerEnd={`url(#${feedbackArrowId})`}
          />
        </svg>

        {/* Failure Slice Regression Loop Callout Pill */}
        <div
          className="pointer-events-none absolute top-[41%] right-[18%] z-10 flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-[13px] font-medium"
          style={{
            backgroundColor: "var(--bg-elevated)",
            borderColor: "var(--accent-emerald)",
            color: "var(--accent-emerald)",
          }}
        >
          <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Failure Slice Regression Loop</span>
        </div>

        {/* 5 Positioned Orbital Stage Nodes */}
        {stages.map((stage) => {
          const isActive = hoveredId === stage.id;
          const toneColor = TONE_COLOR[stage.tone];
          const toneSoft = TONE_SOFT[stage.tone];

          return (
            <div
              key={stage.id}
              className="absolute z-20 -translate-x-1/2 -translate-y-1/2"
              style={stage.posStyle}
            >
              <div
                className="card-luminous telemetry-transition flex w-[214px] flex-col gap-1.5 p-3"
                style={{
                  borderColor: isActive ? toneColor : "var(--border-subtle)",
                  transform: isActive ? "translateY(-2px)" : "translateY(0)",
                }}
              >
                <button
                  type="button"
                  onClick={() => onNavigate(stage.route)}
                  onMouseEnter={() => {
                    setHoveredId(stage.id);
                    preloadRoute(stage.route);
                  }}
                  onMouseLeave={() => setHoveredId(null)}
                  onFocus={() => {
                    setHoveredId(stage.id);
                    preloadRoute(stage.route);
                  }}
                  onBlur={() => setHoveredId(null)}
                  className="flex w-full cursor-pointer items-center gap-2.5 text-left focus:outline-none"
                >
                  <MiniStatusRing
                    percent={stage.ringPercent}
                    tone={stage.tone}
                    pulse={stage.id === "run" && metrics.activeRunsCount > 0}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5">
                      <span
                        className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-md text-[13px]"
                        style={{ backgroundColor: toneSoft, color: toneColor }}
                        aria-hidden="true"
                      >
                        {stage.icon}
                      </span>
                      <span
                        className="truncate text-[14px] font-semibold"
                        style={{ color: "var(--text-primary)" }}
                      >
                        {stage.label}
                      </span>
                    </div>
                    <p
                      className="font-mono-num mt-0.5 truncate text-[13px]"
                      style={{ color: toneColor }}
                    >
                      {stage.statText}
                    </p>
                  </div>
                </button>

                {stage.id === "curate" && (
                  <div
                    className="flex items-center justify-between border-t pt-1.5 text-[13px]"
                    style={{ borderColor: "var(--border-subtle)" }}
                  >
                    <span style={{ color: "var(--text-muted)" }}>BYOP Suite</span>
                    <button
                      type="button"
                      onClick={() => onNavigate("/papers")}
                      onMouseEnter={() => {
                        setHoveredId("curate");
                        preloadRoute("/papers");
                      }}
                      onMouseLeave={() => setHoveredId(null)}
                      onFocus={() => {
                        setHoveredId("curate");
                        preloadRoute("/papers");
                      }}
                      onBlur={() => setHoveredId(null)}
                      className="telemetry-transition inline-flex cursor-pointer items-center gap-1 rounded px-2 py-0.5 text-[13px] font-semibold hover:opacity-90"
                      style={{
                        backgroundColor: "var(--accent-cyan-soft)",
                        color: "var(--accent-cyan)",
                      }}
                    >
                      <BookOpen className="h-3.5 w-3.5" aria-hidden="true" />
                      Papers
                    </button>
                  </div>
                )}
              </div>
            </div>
          );
        })}

        {/* Interactive Center Hub */}
        <div
          className="card-luminous telemetry-transition absolute top-[52%] left-1/2 z-20 flex w-[256px] -translate-x-1/2 -translate-y-1/2 flex-col items-center p-4 text-center"
          style={{
            borderColor: activeStage ? TONE_COLOR[activeStage.tone] : "var(--accent-cyan)",
          }}
        >
          {activeStage ? (
            <>
              <span
                className="font-mono-num text-[13px] font-semibold"
                style={{ color: TONE_COLOR[activeStage.tone] }}
              >
                Stage {activeStage.step} of 5
              </span>
              <h2
                className="mt-1 text-[16px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                {activeStage.label}
              </h2>
              <p
                className="mt-1 line-clamp-3 text-[13px]"
                style={{ color: "var(--text-secondary)" }}
              >
                {activeStage.detailText}
              </p>
              <span
                className="mt-2.5 inline-flex items-center gap-1 text-[13px] font-semibold"
                style={{ color: TONE_COLOR[activeStage.tone] }}
              >
                Click node: {activeStage.actionLabel}
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </span>
            </>
          ) : (
            <button
              type="button"
              onClick={() => onNavigate("/run?mode=quick")}
              onMouseEnter={() => preloadRoute("/run")}
              onFocus={() => preloadRoute("/run")}
              className="flex w-full cursor-pointer flex-col items-center text-center focus:outline-none"
              aria-label="Launch Quick Compare from evaluation loop center hub"
            >
              <BrandLogo size={34} showWordmark={false} />
              <h2
                className="mt-2 text-[16px] font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                Closed-Loop Eval
              </h2>
              <p
                className="font-mono-num mt-1 text-[13px]"
                style={{ color: "var(--text-secondary)" }}
              >
                {metrics.recentRunsCount} runs (7d) · {metrics.runGroupsCount} groups
              </p>
              <span
                className="telemetry-transition mt-3 inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-semibold hover:opacity-90"
                style={{
                  backgroundColor: "var(--accent-cyan)",
                  color: "var(--text-inverse)",
                }}
              >
                <Play className="h-3.5 w-3.5" aria-hidden="true" />
                Quick Compare
              </span>
            </button>
          )}
        </div>
      </div>

      {/* Responsive Compact Fallback (< 1024px) */}
      <div className="space-y-3 lg:hidden">
        <div className="card-luminous flex flex-wrap items-center justify-between gap-3 p-4">
          <div className="flex items-center gap-3">
            <BrandLogo size={34} showWordmark={false} />
            <div>
              <h2 className="text-[16px] font-semibold" style={{ color: "var(--text-primary)" }}>
                Closed-Loop Eval
              </h2>
              <p className="font-mono-num text-[13px]" style={{ color: "var(--text-secondary)" }}>
                {metrics.recentRunsCount} runs (7d) · {metrics.runGroupsCount} groups
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("/run?mode=quick")}
            className="telemetry-transition inline-flex cursor-pointer items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-semibold"
            style={{ backgroundColor: "var(--accent-cyan)", color: "var(--text-inverse)" }}
          >
            <Play className="h-3.5 w-3.5" aria-hidden="true" />
            Quick Compare
          </button>
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          {stages.map((stage) => {
            const toneColor = TONE_COLOR[stage.tone];
            return (
              <div key={stage.id} className="card-luminous flex items-center justify-between gap-3 p-3.5">
                <button
                  type="button"
                  onClick={() => onNavigate(stage.route)}
                  className="flex min-w-0 flex-1 cursor-pointer items-center gap-2.5 text-left"
                >
                  <MiniStatusRing
                    percent={stage.ringPercent}
                    tone={stage.tone}
                    pulse={stage.id === "run" && metrics.activeRunsCount > 0}
                  />
                  <div className="min-w-0">
                    <div className="truncate text-[14px] font-semibold" style={{ color: "var(--text-primary)" }}>
                      {stage.step}. {stage.label}
                    </div>
                    <div className="font-mono-num truncate text-[13px]" style={{ color: toneColor }}>
                      {stage.statText}
                    </div>
                  </div>
                </button>
                {stage.id === "curate" && (
                  <button
                    type="button"
                    onClick={() => onNavigate("/papers")}
                    className="shrink-0 cursor-pointer rounded px-2.5 py-1 text-[13px] font-semibold"
                    style={{
                      backgroundColor: "var(--accent-cyan-soft)",
                      color: "var(--accent-cyan)",
                    }}
                  >
                    Papers
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
