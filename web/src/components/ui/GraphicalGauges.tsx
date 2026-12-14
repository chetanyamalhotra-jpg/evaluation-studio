import { useId } from "react";

export type GaugeTone = "cyan" | "emerald" | "amber" | "rose";

const TONE_HEX: Record<GaugeTone, { start: string; end: string; cssVar: string }> = {
  cyan: { start: "#38BDF8", end: "#06B6D4", cssVar: "var(--accent-cyan)" },
  emerald: { start: "#34D399", end: "#10B981", cssVar: "var(--accent-emerald)" },
  amber: { start: "#FBBF24", end: "#F59E0B", cssVar: "var(--accent-amber)" },
  rose: { start: "#FB7185", end: "#F43F5E", cssVar: "var(--accent-rose)" },
};

export interface RadialGaugeProps {
  value: number;
  max?: number;
  label: string;
  sublabel?: string;
  displayValue?: string;
  tone?: GaugeTone;
  size?: number;
  strokeWidth?: number;
  className?: string;
}

export function RadialGauge({
  value,
  max = 100,
  label,
  sublabel,
  displayValue,
  tone = "cyan",
  size = 78,
  strokeWidth = 7,
  className = "",
}: RadialGaugeProps) {
  const rawId = useId();
  const uid = rawId.replace(/:/g, "");
  const gradId = `es-rg-${uid}`;

  const safeMax = max > 0 ? max : 100;
  const clamped = Number.isFinite(value) ? Math.max(0, Math.min(safeMax, value)) : 0;
  const pct = clamped / safeMax;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const dashOffset = circumference * (1 - pct);
  const formatted = displayValue ?? `${Math.round(pct * 100)}%`;
  const palette = TONE_HEX[tone];

  return (
    <div
      className={`inline-flex items-center gap-3 ${className}`}
      role="img"
      aria-label={`${label}: ${formatted}`}
    >
      <div className="relative shrink-0" style={{ width: size, height: size }}>
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true">
          <defs>
            <linearGradient id={gradId} x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor={palette.start} />
              <stop offset="100%" stopColor={palette.end} />
            </linearGradient>
          </defs>
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke="var(--border-subtle)"
            strokeWidth={strokeWidth}
          />
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            fill="none"
            stroke={`url(#${gradId})`}
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            transform={`rotate(-90 ${size / 2} ${size / 2})`}
            style={{
              transition: "stroke-dashoffset 450ms var(--ease-spring)",
            }}
          />
        </svg>
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
          <span
            className="font-mono-num text-[14px] font-semibold"
            style={{ color: "var(--text-primary)" }}
          >
            {formatted}
          </span>
        </div>
      </div>

      {(label || sublabel) && (
        <div className="min-w-0">
          <div className="truncate text-[13px] font-medium" style={{ color: "var(--text-secondary)" }}>
            {label}
          </div>
          {sublabel && (
            <div className="font-mono-num truncate text-[13px]" style={{ color: "var(--text-muted)" }}>
              {sublabel}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export interface MiniSparklineProps {
  values: number[];
  label?: string;
  tone?: GaugeTone;
  width?: number;
  height?: number;
  className?: string;
}

export function MiniSparkline({
  values,
  label = "Score trend",
  tone = "cyan",
  width = 120,
  height = 34,
  className = "",
}: MiniSparklineProps) {
  const rawId = useId();
  const uid = rawId.replace(/:/g, "");
  const areaGradId = `es-sp-${uid}`;
  const palette = TONE_HEX[tone];

  const clean = values.filter((v) => Number.isFinite(v));
  const padX = 4;
  const padY = 4;
  const innerW = Math.max(1, width - padX * 2);
  const innerH = Math.max(1, height - padY * 2);

  if (clean.length === 0) {
    return (
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`${label}: no data`}
        className={className}
      >
        <line
          x1={padX}
          y1={height / 2}
          x2={width - padX}
          y2={height / 2}
          stroke="var(--border-subtle)"
          strokeWidth="1.5"
          strokeDasharray="3 3"
        />
      </svg>
    );
  }

  const minVal = Math.min(...clean);
  const maxVal = Math.max(...clean);
  const span = maxVal - minVal;

  const points =
    clean.length === 1
      ? [
          { x: padX, y: padY + innerH / 2 },
          { x: width - padX, y: padY + innerH / 2 },
        ]
      : clean.map((v, idx) => {
          const x = padX + (idx / (clean.length - 1)) * innerW;
          const norm = span > 1e-9 ? (v - minVal) / span : 0.5;
          const y = padY + innerH - norm * innerH;
          return { x, y };
        });

  const linePath = points
    .map((pt, i) => `${i === 0 ? "M" : "L"} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`)
    .join(" ");

  const firstPt = points[0]!;
  const lastPt = points[points.length - 1]!;
  const areaPath = `${linePath} L ${lastPt.x.toFixed(1)} ${(height - padY).toFixed(1)} L ${firstPt.x.toFixed(1)} ${(height - padY).toFixed(1)} Z`;

  return (
    <svg
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`${label}: ${clean.length} point(s)`}
      className={className}
    >
      <defs>
        <linearGradient id={areaGradId} x1="0%" y1="0%" x2="0%" y2="100%">
          <stop offset="0%" stopColor={palette.end} stopOpacity="0.34" />
          <stop offset="100%" stopColor={palette.end} stopOpacity="0.02" />
        </linearGradient>
      </defs>
      <path d={areaPath} fill={`url(#${areaGradId})`} />
      <path
        d={linePath}
        fill="none"
        stroke={palette.end}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx={lastPt.x} cy={lastPt.y} r="3" fill={palette.start} />
    </svg>
  );
}

export interface VisualMetricSegment {
  key: string;
  label: string;
  value: number;
  tone: GaugeTone | "muted";
}

export interface VisualMetricBarProps {
  segments: VisualMetricSegment[];
  label?: string;
  height?: number;
  showLegend?: boolean;
  className?: string;
}

const SEG_COLOR: Record<VisualMetricSegment["tone"], string> = {
  cyan: "var(--accent-cyan)",
  emerald: "var(--accent-emerald)",
  amber: "var(--accent-amber)",
  rose: "var(--accent-rose)",
  muted: "var(--border-strong)",
};

export function VisualMetricBar({
  segments,
  label = "Distribution",
  height = 8,
  showLegend = true,
  className = "",
}: VisualMetricBarProps) {
  const total = segments.reduce((acc, s) => acc + Math.max(0, s.value), 0);
  const summary = segments.map((s) => `${s.label} ${s.value}`).join(", ");

  return (
    <div className={`space-y-1.5 ${className}`}>
      <div
        role="img"
        aria-label={`${label}: ${summary || "empty"}`}
        className="flex w-full overflow-hidden rounded-full"
        style={{ height, backgroundColor: "var(--bg-elevated)" }}
      >
        {total > 0 &&
          segments.map((seg) => {
            const val = Math.max(0, seg.value);
            if (val === 0) return null;
            const widthPct = (val / total) * 100;
            return (
              <div
                key={seg.key}
                style={{
                  width: `${widthPct}%`,
                  backgroundColor: SEG_COLOR[seg.tone],
                }}
              />
            );
          })}
      </div>

      {showLegend && (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px]">
          {segments.map((seg) => (
            <span
              key={seg.key}
              className="inline-flex items-center gap-1.5"
              style={{ color: "var(--text-secondary)" }}
            >
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: SEG_COLOR[seg.tone] }}
                aria-hidden="true"
              />
              <span>{seg.label}</span>
              <span className="font-mono-num" style={{ color: "var(--text-primary)" }}>
                {seg.value}
              </span>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
