import { useId } from "react";

export interface BrandLogoProps {
  size?: number;
  showWordmark?: boolean;
  wordmarkSize?: "sm" | "md" | "lg";
  className?: string;
}

const WORDMARK_SIZE_CLASS: Record<NonNullable<BrandLogoProps["wordmarkSize"]>, string> = {
  sm: "text-[15px]",
  md: "text-[17px]",
  lg: "text-[22px]",
};

export function BrandLogo({
  size = 32,
  showWordmark = true,
  wordmarkSize = "md",
  className = "",
}: BrandLogoProps) {
  const rawId = useId();
  const uid = rawId.replace(/:/g, "");

  const tileGradId = `es-tile-${uid}`;
  const rimGradId = `es-rim-${uid}`;
  const cyanGradId = `es-cyan-${uid}`;
  const tealGradId = `es-teal-${uid}`;
  const reticleGlowId = `es-glow-${uid}`;
  const shadowFilterId = `es-shadow-${uid}`;

  return (
    <span className={`inline-flex items-center gap-2.5 select-none ${className}`}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 120 120"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className="shrink-0"
        aria-hidden={showWordmark ? true : undefined}
        role={showWordmark ? undefined : "img"}
        aria-label={showWordmark ? undefined : "Evaluation Studio"}
      >
        <defs>
          <linearGradient id={tileGradId} x1="12" y1="8" x2="108" y2="112" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#E2F4FA" stopOpacity="0.34" />
            <stop offset="48%" stopColor="#94A3B8" stopOpacity="0.14" />
            <stop offset="100%" stopColor="#0F766E" stopOpacity="0.22" />
          </linearGradient>

          <linearGradient id={rimGradId} x1="10" y1="10" x2="110" y2="110" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.88" />
            <stop offset="45%" stopColor="#E0F2FE" stopOpacity="0.32" />
            <stop offset="100%" stopColor="#FFFFFF" stopOpacity="0.58" />
          </linearGradient>

          <linearGradient id={cyanGradId} x1="20" y1="22" x2="100" y2="98" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#38BDF8" />
            <stop offset="50%" stopColor="#06B6D4" />
            <stop offset="100%" stopColor="#0E7490" />
          </linearGradient>

          <linearGradient id={tealGradId} x1="98" y1="22" x2="22" y2="98" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#10B981" />
            <stop offset="52%" stopColor="#14B8A6" />
            <stop offset="100%" stopColor="#0F766E" />
          </linearGradient>

          <radialGradient id={reticleGlowId} cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#A5F3FC" stopOpacity="0.95" />
            <stop offset="45%" stopColor="#06B6D4" stopOpacity="0.45" />
            <stop offset="100%" stopColor="#10B981" stopOpacity="0" />
          </radialGradient>

          <filter id={shadowFilterId} x="-15%" y="-15%" width="130%" height="130%">
            <feDropShadow dx="0" dy="2" stdDeviation="2.5" floodColor="#020617" floodOpacity="0.32" />
          </filter>
        </defs>

        {/* Outer frosted squircle glass tile */}
        <rect
          x="6"
          y="6"
          width="108"
          height="108"
          rx="26"
          fill={`url(#${tileGradId})`}
          stroke="rgba(255, 255, 255, 0.42)"
          strokeWidth="1.6"
        />

        {/* Inner white specular highlight rim */}
        <rect
          x="9.5"
          y="9.5"
          width="101"
          height="101"
          rx="22.5"
          fill="none"
          stroke={`url(#${rimGradId})`}
          strokeWidth="1.5"
        />

        {/* Top-left glass specular sheen */}
        <path
          d="M 28 14 H 92 C 99 14 104 18 106 24 C 90 19 64 18 28 19 C 20 19 16 23 14 30 C 14 20 19 14 28 14 Z"
          fill="rgba(255, 255, 255, 0.28)"
        />

        {/* Interlocking continuous evaluation loops */}
        <g filter={`url(#${shadowFilterId})`}>
          {/* Surgical Cyan loop (+45 deg diagonal capsule) */}
          <g transform="rotate(45 60 60)">
            <rect
              x="16"
              y="39"
              width="88"
              height="42"
              rx="21"
              fill="none"
              stroke={`url(#${cyanGradId})`}
              strokeWidth="10.5"
            />
            <rect
              x="16"
              y="39"
              width="88"
              height="42"
              rx="21"
              fill="none"
              stroke="rgba(255, 255, 255, 0.42)"
              strokeWidth="2.1"
              strokeDasharray="36 180"
              strokeDashoffset="-8"
            />
          </g>

          {/* Ocean Teal / Clinical Emerald loop (-45 deg diagonal capsule) */}
          <g transform="rotate(-45 60 60)">
            <rect
              x="16"
              y="39"
              width="88"
              height="42"
              rx="21"
              fill="none"
              stroke={`url(#${tealGradId})`}
              strokeWidth="10.5"
            />
            <rect
              x="16"
              y="39"
              width="88"
              height="42"
              rx="21"
              fill="none"
              stroke="rgba(255, 255, 255, 0.38)"
              strokeWidth="2.1"
              strokeDasharray="36 180"
              strokeDashoffset="-12"
            />
          </g>

          {/* Braided over-pass segments so Cyan visibly weaves over Teal at opposite crossings */}
          <g transform="rotate(45 60 60)">
            <path
              d="M 46 39 H 74"
              stroke="#020617"
              strokeOpacity="0.22"
              strokeWidth="13.5"
              strokeLinecap="round"
            />
            <path
              d="M 46 39 H 74"
              stroke={`url(#${cyanGradId})`}
              strokeWidth="10.5"
              strokeLinecap="round"
            />
            <path
              d="M 48 37.2 H 72"
              stroke="rgba(255, 255, 255, 0.55)"
              strokeWidth="1.9"
              strokeLinecap="round"
            />
            <path
              d="M 46 81 H 74"
              stroke="#020617"
              strokeOpacity="0.22"
              strokeWidth="13.5"
              strokeLinecap="round"
            />
            <path
              d="M 46 81 H 74"
              stroke={`url(#${cyanGradId})`}
              strokeWidth="10.5"
              strokeLinecap="round"
            />
            <path
              d="M 48 79.2 H 72"
              stroke="rgba(255, 255, 255, 0.5)"
              strokeWidth="1.9"
              strokeLinecap="round"
            />
          </g>
        </g>

        {/* Central Precision Target Aperture / Reticle */}
        <circle cx="60" cy="60" r="17" fill={`url(#${reticleGlowId})`} />
        <circle
          cx="60"
          cy="60"
          r="15.5"
          fill="rgba(7, 11, 17, 0.34)"
          stroke="rgba(255, 255, 255, 0.8)"
          strokeWidth="1.5"
        />
        <circle
          cx="60"
          cy="60"
          r="10"
          fill="none"
          stroke="#06B6D4"
          strokeOpacity="0.85"
          strokeWidth="1.4"
        />
        <path
          d="M 60 40.5 V 47.5 M 60 72.5 V 79.5 M 40.5 60 H 47.5 M 72.5 60 H 79.5"
          stroke="rgba(255, 255, 255, 0.9)"
          strokeWidth="1.8"
          strokeLinecap="round"
        />
        <circle cx="60" cy="60" r="4.5" fill="#10B981" fillOpacity="0.85" />
        <circle cx="60" cy="60" r="2.3" fill="#ECFEFF" />
      </svg>

      {showWordmark && (
        <span
          className={`font-bold tracking-[-0.025em] whitespace-nowrap ${WORDMARK_SIZE_CLASS[wordmarkSize]}`}
          style={{ color: "var(--text-primary)" }}
        >
          Evaluation Studio
        </span>
      )}
    </span>
  );
}
