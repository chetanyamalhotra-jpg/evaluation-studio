import { Layers, Moon, Search, Sun } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { api } from "../../api/client";
import { useTheme } from "../../context/ThemeContext";
import type { HealthResponse } from "../../types/evalStudio";
import { preloadRoute } from "../../utils/routePreload";
import { BrandLogo } from "../ui/BrandLogo";
import { CommandPalette } from "./CommandPalette";
import { JobTray } from "./JobTray";
import { LoopNavBar } from "./LoopNavBar";

export interface StudioLayoutProps {
  children: ReactNode;
}

export function StudioLayout({ children }: StudioLayoutProps) {
  const location = useLocation();
  const { theme, setTheme, surfaceMode, setSurfaceMode } = useTheme();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    api
      .getHealth(controller.signal)
      .then(setHealth)
      .catch(() => setHealth(null));
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <div
      className="relative flex min-h-screen w-full flex-col"
      style={{ backgroundColor: "var(--bg-canvas)", color: "var(--text-primary)" }}
    >
      <div className="ambient-canvas" aria-hidden="true" />

      <header
        className="glass-chrome sticky top-0 z-30 border-b"
        style={{ borderColor: "var(--border-subtle)" }}
      >
        <div className="mx-auto flex h-14 max-w-[1360px] items-center justify-between gap-3 px-4 sm:px-6">
          <div className="flex shrink-0 items-center gap-2">
            <NavLink
              to="/"
              onMouseEnter={() => preloadRoute("/")}
              onFocus={() => preloadRoute("/")}
              className="shrink-0"
            >
              <BrandLogo size={30} showWordmark wordmarkSize="md" />
            </NavLink>
            {health && (
              <span
                className="font-mono-num text-ui-sm hidden 2xl:inline"
                style={{ color: "var(--text-muted)" }}
              >
                v{health.version}
              </span>
            )}
          </div>

          <LoopNavBar />

          <div className="flex shrink-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              aria-label="Open command palette"
              className="telemetry-transition hidden h-8 cursor-pointer items-center gap-2 rounded-md border px-2.5 text-[13px] hover:opacity-90 sm:inline-flex"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-secondary)",
              }}
            >
              <Search className="h-3.5 w-3.5" />
              <span className="font-mono-num">Ctrl+K</span>
            </button>

            <span
              className="font-mono-num text-ui-sm hidden items-center gap-2 xl:inline-flex"
              style={{
                color: health ? "var(--accent-emerald)" : "var(--accent-rose)",
              }}
            >
              <span
                className="h-1.5 w-1.5 rounded-sm"
                style={{
                  backgroundColor: health ? "var(--accent-emerald)" : "var(--accent-rose)",
                }}
              />
              {health
                ? health.pdf_available
                  ? "Online / PDF"
                  : "Online / MD"
                : "Offline"}
            </span>

            <button
              type="button"
              onClick={() => setSurfaceMode((prev) => (prev === "glass" ? "matte" : "glass"))}
              className="telemetry-transition flex h-8 cursor-pointer items-center gap-1.5 rounded-md border px-2 text-[13px] hover:opacity-85"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-primary)",
              }}
              aria-label="Toggle glass or matte surface"
              title={`Surface: ${surfaceMode === "glass" ? "Glass" : "Matte"}`}
            >
              <Layers className="h-3.5 w-3.5" style={{ color: "var(--accent-cyan)" }} />
              <span className="hidden xl:inline">{surfaceMode === "glass" ? "Glass" : "Matte"}</span>
            </button>

            <button
              type="button"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              className="telemetry-transition flex h-8 w-8 cursor-pointer items-center justify-center rounded-md border hover:opacity-85"
              style={{
                borderColor: "var(--border-subtle)",
                backgroundColor: "var(--bg-surface)",
                color: "var(--text-primary)",
              }}
              aria-label="Toggle light or dark theme"
              title="Toggle light or dark theme"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      <main
        key={location.pathname}
        className="animate-fade-slide-up relative z-10 mx-auto w-full max-w-[1360px] flex-1 px-4 py-7 sm:px-6"
      >
        {children}
      </main>

      <JobTray />
      <CommandPalette open={paletteOpen} onClose={() => setPaletteOpen(false)} />
    </div>
  );
}
