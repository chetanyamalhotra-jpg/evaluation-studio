import { ChevronRight, RotateCw } from "lucide-react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import { preloadRoute } from "../../utils/routePreload";

const CYCLE_ORDER = ["/settings", "/tests", "/run", "/receipts", "/compare"] as const;

function resolveNextStageRoute(pathname: string): string {
  if (pathname.startsWith("/settings")) return "/tests";
  if (pathname.startsWith("/tests") || pathname.startsWith("/papers")) return "/run";
  if (pathname.startsWith("/run")) return "/receipts";
  if (pathname.startsWith("/receipts")) return "/compare";
  return "/settings";
}

function isStageActive(pathname: string, routes: readonly string[]): boolean {
  return routes.some((r) => (r === "/" ? pathname === "/" : pathname.startsWith(r)));
}

export function LoopNavBar() {
  const location = useLocation();
  const navigate = useNavigate();
  const pathname = location.pathname;
  const nextRoute = resolveNextStageRoute(pathname);

  const linkClass =
    "telemetry-transition inline-flex h-8 shrink-0 items-center rounded-full px-2.5 text-[13px] font-medium whitespace-nowrap";

  return (
    <nav
      className="flex min-w-0 items-center gap-1.5 overflow-x-auto"
      aria-label="Primary navigation"
    >
      <NavLink
        to="/"
        end
        onMouseEnter={() => preloadRoute("/")}
        onFocus={() => preloadRoute("/")}
        className="telemetry-transition relative flex h-14 shrink-0 items-center px-2 text-[14px] whitespace-nowrap"
        style={({ isActive }) => ({
          color: isActive ? "var(--text-primary)" : "var(--text-secondary)",
          fontWeight: isActive ? 600 : 500,
        })}
      >
        {({ isActive }) => (
          <>
            <span>Home</span>
            {isActive && (
              <span
                className="absolute inset-x-1.5 bottom-0 h-[2px]"
                style={{ backgroundColor: "var(--accent-cyan)" }}
              />
            )}
          </>
        )}
      </NavLink>

      <div
        className="flex shrink-0 items-center gap-0.5 rounded-full border px-1 py-0.5"
        style={{
          backgroundColor: "var(--bg-elevated)",
          borderColor: "var(--border-subtle)",
        }}
      >
        <NavLink
          to="/settings"
          onMouseEnter={() => preloadRoute("/settings")}
          onFocus={() => preloadRoute("/settings")}
          className={linkClass}
          style={({ isActive }) => ({
            backgroundColor: isActive ? "var(--accent-cyan-soft)" : "transparent",
            color: isActive ? "var(--accent-cyan)" : "var(--text-secondary)",
            fontWeight: isActive ? 600 : 500,
          })}
        >
          Connect
        </NavLink>

        <ChevronRight
          className="h-3.5 w-3.5 shrink-0"
          aria-hidden="true"
          style={{
            color: isStageActive(pathname, ["/settings", "/tests", "/papers"])
              ? "var(--accent-cyan)"
              : "var(--text-muted)",
          }}
        />

        <div className="flex shrink-0 items-center gap-0.5">
          <NavLink
            to="/tests"
            onMouseEnter={() => preloadRoute("/tests")}
            onFocus={() => preloadRoute("/tests")}
            className={linkClass}
            style={({ isActive }) => ({
              backgroundColor: isActive ? "var(--accent-cyan-soft)" : "transparent",
              color: isActive ? "var(--accent-cyan)" : "var(--text-secondary)",
              fontWeight: isActive ? 600 : 500,
            })}
          >
            Tests
          </NavLink>
          <span className="text-[13px]" style={{ color: "var(--text-muted)" }} aria-hidden="true">
            /
          </span>
          <NavLink
            to="/papers"
            onMouseEnter={() => preloadRoute("/papers")}
            onFocus={() => preloadRoute("/papers")}
            className={linkClass}
            style={({ isActive }) => ({
              backgroundColor: isActive ? "var(--accent-cyan-soft)" : "transparent",
              color: isActive ? "var(--accent-cyan)" : "var(--text-secondary)",
              fontWeight: isActive ? 600 : 500,
            })}
          >
            Papers
          </NavLink>
        </div>

        <ChevronRight
          className="h-3.5 w-3.5 shrink-0"
          aria-hidden="true"
          style={{
            color: isStageActive(pathname, ["/tests", "/papers", "/run"])
              ? "var(--accent-cyan)"
              : "var(--text-muted)",
          }}
        />

        <NavLink
          to="/run"
          onMouseEnter={() => preloadRoute("/run")}
          onFocus={() => preloadRoute("/run")}
          className={linkClass}
          style={({ isActive }) => ({
            backgroundColor: isActive ? "var(--accent-cyan-soft)" : "transparent",
            color: isActive ? "var(--accent-cyan)" : "var(--text-secondary)",
            fontWeight: isActive ? 600 : 500,
          })}
        >
          Run
        </NavLink>

        <ChevronRight
          className="h-3.5 w-3.5 shrink-0"
          aria-hidden="true"
          style={{
            color: isStageActive(pathname, ["/run", "/receipts"])
              ? "var(--accent-cyan)"
              : "var(--text-muted)",
          }}
        />

        <NavLink
          to="/receipts"
          onMouseEnter={() => preloadRoute("/receipts")}
          onFocus={() => preloadRoute("/receipts")}
          className={linkClass}
          style={({ isActive }) => ({
            backgroundColor: isActive ? "var(--accent-cyan-soft)" : "transparent",
            color: isActive ? "var(--accent-cyan)" : "var(--text-secondary)",
            fontWeight: isActive ? 600 : 500,
          })}
        >
          Diagnose
        </NavLink>

        <ChevronRight
          className="h-3.5 w-3.5 shrink-0"
          aria-hidden="true"
          style={{
            color: isStageActive(pathname, ["/receipts", "/compare"])
              ? "var(--accent-cyan)"
              : "var(--text-muted)",
          }}
        />

        <NavLink
          to="/compare"
          onMouseEnter={() => preloadRoute("/compare")}
          onFocus={() => preloadRoute("/compare")}
          className={linkClass}
          style={({ isActive }) => ({
            backgroundColor: isActive ? "var(--accent-cyan-soft)" : "transparent",
            color: isActive ? "var(--accent-cyan)" : "var(--text-secondary)",
            fontWeight: isActive ? 600 : 500,
          })}
        >
          Compare
        </NavLink>

        <button
          type="button"
          onClick={() => navigate(nextRoute)}
          onMouseEnter={() => preloadRoute(nextRoute)}
          onFocus={() => preloadRoute(nextRoute)}
          aria-label="Advance to next stage in evaluation loop"
          title={`Next loop stage (${CYCLE_ORDER.includes(nextRoute as (typeof CYCLE_ORDER)[number]) ? nextRoute : "/settings"})`}
          className="telemetry-transition ml-0.5 flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-full border hover:opacity-90"
          style={{
            borderColor: "var(--border-subtle)",
            backgroundColor: "var(--bg-surface)",
            color: "var(--accent-cyan)",
          }}
        >
          <RotateCw className="h-3.5 w-3.5" />
        </button>
      </div>
    </nav>
  );
}
