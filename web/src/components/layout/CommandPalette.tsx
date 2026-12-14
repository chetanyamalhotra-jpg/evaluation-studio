import { CornerDownLeft, Search, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../../api/client";
import { useTheme } from "../../context/ThemeContext";
import { preloadRoute } from "../../utils/routePreload";

export interface PaletteItem {
  id: string;
  label: string;
  hint: string;
  category: string;
  action: () => void;
  preloadPath?: string;
}

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
}

export function CommandPalette({ open, onClose }: CommandPaletteProps) {
  const navigate = useNavigate();
  const { setTheme, setSurfaceMode } = useTheme();
  const [query, setQuery] = useState("");
  const [activeIdx, setActiveIdx] = useState(0);
  const [receiptItems, setReceiptItems] = useState<PaletteItem[]>([]);
  const [taskItems, setTaskItems] = useState<PaletteItem[]>([]);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setActiveIdx(0);
    setTimeout(() => inputRef.current?.focus(), 10);

    const controller = new AbortController();
    api
      .listReceipts(controller.signal)
      .then((res) => {
        setReceiptItems(
          res.receipts.slice(0, 8).map((r) => ({
            id: `receipt:${r.dir_name}`,
            label: `${r.task_name} (${r.model_id})`,
            hint: r.dir_name,
            category: "Receipt",
            preloadPath: "/receipts",
            action: () => navigate(`/receipts?receipt=${encodeURIComponent(r.dir_name)}`),
          }))
        );
      })
      .catch(() => {});

    api
      .listTasks(controller.signal)
      .then((res) => {
        setTaskItems(
          res.tasks.slice(0, 8).map((t) => ({
            id: `task:${t.path}`,
            label: t.name,
            hint: t.path,
            category: "Task",
            preloadPath: "/tests",
            action: () => navigate(`/tests?task=${encodeURIComponent(t.path)}`),
          }))
        );
      })
      .catch(() => {});

    return () => controller.abort();
  }, [open, navigate]);

  const staticItems: PaletteItem[] = useMemo(
    () => [
      {
        id: "nav:home",
        label: "Workspace Home",
        hint: "/",
        category: "Navigate",
        preloadPath: "/",
        action: () => navigate("/"),
      },
      {
        id: "nav:tests",
        label: "Tests & Dataset Health",
        hint: "/tests",
        category: "Navigate",
        preloadPath: "/tests",
        action: () => navigate("/tests"),
      },
      {
        id: "nav:papers",
        label: "BYOP Paper Studio",
        hint: "/papers",
        category: "Navigate",
        preloadPath: "/papers",
        action: () => navigate("/papers"),
      },
      {
        id: "nav:run",
        label: "Run Launcher & Quick Compare",
        hint: "/run",
        category: "Navigate",
        preloadPath: "/run",
        action: () => navigate("/run"),
      },
      {
        id: "nav:receipts",
        label: "Receipt Diagnose & Clinician Review",
        hint: "/receipts",
        category: "Navigate",
        preloadPath: "/receipts",
        action: () => navigate("/receipts"),
      },
      {
        id: "nav:compare",
        label: "Compare Lab & CI Gate",
        hint: "/compare",
        category: "Navigate",
        preloadPath: "/compare",
        action: () => navigate("/compare"),
      },
      {
        id: "nav:settings",
        label: "BYOK Keys & Local Discovery",
        hint: "/settings",
        category: "Navigate",
        preloadPath: "/settings",
        action: () => navigate("/settings"),
      },
      {
        id: "act:quick-compare",
        label: "New Quick Compare",
        hint: "Compare 2-3 models ad-hoc",
        category: "Action",
        preloadPath: "/run",
        action: () => navigate("/run?tab=quick-compare"),
      },
      {
        id: "act:import-paper",
        label: "Import Paper by ID (arXiv / PMID / PMCID)",
        hint: "BYOP Mode B",
        category: "Action",
        preloadPath: "/papers",
        action: () => navigate("/papers"),
      },
      {
        id: "act:scan-local",
        label: "Scan Local Models (Ollama / LM Studio)",
        hint: "Zero-cost local endpoints",
        category: "Action",
        preloadPath: "/settings",
        action: () => navigate("/settings"),
      },
      {
        id: "act:toggle-theme",
        label: "Toggle Dark / Light Theme",
        hint: "Appearance",
        category: "Action",
        action: () => setTheme((prev) => (prev === "dark" ? "light" : "dark")),
      },
      {
        id: "act:toggle-surface",
        label: "Toggle Glass / Matte Surface",
        hint: "Reduced transparency mode",
        category: "Action",
        action: () => setSurfaceMode((prev) => (prev === "glass" ? "matte" : "glass")),
      },
    ],
    [navigate, setTheme, setSurfaceMode]
  );

  const filtered = useMemo(() => {
    const all = [...staticItems, ...receiptItems, ...taskItems];
    const q = query.trim().toLowerCase();
    if (!q) return all.slice(0, 14);
    return all
      .filter(
        (item) =>
          item.label.toLowerCase().includes(q) ||
          item.hint.toLowerCase().includes(q) ||
          item.category.toLowerCase().includes(q)
      )
      .slice(0, 14);
  }, [staticItems, receiptItems, taskItems, query]);

  if (!open) return null;

  const runSelected = (item: PaletteItem | undefined) => {
    if (!item) return;
    item.action();
    onClose();
  };

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
      className="fixed inset-0 z-50 flex items-start justify-center px-4 pt-20"
      style={{ backgroundColor: "rgba(2, 6, 23, 0.45)" }}
      onClick={onClose}
    >
      <div
        className="glass-floating w-full max-w-xl overflow-hidden rounded-md"
        style={{ color: "var(--text-primary)" }}
        onClick={(e) => e.stopPropagation()}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            onClose();
          } else if (e.key === "ArrowDown") {
            e.preventDefault();
            setActiveIdx((prev) => (filtered.length > 0 ? (prev + 1) % filtered.length : 0));
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            setActiveIdx((prev) =>
              filtered.length > 0 ? (prev - 1 + filtered.length) % filtered.length : 0
            );
          } else if (e.key === "Enter") {
            e.preventDefault();
            runSelected(filtered[activeIdx]);
          }
        }}
      >
        <div
          className="flex items-center gap-3 border-b px-4 py-3"
          style={{ borderColor: "var(--border-subtle)" }}
        >
          <Search className="h-4 w-4 shrink-0" style={{ color: "var(--accent-cyan)" }} />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIdx(0);
            }}
            placeholder="Jump to route, receipt, task, or action..."
            className="w-full bg-transparent text-[14px] outline-none"
            style={{ color: "var(--text-primary)" }}
          />
          <button
            type="button"
            onClick={onClose}
            aria-label="Close command palette"
            className="cursor-pointer rounded p-1 hover:opacity-80"
            style={{ color: "var(--text-muted)" }}
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="max-h-80 overflow-y-auto py-1.5">
          {filtered.length === 0 ? (
            <p className="px-4 py-6 text-center text-[13px]" style={{ color: "var(--text-muted)" }}>
              No matching commands or artifacts.
            </p>
          ) : (
            filtered.map((item, idx) => {
              const active = idx === activeIdx;
              return (
                <button
                  key={item.id}
                  type="button"
                  onMouseEnter={() => {
                    setActiveIdx(idx);
                    if (item.preloadPath) preloadRoute(item.preloadPath);
                  }}
                  onClick={() => runSelected(item)}
                  className="flex w-full cursor-pointer items-center justify-between gap-3 px-4 py-2.5 text-left text-[13px]"
                  style={{
                    backgroundColor: active ? "var(--bg-selected)" : "transparent",
                    color: active ? "var(--text-primary)" : "var(--text-secondary)",
                  }}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span
                      className="font-mono-num shrink-0 rounded border px-1.5 py-0.5 text-[13px]"
                      style={{
                        borderColor: "var(--border-subtle)",
                        color: "var(--accent-cyan)",
                      }}
                    >
                      {item.category}
                    </span>
                    <span className="truncate font-medium">{item.label}</span>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <span className="font-mono-num truncate text-[13px]" style={{ color: "var(--text-muted)" }}>
                      {item.hint}
                    </span>
                    {active && <CornerDownLeft className="h-3.5 w-3.5" style={{ color: "var(--accent-cyan)" }} />}
                  </div>
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
