import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

export type ThemeMode = "dark" | "light";
export type SurfaceMode = "glass" | "matte";

interface ThemeContextValue {
  theme: ThemeMode;
  setTheme: (next: ThemeMode | ((prev: ThemeMode) => ThemeMode)) => void;
  surfaceMode: SurfaceMode;
  setSurfaceMode: (next: SurfaceMode | ((prev: SurfaceMode) => SurfaceMode)) => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    if (typeof window === "undefined") return "dark";
    const saved = window.localStorage.getItem("eval-studio-theme");
    return saved === "light" ? "light" : "dark";
  });

  const [surfaceMode, setSurfaceMode] = useState<SurfaceMode>(() => {
    if (typeof window === "undefined") return "glass";
    const saved = window.localStorage.getItem("eval-studio-surface");
    return saved === "matte" ? "matte" : "glass";
  });

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.style.colorScheme = theme;
    window.localStorage.setItem("eval-studio-theme", theme);
  }, [theme]);

  useEffect(() => {
    if (surfaceMode === "matte") {
      document.documentElement.classList.add("surface-solid");
    } else {
      document.documentElement.classList.remove("surface-solid");
    }
    window.localStorage.setItem("eval-studio-surface", surfaceMode);
  }, [surfaceMode]);

  return (
    <ThemeContext.Provider value={{ theme, setTheme, surfaceMode, setSurfaceMode }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used within ThemeProvider.");
  }
  return ctx;
}
