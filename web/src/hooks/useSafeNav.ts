import { useCallback, useMemo } from "react";
import { useInRouterContext, useLocation, useNavigate } from "react-router-dom";

export function useSafeNavigate(): (to: string) => void {
  const inRouter = useInRouterContext();
  if (inRouter) {
    // eslint-disable-next-line react-hooks/rules-of-hooks
    const nav = useNavigate();
    return nav;
  }
  return (to: string) => {
    if (typeof window !== "undefined") {
      window.history.pushState({}, "", to);
    }
  };
}

export function useSafeQueryParams(): {
  params: URLSearchParams;
  setQueryParams: (updates: Record<string, string | null | undefined>) => void;
} {
  const inRouter = useInRouterContext();
  const searchStr = inRouter
    ? // eslint-disable-next-line react-hooks/rules-of-hooks
      useLocation().search
    : typeof window !== "undefined"
      ? window.location.search
      : "";

  const params = useMemo(() => new URLSearchParams(searchStr), [searchStr]);

  const setQueryParams = useCallback(
    (updates: Record<string, string | null | undefined>) => {
      if (typeof window === "undefined") return;
      const next = new URLSearchParams(window.location.search);
      for (const [k, v] of Object.entries(updates)) {
        if (v === null || v === undefined || v === "") {
          next.delete(k);
        } else {
          next.set(k, v);
        }
      }
      const qs = next.toString();
      const target = `${window.location.pathname}${qs ? `?${qs}` : ""}`;
      window.history.replaceState({}, "", target);
    },
    []
  );

  return { params, setQueryParams };
}
