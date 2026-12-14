const ROUTE_LOADERS: Record<string, () => Promise<unknown>> = {
  "/": () => import("../pages/WorkspaceHomePage"),
  "/tests": () => import("../pages/TestWorkbenchPage"),
  "/papers": () => import("../pages/PaperStudioPage"),
  "/run": () => import("../pages/RunLauncherPage"),
  "/receipts": () => import("../pages/ReceiptVaultPage"),
  "/compare": () => import("../pages/CompareLabPage"),
  "/settings": () => import("../pages/SettingsPage"),
};

export function preloadRoute(path: string): void {
  const clean = path.split("?")[0] ?? "/";
  const loader = ROUTE_LOADERS[clean];
  if (loader) {
    void loader();
  }
}
