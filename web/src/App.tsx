import { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { LoadingSkeleton } from "./components/common";
import { StudioLayout } from "./components/layout/StudioLayout";

const CommandCenterPage = lazy(() =>
  import("./pages/CommandCenterPage").then((m) => ({ default: m.CommandCenterPage }))
);
const CompareLabPage = lazy(() =>
  import("./pages/CompareLabPage").then((m) => ({ default: m.CompareLabPage }))
);
const PaperStudioPage = lazy(() =>
  import("./pages/PaperStudioPage").then((m) => ({ default: m.PaperStudioPage }))
);
const ReceiptVaultPage = lazy(() =>
  import("./pages/ReceiptVaultPage").then((m) => ({ default: m.ReceiptVaultPage }))
);
const RunLauncherPage = lazy(() =>
  import("./pages/RunLauncherPage").then((m) => ({ default: m.RunLauncherPage }))
);
const SettingsPage = lazy(() =>
  import("./pages/SettingsPage").then((m) => ({ default: m.SettingsPage }))
);
const TestWorkbenchPage = lazy(() =>
  import("./pages/TestWorkbenchPage").then((m) => ({ default: m.TestWorkbenchPage }))
);

export function App() {
  return (
    <BrowserRouter>
      <StudioLayout>
        <Suspense
          fallback={
            <div className="p-6">
              <LoadingSkeleton lines={8} />
            </div>
          }
        >
          <Routes>
            <Route path="/" element={<CommandCenterPage />} />
            <Route path="/compare" element={<CompareLabPage />} />
            <Route path="/run" element={<RunLauncherPage />} />
            <Route path="/papers" element={<PaperStudioPage />} />
            <Route path="/tests" element={<TestWorkbenchPage />} />
            <Route path="/receipts" element={<ReceiptVaultPage />} />
            <Route path="/settings" element={<SettingsPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </StudioLayout>
    </BrowserRouter>
  );
}

export default App;
