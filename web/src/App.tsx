import { Suspense, lazy } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { LoadingSkeleton } from "./components/common";
import { StudioLayout } from "./components/layout/StudioLayout";
import { JobTrayProvider } from "./context/JobTrayContext";
import { ThemeProvider } from "./context/ThemeContext";

const WorkspaceHomePage = lazy(() =>
  import("./pages/WorkspaceHomePage").then((m) => ({ default: m.WorkspaceHomePage }))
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
    <ThemeProvider>
      <JobTrayProvider>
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
                <Route path="/" element={<WorkspaceHomePage />} />
                <Route path="/tests" element={<TestWorkbenchPage />} />
                <Route path="/papers" element={<PaperStudioPage />} />
                <Route path="/run" element={<RunLauncherPage />} />
                <Route path="/receipts" element={<ReceiptVaultPage />} />
                <Route path="/compare" element={<CompareLabPage />} />
                <Route path="/settings" element={<SettingsPage />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </Suspense>
          </StudioLayout>
        </BrowserRouter>
      </JobTrayProvider>
    </ThemeProvider>
  );
}

export default App;
