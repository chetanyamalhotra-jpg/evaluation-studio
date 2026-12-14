import { defineConfig, devices } from "@playwright/test";

const pythonCmd =
  process.env.PLAYWRIGHT_PYTHON ??
  (process.platform === "win32"
    ? "..\\.venv\\Scripts\\python.exe"
    : "python3");

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  reporter: "list",
  use: {
    baseURL: "http://127.0.0.1:8499",
    viewport: { width: 1280, height: 800 },
    acceptDownloads: true,
    trace: "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: { ...devices["Desktop Chrome"] },
    },
  ],
  webServer: {
    command: `"${pythonCmd}" ../tests/e2e_web/run_playwright_server.py --port 8499`,
    url: "http://127.0.0.1:8499/api/health",
    reuseExistingServer: !process.env.CI,
    timeout: 30_000,
  },
});
