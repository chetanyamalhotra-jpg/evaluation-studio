import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(webDir, "..");
const outDir = path.join(repoRoot, "docs", "screenshots");
fs.mkdirSync(outDir, { recursive: true });

const port = 8501;
const baseUrl = `http://127.0.0.1:${port}`;
const pyExe = process.platform === "win32"
  ? path.join(repoRoot, ".venv", "Scripts", "python.exe")
  : path.join(repoRoot, ".venv", "bin", "python");

const serverProc = spawn(
  pyExe,
  [path.join(repoRoot, "tests", "e2e_web", "run_playwright_server.py"), "--port", String(port)],
  { cwd: repoRoot, stdio: "inherit" }
);

async function waitForHealth() {
  for (let i = 0; i < 60; i++) {
    try {
      const res = await fetch(`${baseUrl}/api/health`);
      if (res.ok) return;
    } catch {
      // retry
    }
    await new Promise((r) => setTimeout(r, 250));
  }
  throw new Error("Timed out waiting for Playwright demo server /api/health");
}

async function prepThemeAndWait(page, theme) {
  await page.evaluate((t) => {
    localStorage.setItem("eval-studio-theme", t);
    localStorage.setItem("eval-studio-surface", "glass");
    document.documentElement.dataset.theme = t;
    document.documentElement.style.colorScheme = t;
    document.documentElement.classList.remove("surface-solid");
  }, theme);
  await page.waitForLoadState("networkidle");
  await page.evaluate(() => document.fonts.ready);
  await page.waitForTimeout(450);
}

try {
  await waitForHealth();
  const browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    deviceScaleFactor: 2,
  });
  const page = await context.newPage();

  // Seed clinician reviews on arm_cand via UI so Gwet's AC1 & Rogan-Gladen render live
  await page.goto(`${baseUrl}/receipts?receipt=arm_cand`, { waitUntil: "networkidle" });
  await page.getByRole("button", { name: /^Review Mode$/i }).click();
  await page.locator('[aria-label="Live clinician calibration readout"]').waitFor({ state: "visible" });
  for (const key of ["p", "j", "p", "j", "f", "j", "p"]) {
    await page.keyboard.press(key);
    await page.waitForTimeout(180);
  }
  await page.waitForFunction(() => {
    const el = document.querySelector('[aria-label="Live clinician calibration readout"]');
    return el && el.textContent && el.textContent.includes("4/4");
  });
  await page.waitForTimeout(300);

  const shots = [
    {
      name: "workspace-home",
      url: `${baseUrl}/`,
      waitFor: 'text="Workspace Mission Control"',
    },
    {
      name: "diagnose-review",
      url: `${baseUrl}/receipts?receipt=arm_cand&view=review`,
      waitFor: '[aria-label="Live clinician calibration readout"]',
    },
    {
      name: "compare-lab",
      url: `${baseUrl}/compare?runs=arm_base,arm_cand&baseline=arm_base`,
      waitFor: 'text="PARETO OPTIMAL"',
    },
  ];

  for (const shot of shots) {
    for (const theme of ["dark", "light"]) {
      await page.goto(shot.url, { waitUntil: "networkidle" });
      await page.waitForSelector(shot.waitFor);
      await prepThemeAndWait(page, theme);
      const filePath = path.join(outDir, `${shot.name}-${theme}.png`);
      await page.screenshot({ path: filePath, fullPage: false });
      const sizeKb = (fs.statSync(filePath).size / 1024).toFixed(1);
      console.log(`CAPTURED ${shot.name}-${theme}.png (${sizeKb} KB)`);
    }
  }

  await browser.close();
} finally {
  serverProc.kill("SIGTERM");
}
