import fs from "node:fs";
import { expect, test } from "@playwright/test";

test.describe("Evaluation Studio 5-Flow E2E", () => {
  test("Flow 1: Mission Control, Ctrl+K Palette, and Glass/Matte persistence", async ({
    page,
  }) => {
    await page.goto("/");
    await expect(page.getByText(/Workspace Mission Control/i)).toBeVisible();
    await expect(page.getByText(/e2e-clinical-sweep/i)).toBeVisible();

    // Open Ctrl+K Command Palette and filter to Compare
    await page.keyboard.press("Control+k");
    const paletteInput = page.getByPlaceholder(/Jump to route, receipt, task/i);
    await expect(paletteInput).toBeVisible();
    await paletteInput.fill("Compare");
    await expect(page.getByText("Compare Lab")).toBeVisible();
    await page.keyboard.press("Escape");

    // Toggle Glass -> Matte and assert persistence across reload
    const surfaceBtn = page.getByRole("button", { name: /Toggle glass or matte surface/i });
    await surfaceBtn.click();
    const isSolid = await page.evaluate(() =>
      document.documentElement.classList.contains("surface-solid")
    );
    expect(isSolid).toBe(true);

    await page.reload();
    const stillSolid = await page.evaluate(() =>
      document.documentElement.classList.contains("surface-solid")
    );
    expect(stillSolid).toBe(true);
  });

  test("Flow 2: Quick Compare & Floating Job Tray with zero 403 CSRF errors", async ({
    page,
  }) => {
    const forbiddenResponses: string[] = [];
    page.on("response", (res) => {
      if (res.status() === 403) {
        forbiddenResponses.push(`${res.status()} ${res.url()}`);
      }
    });

    await page.goto("/run");
    // Run Quick Compare scratchpad with zero 403 CSRF errors
    await page.getByRole("tab", { name: /Quick Compare scratchpad/i }).click();
    await page.getByRole("button", { name: /Run Quick Compare/i }).click();

    await expect(
      page.getByRole("button", { name: /Save as verified receipts/i })
    ).toBeEnabled({ timeout: 15_000 });

    // Launch Standard evaluation to verify floating Job Tray across client-side navigation
    await page.getByRole("tab", { name: /Standard benchmark run/i }).click();
    await page.getByRole("button", { name: /Launch evaluation/i }).click();
    await expect(page.locator('aside[aria-label="Active job tray"]')).toBeVisible();

    // Client-side navigate away and verify Job Tray remains visible
    await page.locator('nav a[href="/"]').first().click();
    await expect(page.locator('aside[aria-label="Active job tray"]')).toBeVisible();
    expect(forbiddenResponses).toEqual([]);
  });

  test("Flow 3: Master-Detail Diagnose, keyboard triage, and persistent Clinician Review", async ({
    page,
  }) => {
    await page.goto("/receipts?receipt=arm_cand");
    await expect(page.getByText("Sample: s-1")).toBeVisible();

    // Navigate s-1 -> s-2 -> s-1 with j/k
    await page.keyboard.press("j");
    await expect(page.getByText("Sample: s-2")).toBeVisible();
    await page.keyboard.press("k");
    await expect(page.getByText("Sample: s-1")).toBeVisible();

    // Toggle tag 1, enter Review Mode, and grade s-1 Pass (p), s-2 Fail (f)
    await page.keyboard.press("1");
    await page.getByRole("button", { name: /^Review Mode$/i }).click();
    await page.keyboard.press("p");
    await page.keyboard.press("j");
    await expect(page.getByText("Sample: s-2")).toBeVisible();
    await page.keyboard.press("f");

    const calReadout = page.locator('[aria-label="Live clinician calibration readout"]');
    await expect(calReadout).toBeVisible();
    await expect(calReadout).toContainText("2/4");

    // Reload and verify URL state + SQLite persistence
    await page.reload();
    await expect(page).toHaveURL(/receipt=arm_cand/);
    await expect(calReadout).toContainText("2/4");
  });

  test("Flow 4: 4-Tab Compare Lab & Standalone Offline HTML Export", async ({
    page,
  }) => {
    await page.goto("/compare?runs=arm_base,arm_cand&baseline=arm_base");

    // Overview & Frontier
    await expect(page.getByText(/Pareto frontier \(exact_match\)/i)).toBeVisible();
    await page.getByRole("button", { name: /Median Latency \(ms\)/i }).click();
    await expect(page.getByText(/40\.0 ms/i)).toBeVisible();

    // Subgroups & Calibration
    await page.getByRole("tab", { name: /Subgroups & Calibration/i }).click();
    await expect(page.getByText(/Model x Category subgroup heatmap/i)).toBeVisible();
    await expect(
      page.getByText(/Clinician calibration and Rogan-Gladen bias-corrected accuracy/i)
    ).toBeVisible();

    // Harness Ablation & Prompt Diff
    await page.getByRole("tab", { name: /Harness Ablation & Prompt Diff/i }).click();
    await expect(page.getByText(/Prompt and rubric diff viewer/i)).toBeVisible();
    await expect(page.getByText(/\+ Verify dosing units strictly\./i)).toBeVisible();

    // Diffs, Gate & Ship -> Export Pack -> Standalone HTML download
    await page.getByRole("tab", { name: /Diffs, Gate & Ship/i }).click();
    await page.getByRole("button", { name: /Export Pack/i }).first().click();

    const downloadPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: /Download Standalone HTML Report/i }).click();
    const download = await downloadPromise;
    const filePath = await download.path();
    expect(filePath).toBeTruthy();

    const htmlContent = fs.readFileSync(filePath!, "utf-8");
    expect(htmlContent.length).toBeGreaterThan(500);
    expect(htmlContent).not.toMatch(/<script[^>]+src=["']https?:\/\//i);
    expect(htmlContent).not.toMatch(/<link[^>]+href=["']https?:\/\//i);
  });

  test("Flow 5: Layout overflow & Liquid Glass budget guard across all 6 routes at 1280x800", async ({
    page,
  }) => {
    const routes = ["/", "/tests", "/papers", "/run", "/receipts", "/compare"];
    await page.setViewportSize({ width: 1280, height: 800 });

    for (const route of routes) {
      await page.goto(route);
      await page.waitForLoadState("networkidle");

      const metrics = await page.evaluate(() => {
        const overflow = document.documentElement.scrollWidth > window.innerWidth;
        const allEls = Array.from(document.querySelectorAll<HTMLElement>("*"));
        let blurCount = 0;
        for (const el of allEls) {
          const style = window.getComputedStyle(el);
          const bf = style.backdropFilter || (style as unknown as Record<string, string>).webkitBackdropFilter || "none";
          if (bf && bf !== "none" && el.offsetParent !== null) {
            blurCount += 1;
          }
        }
        return {
          scrollWidth: document.documentElement.scrollWidth,
          innerWidth: window.innerWidth,
          overflow,
          blurCount,
        };
      });

      expect(metrics.overflow, `Horizontal overflow on ${route}: ${metrics.scrollWidth} > ${metrics.innerWidth}`).toBe(false);
      expect(metrics.blurCount, `Too many backdrop-filter elements on ${route}: ${metrics.blurCount}`).toBeLessThanOrEqual(4);
    }
  });
});
