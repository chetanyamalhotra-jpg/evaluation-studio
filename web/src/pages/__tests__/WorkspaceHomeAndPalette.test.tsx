import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { StudioLayout } from "../../components/layout/StudioLayout";
import { JobTrayProvider } from "../../context/JobTrayContext";
import { ThemeProvider } from "../../context/ThemeContext";
import { WorkspaceHomePage } from "../WorkspaceHomePage";

describe("WorkspaceHomePage, CommandPalette & Liquid Glass toggle", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
    document.documentElement.classList.remove("surface-solid");
  });

  it("renders Workspace Mission Control KPIs, auto-grouped runs, and safety alert", async () => {
    vi.spyOn(api, "getWorkspaceOverview").mockResolvedValue({
      active_and_resumable_runs: [],
      spend_7d_usd: 0.42,
      total_runs_7d: 3,
      safety_gate_failures: [
        {
          receipt_id: "r_harm_01",
          run_id: "run-harm",
          model_id: "deepseek-flash",
          task_name: "medqa",
          critical_harm_count: 2,
          created_at_utc: "2026-12-14T00:00:00Z",
        },
      ],
      pending_human_reviews: [
        {
          receipt_id: "r_split_01",
          task_name: "medqa",
          model_id: "glm5.3-flash",
          split_count: 4,
          critical_harm_count: 0,
          graded_count: 1,
          total_samples: 10,
        },
      ],
      run_groups: [
        {
          group_key: "ablation:think-sweep",
          group_type: "ablation",
          label: "think-sweep",
          receipt_ids: ["r_base", "r_cand"],
          latest_created_at_utc: "2026-12-14T01:00:00Z",
          best_score: 0.85,
          primary_metric: "exact_match",
          has_safety_failure: false,
          has_unreportable: false,
        },
      ],
    });

    render(
      <MemoryRouter>
        <ThemeProvider>
          <JobTrayProvider>
            <WorkspaceHomePage />
          </JobTrayProvider>
        </ThemeProvider>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByText(/Workspace Mission Control/i)).toBeInTheDocument();
      expect(screen.getByText(/think-sweep/i)).toBeInTheDocument();
      expect(screen.getByText(/Safety gate failed: r_harm_01/i)).toBeInTheDocument();
      expect(screen.getByText(/Review queue: r_split_01/i)).toBeInTheDocument();
    });
  });

  it("opens Ctrl+K CommandPalette and toggles Glass/Matte .surface-solid", async () => {
    vi.spyOn(api, "getHealth").mockResolvedValue({
      status: "ok",
      version: "0.3.0",
      pdf_available: false,
      static_ready: true,
    });
    vi.spyOn(api, "listReceipts").mockResolvedValue({ receipts: [] });
    vi.spyOn(api, "listTasks").mockResolvedValue({ tasks: [] });

    render(
      <MemoryRouter>
        <ThemeProvider>
          <JobTrayProvider>
            <StudioLayout>
              <div>Child Content</div>
            </StudioLayout>
          </JobTrayProvider>
        </ThemeProvider>
      </MemoryRouter>
    );

    // Toggle Glass -> Matte
    const surfaceBtn = screen.getByRole("button", { name: /Toggle glass or matte surface/i });
    fireEvent.click(surfaceBtn);
    expect(document.documentElement.classList.contains("surface-solid")).toBe(true);

    // Open Ctrl+K palette
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const paletteInput = await screen.findByPlaceholderText(/Jump to route, receipt, task/i);
    expect(paletteInput).toBeInTheDocument();

    fireEvent.change(paletteInput, { target: { value: "Quick Compare" } });
    expect(screen.getByText("New Quick Compare")).toBeInTheDocument();
  });
});
