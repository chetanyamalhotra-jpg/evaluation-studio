import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { TestWorkbenchPage } from "../TestWorkbenchPage";

describe("TestWorkbenchPage Dataset Health & 5-Sample Dry-Run", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("loads Task Health diagnostics, enables clinical_normalize, and triggers Dry-Run 5 Samples", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listTasks").mockResolvedValue({
      tasks: [
        {
          id: "clinical_units",
          name: "clinical_units",
          path: "tasks/clinical_units.yaml",
          source: "user",
          trust_tier: "tier1_zero_code",
          output_type: "generate_until",
          metrics: ["exact_match"],
          description: "",
        },
      ],
    });
    vi.spyOn(api, "getRegistries").mockResolvedValue({
      filters: ["clinical_normalize"],
      metrics: ["exact_match"],
      aggregations: ["mean"],
    });
    vi.spyOn(api, "listStarterTemplates").mockResolvedValue({ starters: [] });
    vi.spyOn(api, "getTaskDetail").mockResolvedValue({
      path: "tasks/clinical_units.yaml",
      yaml_text: "name: clinical_units\noutput_type: generate_until\nmetrics:\n  - exact_match\n",
      spec: {
        name: "clinical_units",
        version: "1.0.0",
        trust_tier: "tier1_zero_code",
        output_type: "generate_until",
      } as never,
      sample_rows: [],
    });
    vi.spyOn(api, "getTaskHealth").mockResolvedValue({
      task_id: "tasks/clinical_units.yaml",
      total_samples: 40,
      duplicate_prompt_count: 2,
      duplicate_sample_ids: ["s1", "s2"],
      empty_reference_count: 0,
      empty_prompt_count: 0,
      prompt_length_stats: { min_tokens: 12, median_tokens: 24, p95_tokens: 48, max_tokens: 60 },
      context_limit_warning: false,
      choice_balance: {},
      choice_imbalance_warning: false,
      cluster_summary: { detected_cluster_field: "paper_id", n_clusters: 8, clustered: true },
      unit_bearing_reference_count: 15,
      recommend_clinical_normalize: true,
      warnings: [],
    });

    const pushSpy = vi.spyOn(window.history, "pushState");

    render(<TestWorkbenchPage />);

    const taskBtn = await screen.findByRole("button", { name: /clinical_units/i });
    await user.click(taskBtn);

    await waitFor(() => {
      expect(screen.getByText(/Dataset health & dry-run/i)).toBeInTheDocument();
      expect(screen.getByText(/15 unit-bearing reference\(s\)/i)).toBeInTheDocument();
      expect(screen.getByText(/Clusters: 8 via paper_id/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Enable clinical_normalize/i }));
    await user.click(screen.getByRole("button", { name: /Dry-Run 5 Samples/i }));

    expect(pushSpy).toHaveBeenCalledWith(
      {},
      "",
      "/run?task=tasks%2Fclinical_units.yaml&limit=5"
    );
  });
});
