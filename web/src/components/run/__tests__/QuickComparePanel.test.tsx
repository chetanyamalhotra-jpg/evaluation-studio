import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { api } from "../../../api/client";
import { QuickComparePanel } from "../QuickComparePanel";

describe("QuickComparePanel", () => {
  it("runs cost estimate, streams mocked SSE cell results, and supports saving receipts & task", async () => {
    const user = userEvent.setup();

    vi.spyOn(api, "estimateQuickCompare").mockResolvedValue({
      n_prompts: 2,
      n_targets: 2,
      per_target: [
        {
          target_index: 0,
          model_id: "mock-deterministic",
          backend: "mock",
          prompt_tokens: 20,
          completion_tokens: 128,
          estimated_usd: 0.001,
        },
        {
          target_index: 1,
          model_id: "mock-challenger",
          backend: "mock",
          prompt_tokens: 20,
          completion_tokens: 128,
          estimated_usd: 0.002,
        },
      ],
      target_usd: 0.003,
      judge_usd: 0,
      total_usd: 0.003,
      exceeds_max_cost: false,
    });

    vi.spyOn(api, "launchQuickCompare").mockResolvedValue({
      compare_id: "qc-123",
      status: "queued",
      n_prompts: 2,
      n_targets: 2,
    });

    vi.spyOn(api, "subscribeQuickCompareEvents").mockImplementation((_id, handlers) => {
      handlers.onCellCompleted?.({
        event: "qc_cell_completed",
        compare_id: "qc-123",
        cell: {
          sample_id: "qc-01",
          target_index: 0,
          model_id: "mock-deterministic",
          backend: "mock",
          response_text: "Vitamin C",
          filtered_text: "vitamin c",
          thinking_truncated: false,
          latency_ms: 12,
          prompt_tokens: 10,
          completion_tokens: 4,
          cost_usd: 0.001,
          metrics: { clinical_normalized_match: 1.0 },
        },
        spent_usd: 0.001,
        completed_cells: 1,
        total_cells: 4,
      });
      handlers.onCompleted?.({
        event: "completed",
        compare_id: "qc-123",
        spent_usd: 0.003,
        total_cells: 4,
      });
      return () => {};
    });

    const saveReceiptsSpy = vi.spyOn(api, "saveQuickCompareReceipts").mockResolvedValue({
      compare_id: "qc-123",
      receipt_ids: ["r-a", "r-b"],
      verified: [true, true],
    });
    const saveTaskSpy = vi.spyOn(api, "saveQuickCompareTask").mockResolvedValue({
      task_path: "tasks/quick_compare_pack.yaml",
      dataset_path: "tasks/datasets/quick_compare_pack.jsonl",
      task_name: "quick_compare_pack",
    });

    render(
      <QuickComparePanel
        presets={[]}
        availableFilters={["clinical_normalize"]}
      />
    );

    await user.click(screen.getByRole("button", { name: /estimate/i }));
    await waitFor(() => {
      expect(screen.getByText(/\$0\.0030/)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /run quick compare/i }));
    await waitFor(() => {
      expect(screen.getByText("Vitamin C")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /save as verified receipts/i }));
    await waitFor(() => expect(saveReceiptsSpy).toHaveBeenCalledWith("qc-123"));

    await user.click(screen.getByRole("button", { name: /save prompts as byot task/i }));
    await waitFor(() => expect(saveTaskSpy).toHaveBeenCalled());
  });
});
