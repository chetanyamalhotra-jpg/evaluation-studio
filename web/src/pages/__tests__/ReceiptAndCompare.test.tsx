import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { CompareLabPage } from "../CompareLabPage";
import { ReceiptVaultPage } from "../ReceiptVaultPage";

describe("ReceiptVaultPage and CompareLabPage safety & pagination", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("displays selection-bias warning banner and pagination controls in ReceiptVaultPage", async () => {
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          run_id: "run-biased",
          dir_name: "r-biased",
          path: "receipts/r-biased",
          created_at_utc: "2026-12-13T00:00:00Z",
          backend: "mock",
          model_id: "mock-deterministic",
          task_name: "clinical_qa",
          total_cost_usd: 0,
          total_prompt_tokens: 10,
          total_completion_tokens: 5,
          metrics: {},
          task_sha256: "abc123",
          manifest_sha256: "def456",
          audit_flags: ["selection_biased_metric_rerun"],
          reportable: false,
        },
      ],
    });
    vi.spyOn(api, "getRegistries").mockResolvedValue({
      filters: ["clinical_normalize"],
      metrics: ["exact_match"],
      aggregations: ["mean"],
    });
    vi.spyOn(api, "getReceipt").mockResolvedValue({
      manifest: {
        schema_version: "1.0.0",
        harness_version: "0.1.0",
        run_id: "run-biased",
        created_at_utc: "2026-12-13T00:00:00Z",
        backend: "mock",
        model_id: "mock-deterministic",
        task_name: "clinical_qa",
        task_sha256: "abc123",
        samples_sha256: "def456",
        task_path: "tasks/clinical.yaml",
        source_paper_path: null,
        source_paper_sha256: null,
        dtype: null,
        quantization: null,
        batch_size: 1,
        total_prompt_tokens: 10,
        total_completion_tokens: 5,
        total_cost_usd: 0,
        reproduce_command: "eval-studio run --task tasks/clinical.yaml",
        seeds: {},
        redacted_config: {},
        metrics: {
          exact_match: {
            value: 1.0,
            stderr: 0.0,
            n_samples: 1,
            bootstrap_iters: 1000,
            unresolved: false,
          },
        },
        audit_flags: ["selection_biased_metric_rerun"],
        reportable: false,
        manifest_sha256: "sig",
      },
      report_md: "",
      total_samples: 60,
    });
    vi.spyOn(api, "getReceiptSamples").mockResolvedValue({
      total: 60,
      offset: 0,
      limit: 50,
      samples: [],
    });

    render(<ReceiptVaultPage />);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Non-reportable receipt/i);
    });
    expect(screen.getByLabelText("Filter sample status")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Next" })).toBeEnabled();
  });

  it("excludes non-reportable receipts by default in CompareLabPage and allows exploratory opt-in", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          run_id: "r1",
          dir_name: "r-clean",
          path: "receipts/r-clean",
          created_at_utc: "2026-12-13T00:00:00Z",
          backend: "mock",
          model_id: "clean-model",
          task_name: "t1",
          total_cost_usd: 0,
          total_prompt_tokens: 10,
          total_completion_tokens: 5,
          metrics: {},
          task_sha256: "a",
          manifest_sha256: "b",
          reportable: true,
          audit_flags: [],
        },
        {
          run_id: "r2",
          dir_name: "r-tainted",
          path: "receipts/r-tainted",
          created_at_utc: "2026-12-13T00:00:00Z",
          backend: "mock",
          model_id: "tainted-model",
          task_name: "t1",
          total_cost_usd: 0,
          total_prompt_tokens: 10,
          total_completion_tokens: 5,
          metrics: {},
          task_sha256: "a",
          manifest_sha256: "c",
          reportable: false,
          audit_flags: ["selection_biased_metric_rerun"],
        },
      ],
    });

    render(<CompareLabPage />);
    await waitFor(() => {
      expect(screen.getByText("clean-model")).toBeInTheDocument();
    });
    expect(screen.queryByText("tainted-model")).not.toBeInTheDocument();

    const toggle = screen.getByRole("checkbox", {
      name: /Include non-reportable \/ exploratory runs/i,
    });
    await user.click(toggle);
    expect(screen.getByText("tainted-model")).toBeInTheDocument();
  });
});
