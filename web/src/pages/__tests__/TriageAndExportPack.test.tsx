import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { CompareLabPage } from "../CompareLabPage";
import { ReceiptVaultPage } from "../ReceiptVaultPage";

function makeManifest(runId: string, reportable = true) {
  return {
    schema_version: "1.0.0",
    harness_version: "0.1.0",
    run_id: runId,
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
        value: 0.5,
        stderr: 0.1,
        n_samples: 2,
        bootstrap_iters: 1000,
        unresolved: false,
      },
    },
    audit_flags: reportable ? [] : ["selection_biased_metric_rerun"],
    reportable,
    manifest_sha256: "sig",
  };
}

describe("Sprint 3A Error Triage Workbench & Export Publication Pack", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    if (!URL.createObjectURL) {
      Object.defineProperty(URL, "createObjectURL", {
        writable: true,
        value: vi.fn(() => "blob:mock-url"),
      });
    } else {
      vi.spyOn(URL, "createObjectURL").mockReturnValue("blob:mock-url");
    }
    if (!URL.revokeObjectURL) {
      Object.defineProperty(URL, "revokeObjectURL", {
        writable: true,
        value: vi.fn(),
      });
    } else {
      vi.spyOn(URL, "revokeObjectURL").mockImplementation(() => {});
    }
  });

  it("supports triage filter switching, inline tagging/notes, and BYOT slice export in ReceiptVaultPage", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          run_id: "run-1",
          dir_name: "r-1",
          path: "receipts/r-1",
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
          audit_flags: [],
          reportable: true,
        },
      ],
    });
    vi.spyOn(api, "getRegistries").mockResolvedValue({
      filters: ["clinical_normalize"],
      metrics: ["exact_match"],
      aggregations: ["mean"],
    });
    vi.spyOn(api, "getReceipt").mockResolvedValue({
      manifest: makeManifest("run-1", true),
      report_md: "",
      total_samples: 1,
    });
    vi.spyOn(api, "getTriageSummary").mockResolvedValue({
      receipt_id: "r-1",
      latency_threshold_ms: 200,
      filter_counts: {
        all: 1,
        judge_pass_exact_fail: 1,
        clinical_norm_rescue: 0,
        truncated_thinking: 0,
        latency_outlier: 0,
        errors_only: 0,
        tagged: 0,
      },
      tag_counts: {},
    });
    const samplesSpy = vi.spyOn(api, "getReceiptSamples").mockResolvedValue({
      total: 1,
      offset: 0,
      limit: 50,
      samples: [
        {
          sample_id: "s-01",
          task_name: "clinical_qa",
          doc_hash: "dh1",
          prompt_hash: "ph1",
          target_hash: "th1",
          input_text: "Dose of amoxicillin?",
          choices: [],
          uncond_loglikelihoods: null,
          target: "500 mg",
          raw_responses: [
            {
              request_id: "req1",
              sample_id: "s-01",
              text: "500 mcg",
              loglikelihood: null,
              is_greedy: true,
              usage: { prompt_tokens: 5, completion_tokens: 3, reasoning_tokens: 0 },
              latency_ms: 42,
              reasoning_trace: null,
              thinking_truncated: false,
              backend: "mock",
              model_id: "mock-deterministic",
              dtype: null,
              quantization: null,
              batch_size: 1,
              metadata: {},
            },
          ],
          filtered_responses: {},
          metrics: { default: { exact_match: 0.0 } },
        },
      ],
      triage_by_sample: {},
      tag_counts: {},
    });
    const setTriageSpy = vi.spyOn(api, "setSampleTriage").mockResolvedValue({
      receipt_id: "r-1",
      sample_id: "s-01",
      triage: {
        receipt_id: "r-1",
        sample_id: "s-01",
        tags: ["unit_error"],
        note: "mg vs mcg mismatch",
        updated_at_utc: "2026-12-13T01:00:00Z",
      },
      tag_counts: { unit_error: 1 },
    });
    const exportSliceSpy = vi.spyOn(api, "exportReceiptSlice").mockResolvedValue({
      task_name: "unit-errors-slice",
      task_path: "tasks/unit-errors-slice.yaml",
      dataset_path: "tasks/unit-errors-slice_data.jsonl",
      num_samples: 1,
      output_type: "generate_until",
      metrics: ["exact_match"],
    });

    render(<ReceiptVaultPage />);
    await waitFor(() => {
      expect(screen.getByText("s-01")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Judge Pass \/ Exact Fail/i }));
    await waitFor(() => {
      expect(samplesSpy).toHaveBeenCalledWith(
        "r-1",
        expect.objectContaining({ triage_filter: "judge_pass_exact_fail" }),
        expect.any(AbortSignal)
      );
    });

    await user.click(screen.getByText("s-01"));
    await waitFor(() => {
      expect(screen.getByText(/Failure triage & reviewer notes/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "unit_error" }));
    await waitFor(() => {
      expect(setTriageSpy).toHaveBeenCalledWith("r-1", "s-01", {
        tags: ["unit_error"],
        note: "",
      });
    });

    await user.type(screen.getByLabelText("Reviewer note"), "mg vs mcg mismatch");
    await user.click(screen.getByRole("button", { name: "Save note" }));
    await waitFor(() => {
      expect(setTriageSpy).toHaveBeenCalledWith("r-1", "s-01", {
        tags: ["unit_error"],
        note: "mg vs mcg mismatch",
      });
    });

    await user.type(screen.getByLabelText("BYOT slice task slug"), "unit-errors-slice");
    await user.click(screen.getByRole("button", { name: "Export slice as BYOT task" }));
    await waitFor(() => {
      expect(exportSliceSpy).toHaveBeenCalledWith(
        "r-1",
        expect.objectContaining({
          slug: "unit-errors-slice",
          triage_filter: "judge_pass_exact_fail",
        })
      );
      expect(screen.getByText(/Exported unit-errors-slice \(1 items\)/i)).toBeInTheDocument();
    });
  });

  it("opens Export Publication Pack drawer, switches Markdown/LaTeX, downloads HTML/ZIP, and exports pairwise slice", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          run_id: "run-a",
          dir_name: "r-a",
          path: "receipts/r-a",
          created_at_utc: "2026-12-13T00:00:00Z",
          backend: "mock",
          model_id: "deepseek-flash",
          task_name: "clinical_qa",
          total_cost_usd: 0.01,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          metrics: {
            exact_match: {
              value: 0.8,
              stderr: 0.05,
              n_samples: 2,
              bootstrap_iters: 1000,
              unresolved: false,
            },
          },
          task_sha256: "abc",
          manifest_sha256: "def",
          audit_flags: [],
          reportable: true,
        },
        {
          run_id: "run-b",
          dir_name: "r-b",
          path: "receipts/r-b",
          created_at_utc: "2026-12-13T00:05:00Z",
          backend: "mock",
          model_id: "glm5.3-flash",
          task_name: "clinical_qa",
          total_cost_usd: 0.02,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          metrics: {
            exact_match: {
              value: 0.5,
              stderr: 0.08,
              n_samples: 2,
              bootstrap_iters: 1000,
              unresolved: false,
            },
          },
          task_sha256: "abc",
          manifest_sha256: "ghi",
          audit_flags: ["selection_biased_metric_rerun"],
          reportable: false,
        },
      ],
    });
    vi.spyOn(api, "exportTables").mockResolvedValue({
      markdown: "| Model | Score |\n| --- | --- |\n| deepseek-flash | 0.8000 |",
      latex: "\\begin{tabular}{lr}\n\\toprule\nModel & Score \\\\\n\\bottomrule\n\\end{tabular}",
      warnings: ["Receipt r-b is non-reportable"],
      included_receipt_ids: ["r-a", "r-b"],
      excluded_unreportable_ids: [],
      primary_metric: "exact_match",
    });
    const htmlSpy = vi
      .spyOn(api, "downloadHtmlReport")
      .mockResolvedValue(new Blob(["<html></html>"], { type: "text/html" }));
    const zipSpy = vi
      .spyOn(api, "downloadReproducibilityBundle")
      .mockResolvedValue(new Blob(["PK"], { type: "application/zip" }));
    vi.spyOn(api, "compareReceipts").mockResolvedValue({
      runs: [
        {
          receipt_id: "r-a",
          dir_name: "r-a",
          run_id: "run-a",
          backend: "mock",
          model_id: "deepseek-flash",
          task_name: "clinical_qa",
          total_cost_usd: 0.01,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          mean_latency_ms: 45,
          metrics: {
            exact_match: {
              value: 0.8,
              stderr: 0.05,
              ci_low: 0.7,
              ci_high: 0.9,
              n_samples: 2,
              unresolved: false,
            },
          },
          audit_flags: [],
          reportable: true,
        },
        {
          receipt_id: "r-b",
          dir_name: "r-b",
          run_id: "run-b",
          backend: "mock",
          model_id: "glm5.3-flash",
          task_name: "clinical_qa",
          total_cost_usd: 0.02,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          mean_latency_ms: 60,
          metrics: {
            exact_match: {
              value: 0.5,
              stderr: 0.08,
              ci_low: 0.34,
              ci_high: 0.66,
              n_samples: 2,
              unresolved: false,
            },
          },
          audit_flags: ["selection_biased_metric_rerun"],
          reportable: false,
        },
      ],
      category_breakdown: [],
      pairwise: [
        {
          baseline_id: "r-a",
          challenger_id: "r-b",
          metric: "exact_match",
          paired_bootstrap: {
            mean_delta: -0.3,
            ci_low: -0.5,
            ci_high: -0.1,
            p_value: 0.04,
            significant: true,
          },
          mcnemar: {
            n_items: 2,
            n_01: 1,
            n_10: 1,
            statistic: 0.0,
            p_value: 1.0,
            exact: true,
            delta: 0.0,
          },
          unresolved: false,
          noise_floor: null,
          item_diffs: [
            {
              sample_id: "s-1",
              input_text: "Dose?",
              baseline_score: 1,
              challenger_score: 0,
              baseline_output: "500 mg",
              challenger_output: "500 mcg",
              target: "500 mg",
            },
            {
              sample_id: "s-2",
              input_text: "Question 2?",
              baseline_score: 0,
              challenger_score: 1,
              baseline_output: "wrong",
              challenger_output: "right",
              target: "right",
            },
          ],
        },
      ],
    });
    vi.spyOn(api, "getReceiptSamples").mockResolvedValue({
      total: 0,
      offset: 0,
      limit: 200,
      samples: [],
      triage_by_sample: {},
      tag_counts: {},
    });
    const compareSliceSpy = vi.spyOn(api, "exportCompareSlice").mockResolvedValue({
      task_name: "pair-disagreements",
      task_path: "tasks/pair-disagreements.yaml",
      dataset_path: "tasks/pair-disagreements_data.jsonl",
      num_samples: 1,
      output_type: "generate_until",
      metrics: ["exact_match"],
    });

    render(<CompareLabPage />);
    await waitFor(() => {
      expect(screen.getByText(/deepseek-flash/i)).toBeInTheDocument();
    });

    // Enable exploratory toggle so non-reportable r-b is visible and selectable
    await user.click(screen.getByLabelText(/Include non-reportable \/ exploratory runs/i));
    await waitFor(() => {
      expect(screen.getByText(/glm5\.3-flash/i)).toBeInTheDocument();
    });

    // r-a is already selected by default; select r-b
    await user.click(screen.getByLabelText("Include r-b"));

    // Open Export Pack drawer
    await user.click(screen.getByRole("button", { name: /Export Pack/i }));
    await waitFor(() => {
      expect(screen.getByText(/Export Publication Pack/i)).toBeInTheDocument();
      expect(screen.getByText(/Selection-biased receipt selected/i)).toBeInTheDocument();
      expect(screen.getByText(/\| deepseek-flash \| 0\.8000 \|/)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /LaTeX \(booktabs\)/i }));
    await waitFor(() => {
      expect(screen.getByText(/\\begin\{tabular\}/)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Download Standalone HTML Report/i }));
    await user.click(
      screen.getByRole("button", { name: /Download Reproducibility Bundle \(\.zip\)/i })
    );
    await waitFor(() => {
      expect(htmlSpy).toHaveBeenCalledTimes(1);
      expect(zipSpy).toHaveBeenCalledTimes(1);
    });

    // Close drawer, run pairwise comparison, and switch to Diffs, Gate & Ship tab
    await user.click(screen.getByRole("button", { name: "Close drawer" }));
    await user.click(screen.getByRole("button", { name: /Compare selected/i }));
    await user.click(screen.getByRole("tab", { name: /Diffs, Gate & Ship/i }));
    await waitFor(() => {
      expect(screen.getByText("s-1")).toBeInTheDocument();
      expect(screen.getByText("s-2")).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "Model A Won" }));
    expect(screen.getByText("s-1")).toBeInTheDocument();
    expect(screen.queryByText("s-2")).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: "Export slice as BYOT task" }));
    await waitFor(() => {
      expect(compareSliceSpy).toHaveBeenCalledWith(
        expect.objectContaining({
          baseline_id: "r-a",
          challenger_id: "r-b",
          pairwise_filter: "model_a_won",
        })
      );
      expect(screen.getByText(/Exported pair-disagreements \(1 items\)/i)).toBeInTheDocument();
    });
  });
});
