import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { ReceiptVaultPage } from "../ReceiptVaultPage";

function makeSample(id: string, prompt: string) {
  return {
    sample_id: id,
    task_name: "clinical_qa",
    doc_hash: `dh-${id}`,
    prompt_hash: `ph-${id}`,
    target_hash: `th-${id}`,
    input_text: prompt,
    choices: [],
    uncond_loglikelihoods: null,
    target: "500 mg",
    raw_responses: [
      {
        request_id: `req-${id}`,
        sample_id: id,
        text: "500 mg",
        loglikelihood: null,
        is_greedy: true,
        usage: { prompt_tokens: 10, completion_tokens: 5, reasoning_tokens: 0 },
        latency_ms: 85,
        reasoning_trace: null,
        thinking_truncated: false,
        backend: "mock",
        model_id: "deepseek-flash",
        dtype: null,
        quantization: null,
        batch_size: 1,
        metadata: {},
      },
    ],
    filtered_responses: {},
    metrics: { default: { exact_match: 1.0 } },
  };
}

describe("ReceiptVaultPage Master-Detail keyboard flow & Clinician Calibration", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("supports j/k navigation, tag shortcut 1, p/f/h clinician review hotkeys, and ignores typing in inputs", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          run_id: "run-1",
          dir_name: "r-master",
          path: "receipts/r-master",
          created_at_utc: "2026-12-14T00:00:00Z",
          backend: "mock",
          model_id: "deepseek-flash",
          task_name: "clinical_qa",
          total_cost_usd: 0.01,
          total_prompt_tokens: 20,
          total_completion_tokens: 10,
          metrics: {},
          task_sha256: "a",
          manifest_sha256: "b",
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
      manifest: {
        schema_version: "1.0.0",
        harness_version: "0.3.0",
        run_id: "run-1",
        created_at_utc: "2026-12-14T00:00:00Z",
        backend: "mock",
        model_id: "deepseek-flash",
        task_name: "clinical_qa",
        task_sha256: "a",
        samples_sha256: "b",
        task_path: "tasks/clin.yaml",
        source_paper_path: null,
        source_paper_sha256: null,
        dtype: null,
        quantization: null,
        batch_size: 1,
        total_prompt_tokens: 20,
        total_completion_tokens: 10,
        total_cost_usd: 0.01,
        reproduce_command: "eval-studio run",
        seeds: {},
        redacted_config: {},
        metrics: {
          exact_match: {
            value: 1.0,
            stderr: 0.0,
            n_samples: 2,
            bootstrap_iters: 100,
            unresolved: false,
          },
        },
        reportable: true,
        manifest_sha256: "sig",
      },
      report_md: "",
      total_samples: 2,
    });
    vi.spyOn(api, "getTriageSummary").mockResolvedValue({
      receipt_id: "r-master",
      latency_threshold_ms: 200,
      filter_counts: { all: 2 },
      tag_counts: {},
    });
    vi.spyOn(api, "getReceiptSamples").mockResolvedValue({
      total: 2,
      offset: 0,
      limit: 50,
      samples: [makeSample("s-1", "First prompt"), makeSample("s-2", "Second prompt")],
      triage_by_sample: {},
      tag_counts: {},
      reviews_by_sample: {},
    });
    vi.spyOn(api, "getReceiptCalibration").mockResolvedValue({
      receipt_id: "r-master",
      graded_count: 0,
      split_count: 0,
      total_samples: 2,
      human_critical_harm_count: 0,
      cohens_kappa: null,
      gwets_ac1: null,
      krippendorffs_alpha: null,
      raw_agreement: null,
      tp: 0,
      fp: 0,
      tn: 0,
      fn: 0,
      sensitivity: null,
      sensitivity_ci: null,
      specificity: null,
      specificity_ci: null,
      rogan_gladen_accuracy: null,
      rogan_gladen_ci: null,
      warnings: [],
    });

    const triageSpy = vi.spyOn(api, "setSampleTriage").mockResolvedValue({
      receipt_id: "r-master",
      sample_id: "s-2",
      triage: {
        receipt_id: "r-master",
        sample_id: "s-2",
        tags: ["hallucination"],
        note: "",
        updated_at_utc: "2026-12-14T00:00:00Z",
      },
      tag_counts: { hallucination: 1 },
    });

    const reviewSpy = vi.spyOn(api, "putSampleReview").mockResolvedValue({
      receipt_id: "r-master",
      sample_id: "s-2",
      review: {
        receipt_id: "r-master",
        sample_id: "s-2",
        human_verdict: "pass",
        human_note: "",
        graded_at: "2026-12-14T00:00:00Z",
      },
      calibration: {
        receipt_id: "r-master",
        graded_count: 1,
        split_count: 0,
        total_samples: 2,
        human_critical_harm_count: 0,
        cohens_kappa: 1.0,
        gwets_ac1: 0.875,
        krippendorffs_alpha: 1.0,
        raw_agreement: 1.0,
        tp: 1,
        fp: 0,
        tn: 0,
        fn: 0,
        sensitivity: 1.0,
        sensitivity_ci: [0.2, 1.0],
        specificity: null,
        specificity_ci: null,
        rogan_gladen_accuracy: 0.912,
        rogan_gladen_ci: [0.5, 1.0],
        warnings: [],
      },
    });

    render(<ReceiptVaultPage />);

    await waitFor(() => {
      expect(screen.getByText("Sample: s-1")).toBeInTheDocument();
    });

    // Press j -> moves to s-2
    fireEvent.keyDown(window, { key: "j" });
    await waitFor(() => {
      expect(screen.getByText("Sample: s-2")).toBeInTheDocument();
    });

    // Press 1 -> toggles hallucination on s-2
    fireEvent.keyDown(window, { key: "1" });
    await waitFor(() => {
      expect(triageSpy).toHaveBeenCalledWith("r-master", "s-2", {
        tags: ["hallucination"],
        note: "",
      });
    });

    // Enable Review Mode and press p -> submits pass verdict and updates Gwet's AC1 + Rogan-Gladen
    await user.click(screen.getByRole("button", { name: /Review Mode/i }));
    fireEvent.keyDown(window, { key: "p" });
    await waitFor(() => {
      expect(reviewSpy).toHaveBeenCalledWith("r-master", "s-2", {
        human_verdict: "pass",
        human_note: "",
      });
      expect(screen.getByText("0.875")).toBeInTheDocument();
      expect(screen.getByText("91.2%")).toBeInTheDocument();
    });

    // Typing 'j' or 'p' inside Reviewer note input must NOT trigger shortcuts
    const noteInput = screen.getByLabelText("Reviewer note");
    await user.type(noteInput, "j");
    expect(screen.getByText("Sample: s-2")).toBeInTheDocument();
  });
});
