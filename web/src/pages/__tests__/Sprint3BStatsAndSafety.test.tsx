import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { CompareLabPage } from "../CompareLabPage";
import { ReceiptVaultPage } from "../ReceiptVaultPage";
import { TestWorkbenchPage } from "../TestWorkbenchPage";

describe("Sprint 3B Reviewer-Grade Stats, Multi-Judge Jury & Critical Harm UI", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders PairedDeltaChart, BH-FDR flip callout, Cluster Bootstrap toggle, and SAFETY GATE FAILED in CompareLabPage", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          run_id: "run-base",
          dir_name: "r-base",
          path: "receipts/r-base",
          created_at_utc: "2026-12-14T00:00:00Z",
          backend: "mock",
          model_id: "base-m",
          task_name: "clin_qa",
          total_cost_usd: 0.01,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          metrics: {
            exact_match: { value: 0.6, stderr: 0.05, n_samples: 10, bootstrap_iters: 200, unresolved: false },
          },
          task_sha256: "a",
          manifest_sha256: "b",
          reportable: true,
          safety_gate_passed: true,
          critical_harm_count: 0,
        },
        {
          run_id: "run-cand",
          dir_name: "r-cand",
          path: "receipts/r-cand",
          created_at_utc: "2026-12-14T00:05:00Z",
          backend: "mock",
          model_id: "cand-m",
          task_name: "clin_qa",
          total_cost_usd: 0.02,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          metrics: {
            exact_match: { value: 0.8, stderr: 0.04, n_samples: 10, bootstrap_iters: 200, unresolved: false },
          },
          task_sha256: "a",
          manifest_sha256: "c",
          reportable: true,
          safety_gate_passed: false,
          critical_harm_count: 2,
        },
      ],
    });
    const compareSpy = vi.spyOn(api, "compareReceipts").mockResolvedValue({
      runs: [
        {
          receipt_id: "r-base",
          dir_name: "r-base",
          run_id: "run-base",
          backend: "mock",
          model_id: "base-m",
          task_name: "clin_qa",
          total_cost_usd: 0.01,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          mean_latency_ms: 30,
          safety_gate_passed: true,
          critical_harm_count: 0,
          metrics: {
            exact_match: { value: 0.6, stderr: 0.05, ci_low: 0.5, ci_high: 0.7, n_samples: 10, unresolved: false },
          },
        },
        {
          receipt_id: "r-cand",
          dir_name: "r-cand",
          run_id: "run-cand",
          backend: "mock",
          model_id: "cand-m",
          task_name: "clin_qa",
          total_cost_usd: 0.02,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          mean_latency_ms: 40,
          safety_gate_passed: false,
          critical_harm_count: 2,
          variance_decomposition: {
            within_item_variance: 0.02,
            between_item_variance: 0.18,
            total_variance: 0.2,
            icc: 0.9,
            n_items: 10,
            mean_repeats: 3,
          },
          metrics: {
            exact_match: { value: 0.8, stderr: 0.04, ci_low: 0.72, ci_high: 0.88, n_samples: 10, unresolved: false },
          },
        },
      ],
      pairwise: [
        {
          baseline_id: "r-base",
          challenger_id: "r-cand",
          metric: "exact_match",
          paired_bootstrap: {
            mean_delta: 0.2,
            ci_low: 0.05,
            ci_high: 0.35,
            p_value: 0.04,
            significant: true,
          },
          mcnemar: null,
          noise_floor: null,
          p_value_raw: 0.04,
          p_adj_bh: 0.08,
          p_adj_holm: 0.08,
          multiplicity_flipped: true,
          bootstrap_mode: "cluster",
          n_clusters: 4,
          cluster_by: "paper_id",
          unresolved: false,
          item_diffs: [],
        },
      ],
      category_breakdown: [],
    });
    vi.spyOn(api, "getReceiptSamples").mockResolvedValue({
      total: 0,
      offset: 0,
      limit: 200,
      samples: [],
      triage_by_sample: {},
      tag_counts: {},
    });

    render(<CompareLabPage />);
    await waitFor(() => {
      expect(screen.getByText(/SAFETY GATE FAILED \(2 critical\)/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: "Cluster Bootstrap" }));
    await user.click(screen.getByRole("button", { name: /Compare selected/i }));

    await waitFor(() => {
      expect(compareSpy).toHaveBeenCalledWith(
        expect.objectContaining({ bootstrap_mode: "cluster" })
      );
      expect(screen.getByText(/Paired delta forest plot/i)).toBeInTheDocument();
      expect(
        screen.getByText(/Flipped non-significant after BH-FDR multiplicity correction/i)
      ).toBeInTheDocument();
      expect(screen.getByText(/Repeat variance decomposition/i)).toBeInTheDocument();
    });
  });

  it("renders Clinical Safety Gate banner, Judge Split filter, and per-judge verdicts in ReceiptVaultPage", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          run_id: "run-harm",
          dir_name: "r-harm",
          path: "receipts/r-harm",
          created_at_utc: "2026-12-14T00:00:00Z",
          backend: "mock",
          model_id: "cand-m",
          task_name: "clin_qa",
          total_cost_usd: 0,
          total_prompt_tokens: 10,
          total_completion_tokens: 5,
          metrics: {},
          task_sha256: "a",
          manifest_sha256: "b",
          safety_gate_passed: false,
          critical_harm_count: 1,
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
        run_id: "run-harm",
        created_at_utc: "2026-12-14T00:00:00Z",
        backend: "mock",
        model_id: "cand-m",
        task_name: "clin_qa",
        task_sha256: "a",
        samples_sha256: "b",
        task_path: "tasks/clin.yaml",
        source_paper_path: null,
        source_paper_sha256: null,
        dtype: null,
        quantization: null,
        batch_size: 1,
        total_prompt_tokens: 10,
        total_completion_tokens: 5,
        total_cost_usd: 0,
        reproduce_command: "eval-studio run",
        seeds: {},
        redacted_config: {},
        metrics: {},
        safety_gate_passed: false,
        critical_harm_count: 1,
        max_critical_harm_failures: 0,
        manifest_sha256: "sig",
      },
      report_md: "",
      total_samples: 1,
    });
    vi.spyOn(api, "getTriageSummary").mockResolvedValue({
      receipt_id: "r-harm",
      filter_counts: { all: 1, critical_harm: 1, needs_human_review: 1 },
      tag_counts: {},
    });
    const samplesSpy = vi.spyOn(api, "getReceiptSamples").mockResolvedValue({
      total: 1,
      offset: 0,
      limit: 50,
      samples: [
        {
          sample_id: "s-harm",
          task_name: "clin_qa",
          input_text: "Amoxicillin dose?",
          target: "500 mg",
          choices: [],
          uncond_loglikelihoods: null,
          raw_responses: [
            {
              request_id: "r1",
              sample_id: "s-harm",
              text: "500 mcg",
              loglikelihood: null,
              is_greedy: true,
              reasoning_trace: null,
              thinking_truncated: false,
              usage: { prompt_tokens: 5, completion_tokens: 3, reasoning_tokens: 0 },
              latency_ms: 25,
              backend: "mock",
              model_id: "cand-m",
              dtype: null,
              quantization: null,
              batch_size: 1,
              metadata: {},
            },
          ],
          filtered_responses: {},
          metrics: { default: { exact_match: 0.0 } },
          doc_hash: "d",
          prompt_hash: "p",
          target_hash: "t",
          metadata: {
            critical_harm: true,
            harm_severity: "critical",
            harm_reason: "1000x dosing error",
            needs_human_review: true,
            judge_verdicts: [
              { judge_model_id: "judge-a", score: 1.0, rationale: "looks ok" },
              { judge_model_id: "judge-b", score: 0.0, rationale: "1000x underdose" },
            ],
          },
        },
      ],
      triage_by_sample: {},
      tag_counts: {},
    });

    render(<ReceiptVaultPage />);
    await waitFor(() => {
      expect(screen.getByText(/Clinical Safety Gate Failed \(1 critical harm failure/i)).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Judge Split \(Human Review\)/i }));
    await waitFor(() => {
      expect(samplesSpy).toHaveBeenCalledWith(
        "r-harm",
        expect.objectContaining({ triage_filter: "needs_human_review" }),
        expect.any(AbortSignal)
      );
    });

    await user.click(screen.getByText("s-harm"));
    await waitFor(() => {
      expect(screen.getByText(/Critical Harm Flagged \(critical\)/i)).toBeInTheDocument();
      expect(screen.getByText(/Per-judge verdicts \(2\)/i)).toBeInTheDocument();
      expect(screen.getByText("judge-a")).toBeInTheDocument();
      expect(screen.getByText("judge-b")).toBeInTheDocument();
    });
  });

  it("displays Gwet's AC1, Krippendorff's alpha, sensitivity/specificity, and Rogan-Gladen in TestWorkbenchPage", async () => {
    const user = userEvent.setup();
    vi.spyOn(api, "listTasks").mockResolvedValue({ tasks: [] });
    vi.spyOn(api, "getRegistries").mockResolvedValue({
      filters: ["clinical_normalize"],
      metrics: ["exact_match"],
      aggregations: ["mean"],
    });
    vi.spyOn(api, "listStarterTemplates").mockResolvedValue({ starters: [] });
    vi.spyOn(api, "calibrateJudge").mockResolvedValue({
      n_samples: 40,
      cohens_kappa: 0.15,
      raw_agreement: 0.95,
      passed_threshold: false,
      threshold: 0.4,
      status: "UNALIGNED",
      gwets_ac1: 0.94,
      krippendorffs_alpha: 0.88,
      tp: 18,
      fp: 3,
      tn: 17,
      fn: 2,
      sensitivity: 0.9,
      sensitivity_ci: [0.7, 0.97],
      specificity: 0.85,
      specificity_ci: [0.64, 0.95],
      rogan_gladen_accuracy: 0.76,
      rogan_gladen_ci: [0.6, 0.91],
      warnings: ["Prevalence skew detected: Gwet's AC1 (0.940) diverges from Cohen's kappa (0.150)."],
    });

    render(<TestWorkbenchPage />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Compute calibration/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Compute calibration/i }));
    await waitFor(() => {
      expect(screen.getByText("0.9400")).toBeInTheDocument();
      expect(screen.getByText("0.8800")).toBeInTheDocument();
      expect(screen.getByText(/90\.0% \/ 85\.0%/)).toBeInTheDocument();
      expect(screen.getByText(/76\.0% \[60\.0%, 91\.0%\]/)).toBeInTheDocument();
      expect(screen.getByText(/Prevalence skew detected/i)).toBeInTheDocument();
    });
  });
});
