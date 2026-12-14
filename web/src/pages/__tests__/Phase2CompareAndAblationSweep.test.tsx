import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { JobTrayProvider } from "../../context/JobTrayContext";
import { CompareLabPage } from "../CompareLabPage";
import { RunLauncherPage } from "../RunLauncherPage";

describe("Phase 2: 4-Tab Compare Lab & Web Ablation Sweep", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("renders 4 tabs, Pareto Cost/Latency toggle, SubgroupHeatmap, Rogan-Gladen row, and PromptRubricDiffViewer", async () => {
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          dir_name: "arm_base",
          path: "receipts/arm_base",
          run_id: "base",
          created_at_utc: "2026-12-14T00:00:00Z",
          backend: "mock",
          model_id: "deepseek-flash",
          task_name: "clin_qa",
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          total_cost_usd: 0.05,
          task_sha256: "a".repeat(64),
          manifest_sha256: "b".repeat(64),
          metrics: { exact_match: { value: 0.5, stderr: 0.05, n_samples: 4, bootstrap_iters: 100, unresolved: false } },
          reportable: true,
          safety_gate_passed: true,
        },
        {
          dir_name: "arm_cand",
          path: "receipts/arm_cand",
          run_id: "cand",
          created_at_utc: "2026-12-14T00:05:00Z",
          backend: "mock",
          model_id: "glm5.3-flash",
          task_name: "clin_qa",
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          total_cost_usd: 0.02,
          task_sha256: "a".repeat(64),
          manifest_sha256: "c".repeat(64),
          metrics: { exact_match: { value: 0.9, stderr: 0.03, n_samples: 4, bootstrap_iters: 100, unresolved: false } },
          reportable: true,
          safety_gate_passed: true,
        },
      ],
    });

    vi.spyOn(api, "compareReceipts").mockResolvedValue({
      runs: [
        {
          receipt_id: "arm_base",
          dir_name: "arm_base",
          run_id: "base",
          backend: "mock",
          model_id: "deepseek-flash",
          task_name: "clin_qa",
          total_cost_usd: 0.05,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          mean_latency_ms: 100,
          safety_gate_passed: true,
          metrics: {
            exact_match: { value: 0.5, stderr: 0.05, ci_low: 0.4, ci_high: 0.6, n_samples: 4, unresolved: false },
          },
          clinician_calibration: null,
        },
        {
          receipt_id: "arm_cand",
          dir_name: "arm_cand",
          run_id: "cand",
          backend: "mock",
          model_id: "glm5.3-flash",
          task_name: "clin_qa",
          total_cost_usd: 0.02,
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          mean_latency_ms: 40,
          safety_gate_passed: true,
          metrics: {
            exact_match: { value: 0.9, stderr: 0.03, ci_low: 0.84, ci_high: 0.96, n_samples: 4, unresolved: false },
          },
          clinician_calibration: {
            receipt_id: "arm_cand",
            graded_count: 4,
            split_count: 1,
            total_samples: 4,
            human_critical_harm_count: 0,
            cohens_kappa: 0.8,
            gwets_ac1: 0.85,
            krippendorffs_alpha: 0.82,
            raw_agreement: 0.9,
            tp: 3,
            fp: 0,
            tn: 1,
            fn: 0,
            sensitivity: 0.95,
            sensitivity_ci: [0.8, 1.0],
            specificity: 0.9,
            specificity_ci: [0.7, 1.0],
            rogan_gladen_accuracy: 0.92,
            rogan_gladen_ci: [0.8, 1.0],
            warnings: [],
          },
        },
      ],
      pairwise: [],
      category_breakdown: [],
      pareto_frontier: {
        metric: "exact_match",
        cost_frontier: [
          {
            receipt_id: "arm_base",
            run_id: "base",
            model_id: "deepseek-flash",
            score: 0.5,
            x_value: 0.05,
            x_kind: "cost_usd",
            pareto_optimal: false,
            dominated_by: ["arm_cand"],
            reportable: true,
            safety_gate_passed: true,
          },
          {
            receipt_id: "arm_cand",
            run_id: "cand",
            model_id: "glm5.3-flash",
            score: 0.9,
            x_value: 0.02,
            x_kind: "cost_usd",
            pareto_optimal: true,
            dominated_by: [],
            reportable: true,
            safety_gate_passed: true,
          },
        ],
        latency_frontier: [
          {
            receipt_id: "arm_cand",
            run_id: "cand",
            model_id: "glm5.3-flash",
            score: 0.9,
            x_value: 40,
            x_kind: "median_latency_ms",
            pareto_optimal: true,
            dominated_by: [],
            reportable: true,
            safety_gate_passed: true,
          },
        ],
      },
      subgroup_matrix: {
        metric: "exact_match",
        detected_field: "category",
        categories: ["cardiology", "pharmacology"],
        baseline_id: "arm_base",
        rows: [
          {
            receipt_id: "arm_base",
            run_id: "base",
            model_id: "deepseek-flash",
            is_baseline: true,
            cells: {
              cardiology: {
                category: "cardiology",
                n: 2,
                score: 0.5,
                ci_low: 0.25,
                ci_high: 0.75,
                delta_vs_baseline: null,
                critical_harm_count: 0,
              },
            },
          },
          {
            receipt_id: "arm_cand",
            run_id: "cand",
            model_id: "glm5.3-flash",
            is_baseline: false,
            cells: {
              cardiology: {
                category: "cardiology",
                n: 2,
                score: 1.0,
                ci_low: 1.0,
                ci_high: 1.0,
                delta_vs_baseline: 0.5,
                critical_harm_count: 0,
              },
            },
          },
        ],
      },
      prompt_rubric_diffs: [
        {
          baseline_id: "arm_base",
          candidate_id: "arm_cand",
          has_changes: true,
          fields: [
            {
              field: "system_prompt",
              changed: true,
              hash_only_changed: false,
              baseline_hash: "111",
              candidate_hash: "222",
              lines: [
                { kind: "removed", text: "Old prompt" },
                { kind: "added", text: "New clinical prompt" },
              ],
            },
          ],
        },
      ],
    });

    render(
      <MemoryRouter>
        <CompareLabPage />
      </MemoryRouter>
    );

    const cmpBtn = await screen.findByRole("button", { name: /Compare selected/i });
    fireEvent.click(cmpBtn);

    await waitFor(() => {
      expect(screen.getByText(/Pareto frontier \(exact_match\)/i)).toBeInTheDocument();
      expect(screen.getByText(/PARETO OPTIMAL/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Median Latency \(ms\)/i }));
    expect(screen.getByText(/40\.0 ms/i)).toBeInTheDocument();

    // Switch to Subgroups & Calibration tab
    fireEvent.click(screen.getByRole("tab", { name: /Subgroups & Calibration/i }));
    expect(screen.getByText(/Model x Category subgroup heatmap/i)).toBeInTheDocument();
    expect(screen.getByText(/92\.0% \[80\.0%, 100\.0%\]/i)).toBeInTheDocument();
    expect(screen.getAllByRole("link", { name: /Grade in Diagnose/i }).length).toBeGreaterThanOrEqual(1);

    // Switch to Harness Ablation & Prompt Diff tab
    fireEvent.click(screen.getByRole("tab", { name: /Harness Ablation & Prompt Diff/i }));
    expect(screen.getByText(/Prompt and rubric diff viewer/i)).toBeInTheDocument();
    expect(screen.getByText(/\+ New clinical prompt/i)).toBeInTheDocument();
  });

  it("supports Ablation sweep tab in RunLauncherPage with arm count, estimate, and launch", async () => {
    vi.spyOn(api, "listTasks").mockResolvedValue({
      tasks: [
        {
          id: "clin_qa",
          name: "clin_qa",
          path: "tasks/clin_qa.yaml",
          source: "user",
          trust_tier: "tier1_zero_code",
          output_type: "generate_until",
          metrics: ["exact_match"],
          description: "Clinical QA",
        },
      ],
    });
    vi.spyOn(api, "getByokPresets").mockResolvedValue({
      presets: [
        {
          id: "mock",
          name: "Mock Deterministic",
          default_base_url: "",
          env_var: null,
          auth_header: "None",
          models: [{ id: "mock-deterministic", label: "Mock", supports_thinking: false, input_usd_per_1m: 0, output_usd_per_1m: 0 }],
        },
      ],
    });
    vi.spyOn(api, "getRegistries").mockResolvedValue({ filters: ["clinical_normalize"], metrics: ["exact_match"], aggregations: ["mean"] });
    vi.spyOn(api, "listRuns").mockResolvedValue({ runs: [] });
    const estSpy = vi.spyOn(api, "estimateAblationSweep").mockResolvedValue({
      n_arms: 2,
      arms_preview: [],
      per_arm_usd: 0.01,
      total_usd: 0.02,
      exceeds_max_cost: false,
      max_cost_usd: 1.0,
    });
    const launchSpy = vi.spyOn(api, "launchAblationSweep").mockResolvedValue({
      run_id: "ablate-1234",
      ablation_group_id: "ablate-1234",
      n_arms: 2,
      status: "queued",
    });

    render(
      <MemoryRouter>
        <JobTrayProvider>
          <RunLauncherPage />
        </JobTrayProvider>
      </MemoryRouter>
    );

    const sweepTab = await screen.findByRole("tab", { name: /Ablation sweep/i });
    fireEvent.click(sweepTab);

    expect(screen.getByText(/2 arms/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: /Estimate Sweep/i }));

    await waitFor(() => {
      expect(estSpy).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/Pre-flight estimate:/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Launch Sweep/i }));
    await waitFor(() => {
      expect(launchSpy).toHaveBeenCalledTimes(1);
    });
  });
});
