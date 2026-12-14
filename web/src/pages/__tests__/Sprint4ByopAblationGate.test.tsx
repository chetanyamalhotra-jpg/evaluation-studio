import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { api } from "../../api/client";
import { CompareLabPage } from "../CompareLabPage";
import { PaperStudioPage } from "../PaperStudioPage";

describe("Sprint 4: BYOP Fetch/Mode B & Compare Ablation/CI Gate", () => {
  it("fetches paper by ID, shows abstract_only notice + tables, and compiles in Mode B", async () => {
    vi.spyOn(api, "listPapers").mockResolvedValue({
      samples: [{ name: "sample_paper.md", path: "examples/papers/sample_paper.md" }],
      compiled_suites: [],
    });

    vi.spyOn(api, "fetchPaper").mockResolvedValue({
      paper_id: "pmid:38123456",
      source: "pubmed",
      title: "Sepsis Outcomes",
      authors: ["Alex Kim"],
      year: 2024,
      venue: "NEJM",
      doi: "10.1000/test",
      saved_path: "uploads/pmid_38123456.md",
      tables: [
        {
          table_id: "Table_1",
          caption: "Baseline Outcomes",
          headers: ["Group", "Enrolled N"],
          rows: [["Drug X", "120"]],
          page: 1,
          markdown: "| Group | Enrolled N |\n| --- | --- |\n| Drug X | 120 |",
        },
      ],
      full_text_available: false,
      abstract_only: true,
      warnings: ["PubMed record contains title and abstract only (abstract_only=true)."],
    });

    const compileSpy = vi.spyOn(api, "compilePaper").mockResolvedValue({
      source_path: "uploads/pmid_38123456.md",
      source_sha256: "abc123",
      suite_name: "pmid_38123456_suite",
      extractor_model: "mock-extractor",
      verifier_model: "mock-verifier",
      extraction_mode: "mode_b",
      tables_count: 1,
      tables: [
        {
          table_id: "Table_1",
          caption: "Baseline Outcomes",
          headers: ["Group", "Enrolled N"],
          rows: [["Drug X", "120"]],
          page: 1,
          markdown: "| Group | Enrolled N |\n| --- | --- |\n| Drug X | 120 |",
        },
      ],
      category_counts: { cohort_denominator: 1 },
      cluster_id: "pmid_38123456",
      approved_items: [
        {
          item_id: "item-1",
          question: "How many patients were enrolled in Drug X?",
          reference_answer: "120",
          rubric: "State 120.",
          category: "cohort_denominator",
          choices: [],
          citations: [
            {
              page: 1,
              section: "Table 1",
              table_id: "Table_1",
              quote: "120",
            },
          ],
          verification_status: "approved",
          verification_notes: "",
          item_sha256: "sha1",
        },
      ],
      rejected_items: [],
    });

    render(<PaperStudioPage />);

    const idInput = await screen.findByPlaceholderText(/arxiv:2401\.12345/i);
    fireEvent.change(idInput, { target: { value: "pmid:38123456" } });
    fireEvent.click(screen.getByRole("button", { name: /Fetch Paper/i }));

    await waitFor(() => {
      expect(screen.getByText(/Abstract Only \(pmid:38123456\)/i)).toBeInTheDocument();
      expect(screen.getByText(/Extracted tables preview \(1\)/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("radio", { name: /Mode B/i }));
    fireEvent.click(screen.getByRole("button", { name: /Run two-stage compiler/i }));

    await waitFor(() => {
      expect(compileSpy).toHaveBeenCalledWith(
        expect.objectContaining({ extraction_mode: "mode_b" })
      );
      expect(screen.getByText(/Table_1/i, { selector: "blockquote" })).toBeInTheDocument();
    });
  });

  it("renders Harness Ablation matrix with mixed-model warning and CI Gate drawer", async () => {
    vi.spyOn(api, "listReceipts").mockResolvedValue({
      receipts: [
        {
          dir_name: "arm_base",
          path: "receipts/arm_base",
          run_id: "base",
          created_at_utc: "2026-12-14T00:00:00Z",
          backend: "mock",
          model_id: "deepseek-flash",
          task_name: "clinical_mcqa",
          total_prompt_tokens: 100,
          total_completion_tokens: 50,
          total_cost_usd: 0.2,
          task_sha256: "a".repeat(64),
          manifest_sha256: "b".repeat(64),
          metrics: { exact_match: { value: 0.5, stderr: 0.05, n_samples: 10, bootstrap_iters: 100, unresolved: false } },
          reportable: true,
          safety_gate_passed: true,
        },
        {
          dir_name: "arm_cand",
          path: "receipts/arm_cand",
          run_id: "cand",
          created_at_utc: "2026-12-14T00:01:00Z",
          backend: "mock",
          model_id: "glm5.3-flash",
          task_name: "clinical_mcqa",
          total_prompt_tokens: 120,
          total_completion_tokens: 60,
          total_cost_usd: 0.4,
          task_sha256: "a".repeat(64),
          manifest_sha256: "c".repeat(64),
          metrics: { exact_match: { value: 0.8, stderr: 0.04, n_samples: 10, bootstrap_iters: 100, unresolved: false } },
          reportable: true,
          safety_gate_passed: true,
        },
      ],
    });

    vi.spyOn(api, "runAblation").mockResolvedValue({
      metric: "exact_match",
      baseline_id: "arm_base",
      model_locked: false,
      model_ids: ["deepseek-flash", "glm5.3-flash"],
      varying_factors: ["enable_thinking"],
      bootstrap_mode: "iid",
      warnings: ["mixed_model_confounder: selected receipts span multiple models"],
      rows: [
        {
          receipt_id: "arm_base",
          run_id: "base",
          model_id: "deepseek-flash",
          is_baseline: true,
          harness_config: { enable_thinking: false },
          varying_values: { enable_thinking: false },
          n_samples: 10,
          score: 0.5,
          unresolved: false,
          total_cost_usd: 0.2,
          total_tokens: 300,
          safety_gate_passed: true,
          critical_harm_count: 0,
          reportable: true,
        },
        {
          receipt_id: "arm_cand",
          run_id: "cand",
          model_id: "glm5.3-flash",
          is_baseline: false,
          harness_config: { enable_thinking: true },
          varying_values: { enable_thinking: true },
          n_samples: 10,
          score: 0.8,
          delta_vs_baseline: 0.3,
          delta_ci_low: 0.1,
          delta_ci_high: 0.5,
          p_value_raw: 0.01,
          p_adj_bh: 0.01,
          unresolved: false,
          total_cost_usd: 0.4,
          cost_delta_usd: 0.2,
          median_latency_ms: 120,
          latency_delta_ms: 20,
          total_tokens: 500,
          tokens_delta: 200,
          score_delta_per_dollar: 1.5,
          score_delta_per_1k_tokens: 1.5,
          safety_gate_passed: true,
          critical_harm_count: 0,
          reportable: true,
        },
      ],
    });

    vi.spyOn(api, "runGate").mockResolvedValue({
      passed: true,
      exit_code: 0,
      candidate_id: "arm_cand",
      baseline_id: "arm_base",
      metric: "exact_match",
      checks: [
        {
          name: "cryptographic_integrity",
          passed: true,
          severity: "critical",
          message: "SHA-256 receipt verification passed.",
          details: {},
        },
      ],
      summary: {},
      cli_command: "eval-studio gate --candidate receipts/arm_cand --baseline receipts/arm_base",
    });

    render(<CompareLabPage />);

    const ablationTab = await screen.findByRole("tab", { name: /Harness Ablation/i });
    fireEvent.click(ablationTab);
    fireEvent.click(screen.getByRole("button", { name: /Run ablation/i }));

    await waitFor(() => {
      expect(screen.getByText(/Mixed-Model Confounder Detected/i)).toBeInTheDocument();
      expect(screen.getByText(/Harness Ablation Matrix/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Run CI Gate/i }));
    fireEvent.click(screen.getByRole("button", { name: /Evaluate CI Gate/i }));

    await waitFor(() => {
      expect(screen.getByText(/Verdict: PASS \(exit 0\)/i)).toBeInTheDocument();
      expect(screen.getByText(/eval-studio gate --candidate/i)).toBeInTheDocument();
    });
  });
});
