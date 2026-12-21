# Evaluation Studio (`eval-studio`)

An open-source, local-first evaluation harness and telemetry workbench built around **BYOK** (Bring Your Own Key), **BYOT** (Bring Your Own Test), **BYOP** (Bring Your Own Paper), and **Portable Eval Receipts**.

## Visual Tour

### Workspace Mission Control & Closed-Loop Evaluation
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/workspace-home-dark.png" />
  <img alt="Evaluation Studio Workspace Mission Control featuring the Liquid Glass Squircle logo, Interactive Evaluation Loop, radial gauges, and auto-grouped run clusters" src="docs/screenshots/workspace-home-light.png" width="100%" />
</picture>

*Interactive 5-stage closed-loop workflow (`Connect -> Curate & Compile -> Run & Ablate -> Diagnose & Review -> Analyze & Ship`) with live radial gauges and auto-grouped run clusters.*

### Master-Detail Diagnose & Clinician Calibration
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/diagnose-review-dark.png" />
  <img alt="Master-Detail Diagnose and Clinician Review Mode with live Gwet AC1 and Rogan-Gladen calibration readout" src="docs/screenshots/diagnose-review-light.png" width="100%" />
</picture>

*Keyboard-first failure triage (`j`/`k`, `1`-`7`, `p`/`f`/`h`/`u`) with live `Gwet's AC1` and `Rogan-Gladen` clinician calibration.*

### 4-Tab Compare Lab & Pareto Frontier
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/compare-lab-dark.png" />
  <img alt="4-Tab Compare Lab showing sticky Liquid Glass controls, safety gate gauges, and Pareto frontier chart" src="docs/screenshots/compare-lab-light.png" width="100%" />
</picture>

*Side-by-side Pareto cost/latency frontiers, Model x Category subgroup heatmaps, prompt/rubric diffs, and CI regression gates.*

---

## Quick Start

### 1. Install & Launch Web Studio
```bash
pip install -e ".[web]"
eval-studio ui --host 127.0.0.1 --port 8420
```
- Uses the pre-built React SPA bundled in `src/eval_studio/web/static/` (zero Node.js runtime required).
- Inside Web Studio, use **Quick Compare** (`/run`) to test 2–3 models side-by-side on ad-hoc prompts without writing YAML first, or discover local servers with `eval-studio discover`.

### 2. Offline CPU CLI Smoke Run
```bash
pip install -e ".[dev]"
eval-studio --help
eval-studio validate --task examples/tier1_zero_code/task.yaml
eval-studio run --task examples/tier1_zero_code/task.yaml --model mock --output receipts/demo
eval-studio verify-receipt receipts/demo
```

---

## Core Capabilities Matrix

| Area | Implemented Capabilities | Primary CLI / UI Entrypoints |
| --- | --- | --- |
| **Resumable Async Engine** | Bounded `--concurrency` via `asyncio.Semaphore`, atomic `BudgetLedger` pre-dispatch reservation (`--max-cost-usd`), shared per-provider `429` cooldown gate + auth/billing circuit breaker, SQLite checkpoint `--resume`, and `--rerun-failed` (`errors` or `metric` mode with tamper-evident `reportable: false` selection-bias tainting). | `eval-studio run`, `/run` |
| **Clinical Safety & Scoring** | Unit-aware `clinical_normalize` filter (exact SI conversions like `1 g == 1000 mg`, rejecting conflicting dosing units like `5 mg` vs `5 mcg`) reported under `clinical_normalized_match`, plus rubric-level **Critical-Harm Severity Gates** (`safety_gate_passed`, `critical_harm_count`) signed into `manifest.json`. | `--filter clinical_normalize`, `/tests`, `/receipts` |
| **Reviewer-Grade Stats & Judges** | Paired-delta 95% CIs, **Benjamini-Hochberg FDR** (`p_adj_bh`) & **Holm-Bonferroni** multiplicity adjustment, **cluster bootstrap** (`cluster_id` / `paper_id` / `case_id`), **Pareto Frontiers** (Cost USD & Median Latency), **Model x Category Subgroup Heatmaps**, repeat variance decomposition, **Multi-Judge Jury**, and **Gwet's AC1**, **Krippendorff's alpha**, and **Rogan-Gladen** bias-corrected accuracy propagated to Compare & Exports. | `eval-studio calibrate`, `/compare`, `/tests` |
| **Web Studio UX** | **Workspace Mission Control** (`/`) with 7-day spend, safety alerts, and auto-grouped run clusters; **4-Tab Liquid Glass Compare Lab** (`/compare`) with sticky controls, Pareto frontier, Subgroup Heatmap, and **Prompt/Rubric Diff Viewer**; **Precision Liquid Glass** with **Glass / Matte** toggle; persistent **Global Job Tray**; `Ctrl+K` **Command Palette**; and **Pre-Flight Dataset Health** + **5-Sample Dry-Run**. | `eval-studio ui`, `/`, `/compare`, `/tests` |
| **Error Triage & Deliverables** | Keyboard-first **Master-Detail Diagnose** (`j`/`k` navigate, `1`-`7` failure tags, `p`/`f`/`h`/`u` clinician grading) with live **Rogan-Gladen / Gwet's AC1** calibration readout, SQLite annotations, streaming triage filters, BYOT slice export, standalone zero-CDN HTML report (with Subgroup Heatmap & Calibration), `booktabs` LaTeX/Markdown tables, and OSF-ready `.zip` with `BUNDLE_SHA256SUMS.txt`. | `eval-studio triage`, `eval-studio export`, `/receipts`, `/compare` |
| **BYOP Mode A & Mode B** | Layout- and table-aware Markdown/PDF parsing (optional `[pdf]` extra), SSRF-hardened `arxiv:` / `pmid:` / `pmcid:` fetching, Mode B extraction (`claim_veracity`, `cohort_denominator`, `limitation_caveat`, `overclaiming_trap`), Stage 2 verbatim citation/answerability gate, truncated-JSON recovery, and automatic `cluster_id` stamping. | `eval-studio compile-paper`, `/papers` |
| **Ablation & CI Gate** | Controlled factor sweeps locking one model (`eval-studio ablate` CLI + **Web Ablation Sweep** launcher in `/run`) with efficiency lift (`score_delta_per_dollar`), **Prompt/Rubric Diffs**, and automated 5-check CI regression gating (`eval-studio gate` with `--json` and `--junit-xml`). See [docs/ci_gate.md](docs/ci_gate.md). | `eval-studio ablate`, `eval-studio gate`, `/run`, `/compare` |
| **BYOT & Local Discovery** | Tier 1 CSV/JSONL/Parquet, Tier 2 sandboxed Jinja2 YAML, Tier 3 opt-in (`--trust-remote-code`), Hugging Face dataset import (`hf:<repo>`), 3 offline clinical starter packs, and concurrent local Ollama / LM Studio / vLLM / llama.cpp discovery. | `eval-studio import`, `eval-studio discover`, `/tests`, `/settings` |
| **Localhost Security** | Strict `Host`/`Origin` validation, per-launch `X-Eval-Studio-Token` CSRF protection on all mutating `/api/*` routes, 25 MB streaming upload limits with path confinement, mandatory secret redaction, and Web Studio Tier 3 plugin blocking by default. | `eval-studio ui` |

---

## Live BYOK Examples

Secrets are read from role-separated environment variables (`TARGET_API_KEY`, `JUDGE_API_KEY`, `EXTRACTOR_API_KEY`, `FALLBACK_JUDGE_API_KEY`), provider env vars (`DEEPSEEK_API_KEY`, `SARVAM_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`), OS `keyring`, or gitignored `.env`—never stored in receipts or logs.

```bash
# DeepSeek Direct (reads DEEPSEEK_API_KEY or TARGET_API_KEY)
eval-studio run \
  --task examples/tier1_zero_code/live_smoke.yaml \
  --model http-byok \
  --model-id deepseek-flash \
  --base-url https://api.deepseek.com \
  --concurrency 3 \
  --filter clinical_normalize \
  --max-cost-usd 0.05 \
  --output receipts/deepseek_smoke

# Sarvam AI V2 (reads SARVAM_API_KEY via api-subscription-key header)
eval-studio run \
  --task examples/tier1_zero_code/live_smoke.yaml \
  --model http-byok \
  --model-id glm5.3-flash \
  --base-url https://api.sarvam.ai/v2 \
  --max-cost-usd 0.05 \
  --output receipts/sarvam_smoke

# BYOP Mode B scientific paper compilation
eval-studio compile-paper examples/papers/sample_paper.md \
  --mode mode_b \
  --model http-byok \
  --base-url https://api.deepseek.com \
  --extractor-model deepseek-flash \
  --verifier-model deepseek-flash \
  --max-cost-usd 0.05 \
  --out receipts/sample_mode_b.yaml

# Offline receipt re-scoring & cryptographic verification
eval-studio score --receipt receipts/deepseek_smoke --filter clinical_normalize --output receipts/deepseek_rescored
eval-studio verify-receipt receipts/deepseek_rescored
```

> **Note on local & native backends:** Local Ollama, LM Studio, vLLM, and llama.cpp OpenAI-compatible servers work out of the box via `http-byok` and `eval-studio discover`. Native in-process `[hf]` and `[vllm]` adapters remain optional roadmap extras (`--model hf` / `--model vllm`) so the core CPU install stays slim.

---

## CLI Command Reference

`eval-studio` exposes: `run`, `ui`, `import`, `discover`, `compile-paper`, `score`, `triage` (`tag`, `list`, `export-slice`), `export`, `ablate`, `gate`, `verify-receipt`, `validate`, `calibrate`, `noise-floor`, and `ls`. Run `eval-studio <command> --help` for full option details.

---

## Testing & Quality Gates

```bash
# Python lint, strict type-check, and offline test suite
ruff check src tests
mypy src
pytest -m "not gpu and not docker and not live_api" -q

# Budgeted live-API smoke tests (skipped unless DEEPSEEK_API_KEY / SARVAM_API_KEY is set)
pytest -m live_api -s

# Web Studio TypeScript check, Vitest suite, Playwright E2E, and production Vite bundle
cd web
npm run typecheck
npm run test
npm run build
npm run test:e2e
```
