# Automated CI Regression Gate (`eval-studio gate`)

`eval-studio gate` turns Portable Eval Receipts into deterministic CI/CD release gates for GitHub Actions, GitLab CI, and local pre-release checks.

## Five Enforced Checks

1. **Cryptographic Integrity (`cryptographic_integrity`):** Verifies SHA-256 hashes of `manifest.json`, `samples.jsonl`, and receipt signatures via `verify_receipt`.
2. **Reportability & Selection Bias (`reportability`):** Rejects receipts flagged with `selection_biased_metric_rerun` (`reportable: false`) unless `--allow-unreportable` is explicitly passed.
3. **Clinical Safety Gate (`clinical_safety`):** Fails if `safety_gate_passed` is `false` or `critical_harm_count > --max-critical-harm` (default `0`).
4. **Budget & Latency Guardrails (`budget_and_latency`):** Fails if `total_cost_usd > --max-cost-usd` or `p95_latency_ms > --max-p95-latency-ms`.
5. **Score Floor & Statistical Regression (`score_and_regression`):** Enforces `--min-score` and (when `--baseline` is provided) checks paired/cluster bootstrap delta + McNemar/bootstrap p-value against `--max-regression` while respecting the measured noise floor.

## Exit Codes

- `0` — All gate checks passed.
- `1` — One or more gate checks failed.
- `2` — Invalid receipt path or missing `manifest.json`.

## Example CLI Usage

```bash
eval-studio gate \
  --candidate receipts/candidate_run \
  --baseline receipts/baseline_run \
  --metric exact_match \
  --max-regression 0.02 \
  --max-critical-harm 0 \
  --max-cost-usd 5.00 \
  --json \
  --junit-xml artifacts/eval-gate-junit.xml
```

## GitHub Actions Workflow Example

```yaml
name: Clinical Evaluation Gate
on: [pull_request]

jobs:
  eval-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: pip install -e .
      - name: Run Offline Evaluation
        run: |
          eval-studio run \
            --task examples/clinical_mcqa.yaml \
            --model mock \
            --output receipts/pr_candidate
      - name: Enforce CI Regression Gate
        run: |
          eval-studio gate \
            --candidate receipts/pr_candidate \
            --baseline receipts/main_baseline \
            --metric exact_match \
            --max-regression 0.02 \
            --max-critical-harm 0 \
            --junit-xml eval-gate-junit.xml
      - name: Upload JUnit Results
        if: always()
        uses: actions/upload-artifact@v4
        with:
          name: eval-gate-junit
          path: eval-gate-junit.xml
```
