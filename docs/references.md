# Architectural References & Anti-Bug Bibliography

Evaluation Studio's core invariants (documented in [AGENTS.md](../AGENTS.md)) are grounded in the following evaluation-harness engineering principles and literature:

1. **N+M Four-Stage Pipeline:** Decoupling datasets, solvers, inference backends, and scorers through typed intermediate stages (`Sample`/`TaskSpec`, `EvalRequest`, `EvalResponse`, `ScoredSample`/`EvalReceipt`) prevents N × M pairwise adapter explosion.
2. **Tokenization & Prompt Hygiene:**
   - **Whitespace transfer (`_encode_pair`):** Trailing whitespace is stripped from `context` and prepended to `continuation` before tokenization so BPE/SentencePiece leading-space tokens are not split.
   - **BOS & chat-template conflict:** `add_bos_token=None` delegates to the tokenizer; combining `--apply-chat-template` with `add_bos_token=True` is rejected.
   - **Tokenization-agnostic normalization:** Character-normalized (`acc_norm`), UTF-8 byte-normalized (`acc_bytes`), and PMI (`acc_mutual_info`) metrics are preferred over token-count division.
3. **Filter & Statistical Rigor:**
   - **Longest-first regex sorting:** Multi-choice regex alternations sort candidate patterns by descending length before compilation to prevent prefix shadowing.
   - **Exact bootstrap & micro/macro pairing:** `bootstrap_stderr` runs the exact requested `bootstrap_iters`; `weight_by_size=True` pairs with `pooled_sample_stderr`, and `weight_by_size=False` pairs with `unweighted_mean_stderr`.
   - **Unicode safety:** String normalization uses Python `str.lower()` / `casefold()` and `unicodedata.normalize` rather than `numpy.char.lower`.
4. **Untrusted-Code & BYOK Boundaries:**
   - Tier 1/2 declarative tasks render templates inside `jinja2.sandbox.SandboxedEnvironment`.
   - Tier 3 executable benchmarks require explicit opt-in and isolated container execution; `__eq__` assertions never run in-process on untrusted objects.
   - Secrets are loaded via environment variables or OS `keyring` and redacted before persistence.
5. **Portable Eval Receipts:** Every run emits a self-contained `manifest.json` + sample log JSONL supporting 100% offline re-scoring (`eval-studio score`) and SHA-256 tamper verification (`eval-studio verify-receipt`).
