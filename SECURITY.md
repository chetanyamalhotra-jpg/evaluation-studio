# Security Policy

## Reporting a Vulnerability

Please do **not** open a public GitHub issue for security vulnerabilities.
Instead, report them privately via GitHub Security Advisories on
[chetanyamalhotra-jpg/evaluation-studio](https://github.com/chetanyamalhotra-jpg/evaluation-studio/security/advisories/new).

## Security Model

- **BYOK Secrets:** API keys are loaded only from environment variables or OS `keyring` via `eval_studio.gateway.secrets` and are redacted from logs, WAL entries, and Portable Eval Receipts.
- **Untrusted Code Boundary:** Tier 1/2 benchmarks run inside `jinja2.sandbox.SandboxedEnvironment`; Tier 3 executable benchmarks require explicit opt-in and isolated container execution.
