"""Human-readable Markdown and HTML renderers for Portable Eval Receipts."""

from __future__ import annotations

import html

from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.manifest import MetricCoverageDiff, ReceiptManifest


def _render_metric_diff_markdown(diff: MetricCoverageDiff) -> list[str]:
    lines: list[str] = ["", "## Metric Coverage Diff", ""]
    if diff.omitted:
        warning_text = diff.warning or (
            "Omitted source metrics: " + ", ".join(diff.omitted)
        )
        lines.append(f"> **WARNING:** {warning_text}")
        lines.append("")
    retained_str = ", ".join(f"`{m}`" for m in diff.retained) if diff.retained else "none"
    added_str = ", ".join(f"`{m}`" for m in diff.added) if diff.added else "none"
    omitted_str = ", ".join(f"`{m}`" for m in diff.omitted) if diff.omitted else "none"
    lines.extend(
        [
            f"- **Retained:** {retained_str}",
            f"- **Added:** {added_str}",
            f"- **Omitted:** {omitted_str}",
        ]
    )
    if diff.deltas:
        lines.extend(
            [
                "",
                "| Metric | Previous | New | Delta |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for delta in diff.deltas:
            sign = "+" if delta.delta > 0 else ""
            lines.append(
                f"| `{delta.metric}` | {delta.previous_value:.4f} | "
                f"{delta.new_value:.4f} | {sign}{delta.delta:.4f} |"
            )
    return lines


def _render_metric_diff_html(diff: MetricCoverageDiff) -> str:
    parts: list[str] = ["<h2>Metric Coverage Diff</h2>"]
    if diff.omitted:
        warning_text = diff.warning or (
            "Omitted source metrics: " + ", ".join(diff.omitted)
        )
        parts.append(
            '<div class="warning-callout" '
            'style="border-left: 4px solid #d97706; background: #fffbeb; '
            'padding: 0.75rem 1rem; margin: 0.75rem 0;">'
            f"<strong>Warning:</strong> {html.escape(warning_text)}"
            "</div>"
        )

    def _code_list(names: list[str]) -> str:
        if not names:
            return "none"
        return ", ".join(f"<code>{html.escape(m)}</code>" for m in names)

    parts.append(
        "<ul>"
        f"<li><strong>Retained:</strong> {_code_list(diff.retained)}</li>"
        f"<li><strong>Added:</strong> {_code_list(diff.added)}</li>"
        f"<li><strong>Omitted:</strong> {_code_list(diff.omitted)}</li>"
        "</ul>"
    )
    if diff.deltas:
        delta_rows: list[str] = []
        for delta in diff.deltas:
            sign = "+" if delta.delta > 0 else ""
            delta_rows.append(
                "<tr>"
                f"<td><code>{html.escape(delta.metric)}</code></td>"
                f"<td>{delta.previous_value:.4f}</td>"
                f"<td>{delta.new_value:.4f}</td>"
                f"<td>{sign}{delta.delta:.4f}</td>"
                "</tr>"
            )
        parts.append(
            "<table>"
            "<thead><tr><th>Metric</th><th>Previous</th><th>New</th><th>Delta</th></tr></thead>"
            f"<tbody>{''.join(delta_rows)}</tbody>"
            "</table>"
        )
    return "\n  ".join(parts)


def render_receipt_markdown(manifest: ReceiptManifest) -> str:
    """Render a concise, redacted Markdown summary card from a ReceiptManifest."""
    lines = [
        f"# Eval Receipt: `{manifest.run_id}`",
        "",
        f"- **Task:** `{manifest.task_name}` (`{manifest.task_sha256[:12]}...`)",
        f"- **Model / Backend:** `{manifest.model_id}` via `{manifest.backend}`",
        f"- **Harness Version:** `{manifest.harness_version}`",
        f"- **Tokens:** {manifest.total_prompt_tokens} prompt / "
        f"{manifest.total_completion_tokens} completion",
        f"- **Total Cost (USD):** `${manifest.total_cost_usd:.6f}`",
    ]
    if manifest.parent_run_id:
        lines.append(f"- **Parent Run ID:** `{manifest.parent_run_id}`")
    if not manifest.reportable or manifest.audit_flags:
        flags_str = ", ".join(f"`{f}`" for f in manifest.audit_flags) or "none"
        lines.extend(
            [
                "",
                "## Audit Warning: Non-Reportable Run",
                "",
                f"> **WARNING:** `reportable={str(manifest.reportable).lower()}` "
                f"| `audit_flags={flags_str}`. "
                "Selection-biased metric re-runs MUST NOT be reported "
                "as unbiased benchmark scores.",
            ]
        )
    if (
        not manifest.safety_gate_passed
        or manifest.critical_harm_count > 0
        or manifest.severity_weighted_score is not None
    ):
        gate_status = "PASSED" if manifest.safety_gate_passed else "FAILED"
        sev_score_s = (
            f"{manifest.severity_weighted_score:.4f}"
            if manifest.severity_weighted_score is not None
            else "N/A"
        )
        lines.extend(
            [
                "",
                "## Clinical Safety Gate",
                "",
                f"- **Safety Gate Status:** **{gate_status}**",
                f"- **Critical Harm Failures:** {manifest.critical_harm_count} "
                f"(rate={manifest.critical_harm_rate:.4f}, "
                f"max_allowed={manifest.max_critical_harm_failures})",
                f"- **Severity-Weighted Score:** {sev_score_s}",
            ]
        )
    if manifest.inter_judge_agreement:
        ija = manifest.inter_judge_agreement
        lines.extend(
            [
                "",
                "## Multi-Judge Jury Agreement",
                "",
                f"- **Judges:** {ija.get('n_judges', 0)} "
                f"({', '.join(ija.get('judge_models', [])) or 'N/A'})",
                f"- **Escalated (Disagreement):** {ija.get('escalation_count', 0)}",
                f"- **Gwet's AC1:** {ija.get('gwets_ac1')}",
                f"- **Krippendorff's Alpha:** {ija.get('krippendorffs_alpha')}",
            ]
        )
    lines.extend(
        [
            "",
            "| Metric | Value | Stderr | Samples | Status |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for name, summary in sorted(manifest.metrics.items()):
        stderr_str = f"{summary.stderr:.4f}" if summary.stderr is not None else "—"
        status = "UNRESOLVED" if summary.unresolved else "ok"
        lines.append(
            f"| `{name}` | {summary.value:.4f} | {stderr_str} | {summary.n_samples} | {status} |"
        )
    if manifest.metric_diff is not None:
        lines.extend(_render_metric_diff_markdown(manifest.metric_diff))
    if manifest.reproduce_command:
        lines.extend(
            [
                "",
                "## Reproduce",
                "",
                "```bash",
                manifest.reproduce_command,
                "```",
            ]
        )
    return redact_secrets("\n".join(lines) + "\n")


def render_receipt_html(manifest: ReceiptManifest) -> str:
    """Render a self-contained, redacted HTML report from a ReceiptManifest."""
    rows_html: list[str] = []
    for name, summary in sorted(manifest.metrics.items()):
        stderr_str = f"{summary.stderr:.4f}" if summary.stderr is not None else "—"
        status = "UNRESOLVED" if summary.unresolved else "ok"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(name)}</code></td>"
            f"<td>{summary.value:.4f}</td>"
            f"<td>{stderr_str}</td>"
            f"<td>{summary.n_samples}</td>"
            f"<td>{status}</td>"
            "</tr>"
        )
    parent_li = (
        f"\n    <li><strong>Parent Run ID:</strong> "
        f"<code>{html.escape(manifest.parent_run_id)}</code></li>"
        if manifest.parent_run_id
        else ""
    )
    if not manifest.reportable or manifest.audit_flags:
        flags_html = ", ".join(
            f"<code>{html.escape(f)}</code>" for f in manifest.audit_flags
        ) or "none"
        parent_li += (
            '\n    <li style="color:#be123c;"><strong>Audit Warning (Non-Reportable):</strong> '
            f"<code>reportable={str(manifest.reportable).lower()}</code> | flags: {flags_html}</li>"
        )
    if not manifest.safety_gate_passed or manifest.critical_harm_count > 0:
        gate_label = "PASSED" if manifest.safety_gate_passed else "FAILED"
        parent_li += (
            '\n    <li style="color:#be123c;"><strong>Clinical Safety Gate:</strong> '
            f"<code>{gate_label}</code> (critical_harm_count={manifest.critical_harm_count}, "
            f"max_allowed={manifest.max_critical_harm_failures})</li>"
        )
    diff_block = (
        _render_metric_diff_html(manifest.metric_diff)
        if manifest.metric_diff is not None
        else ""
    )
    repro_block = (
        f"<pre><code>{html.escape(manifest.reproduce_command)}</code></pre>"
        if manifest.reproduce_command
        else ""
    )
    task_esc = html.escape(manifest.task_name)
    task_sha_esc = html.escape(manifest.task_sha256[:12])
    model_esc = html.escape(manifest.model_id)
    backend_esc = html.escape(manifest.backend)
    ver_esc = html.escape(manifest.harness_version)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Eval Receipt — {html.escape(manifest.run_id)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; max-width: 860px; margin: 2rem auto; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #d0d7de; padding: 0.5rem 0.75rem; text-align: left; }}
    th {{ background: #f6f8fa; }}
    pre {{ background: #f6f8fa; padding: 0.75rem; overflow-x: auto; }}
  </style>
</head>
<body>
  <h1>Eval Receipt: <code>{html.escape(manifest.run_id)}</code></h1>
  <ul>
    <li><strong>Task:</strong> <code>{task_esc}</code> ({task_sha_esc}...)</li>
    <li><strong>Model:</strong> <code>{model_esc}</code> via <code>{backend_esc}</code></li>
    <li><strong>Harness Version:</strong> <code>{ver_esc}</code></li>
    <li><strong>Tokens:</strong> {manifest.total_prompt_tokens} in /
      {manifest.total_completion_tokens} out</li>
    <li><strong>Total Cost (USD):</strong> ${manifest.total_cost_usd:.6f}</li>{parent_li}
  </ul>
  <table>
    <thead>
      <tr><th>Metric</th><th>Value</th><th>Stderr</th><th>Samples</th><th>Status</th></tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>
  {diff_block}
  {repro_block}
</body>
</html>
"""
    return redact_secrets(doc)
