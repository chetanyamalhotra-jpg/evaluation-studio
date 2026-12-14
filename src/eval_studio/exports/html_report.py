"""Self-contained offline HTML report generator with zero external CDN dependencies."""

from __future__ import annotations

import html
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from eval_studio.cache.triage_store import TriageStore
from eval_studio.exports.tables import build_comparison_tables, load_receipts_for_export
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.triage import flatten_sample_scores
from eval_studio.receipts.verify import verify_receipt
from eval_studio.stats.subgroups import compute_subgroup_matrix


def _build_inline_brand_mark_svg() -> str:
    """Return a self-contained inline SVG brand emblem for standalone HTML reports."""
    return (
        '<svg width="36" height="36" viewBox="0 0 120 120" fill="none" '
        'aria-hidden="true" style="flex-shrink:0;">'
        "<defs>"
        '<linearGradient id="es-rpt-tile" x1="12" y1="8" x2="108" y2="112" '
        'gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#E2F4FA" stop-opacity="0.34"/>'
        '<stop offset="50%" stop-color="#94A3B8" stop-opacity="0.14"/>'
        '<stop offset="100%" stop-color="#0F766E" stop-opacity="0.24"/>'
        "</linearGradient>"
        '<linearGradient id="es-rpt-cyan" x1="20" y1="22" x2="100" y2="98" '
        'gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#38BDF8"/>'
        '<stop offset="50%" stop-color="#06B6D4"/>'
        '<stop offset="100%" stop-color="#0E7490"/>'
        "</linearGradient>"
        '<linearGradient id="es-rpt-teal" x1="98" y1="22" x2="22" y2="98" '
        'gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#10B981"/>'
        '<stop offset="52%" stop-color="#14B8A6"/>'
        '<stop offset="100%" stop-color="#0F766E"/>'
        "</linearGradient>"
        "</defs>"
        '<rect x="6" y="6" width="108" height="108" rx="26" fill="url(#es-rpt-tile)" '
        'stroke="rgba(255,255,255,0.45)" stroke-width="1.8"/>'
        '<rect x="9.5" y="9.5" width="101" height="101" rx="22.5" fill="none" '
        'stroke="rgba(255,255,255,0.52)" stroke-width="1.4"/>'
        '<g transform="rotate(45 60 60)">'
        '<rect x="16" y="39" width="88" height="42" rx="21" fill="none" '
        'stroke="url(#es-rpt-cyan)" stroke-width="10.5"/>'
        "</g>"
        '<g transform="rotate(-45 60 60)">'
        '<rect x="16" y="39" width="88" height="42" rx="21" fill="none" '
        'stroke="url(#es-rpt-teal)" stroke-width="10.5"/>'
        "</g>"
        '<g transform="rotate(45 60 60)">'
        '<path d="M 46 39 H 74" stroke="url(#es-rpt-cyan)" stroke-width="10.5" '
        'stroke-linecap="round"/>'
        '<path d="M 46 81 H 74" stroke="url(#es-rpt-cyan)" stroke-width="10.5" '
        'stroke-linecap="round"/>'
        "</g>"
        '<circle cx="60" cy="60" r="15.5" fill="rgba(7,11,17,0.4)" '
        'stroke="rgba(255,255,255,0.85)" stroke-width="1.5"/>'
        '<circle cx="60" cy="60" r="10" fill="none" stroke="#06B6D4" stroke-width="1.4"/>'
        '<path d="M 60 40.5 V 47.5 M 60 72.5 V 79.5 M 40.5 60 H 47.5 M 72.5 60 H 79.5" '
        'stroke="rgba(255,255,255,0.9)" stroke-width="1.8" stroke-linecap="round"/>'
        '<circle cx="60" cy="60" r="4.2" fill="#10B981"/>'
        '<circle cx="60" cy="60" r="2.1" fill="#ECFEFF"/>'
        "</svg>"
    )


def _safe_text(raw: Any) -> str:
    return html.escape(redact_secrets(str(raw or "")), quote=True)


def _safe_json_for_script(obj: Any) -> str:
    dumped = redact_secrets(json.dumps(obj, ensure_ascii=False))
    return (
        dumped.replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _build_inline_svg_chart(rows: Sequence[Any]) -> str:
    if not rows:
        return ""
    width = 680
    bar_h = 28
    gap = 12
    left_pad = 210
    right_pad = 90
    chart_w = width - left_pad - right_pad
    height = max(90, 28 + len(rows) * (bar_h + gap))

    parts: list[str] = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" '
        'role="img" aria-label="Score comparison with 95% CI error bars">'
    ]
    for i, r in enumerate(rows):
        y = 14 + i * (bar_h + gap)
        score = max(0.0, min(1.0, float(r.score)))
        ci_lo = max(0.0, min(1.0, float(r.ci_low)))
        ci_hi = max(0.0, min(1.0, float(r.ci_high)))
        bw = score * chart_w
        x_lo = left_pad + ci_lo * chart_w
        x_hi = left_pad + ci_hi * chart_w
        mid_y = y + bar_h / 2
        color = "#f59e0b" if r.unresolved else "#06b6d4"
        label = _safe_text(f"{r.model_id} ({r.receipt_id})")
        if len(label) > 28:
            label = label[:26] + ".."
        parts.append(
            f'<text x="{left_pad - 8}" y="{mid_y + 4}" text-anchor="end" '
            'font-family="monospace" font-size="12" fill="currentColor">'
            f"{label}</text>"
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y}" width="{chart_w}" height="{bar_h}" '
            'fill="rgba(148,163,184,0.12)" rx="3"/>'
        )
        parts.append(
            f'<rect x="{left_pad}" y="{y}" width="{bw:.1f}" height="{bar_h}" '
            f'fill="{color}" opacity="0.85" rx="3"/>'
        )
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{mid_y}" x2="{x_hi:.1f}" y2="{mid_y}" '
            'stroke="currentColor" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{mid_y - 5}" x2="{x_lo:.1f}" y2="{mid_y + 5}" '
            'stroke="currentColor" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{x_hi:.1f}" y1="{mid_y - 5}" x2="{x_hi:.1f}" y2="{mid_y + 5}" '
            'stroke="currentColor" stroke-width="2"/>'
        )
        status_note = " UNRESOLVED" if r.unresolved else ""
        parts.append(
            f'<text x="{left_pad + chart_w + 8}" y="{mid_y + 4}" '
            'font-family="monospace" font-size="12" fill="currentColor">'
            f"{score * 100:.1f}%{status_note}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def build_standalone_html_report(
    receipt_dirs: Sequence[Path],
    *,
    baseline_id: str | None = None,
    metrics: Sequence[str] | None = None,
    include_unreportable: bool = False,
    triage_store: TriageStore | None = None,
    cluster_by: str | None = None,
    bootstrap_mode: Literal["auto", "iid", "cluster"] = "auto",
    ablation_mode: bool = False,
    gate_report: Any | None = None,
) -> str:
    """Build a single-file offline HTML report with zero external CDN links and strict escaping."""
    store = triage_store or TriageStore()
    table_res = build_comparison_tables(
        receipt_dirs,
        baseline_id=baseline_id,
        metrics=metrics,
        include_unreportable=include_unreportable,
        cluster_by=cluster_by,
        bootstrap_mode=bootstrap_mode,
        ablation_mode=ablation_mode,
        gate_report=gate_report,
        triage_store=store,
    )
    loaded, _, _ = load_receipts_for_export(
        receipt_dirs,
        include_unreportable=include_unreportable,
    )
    primary_metric = table_res.primary_metric

    banner_reasons: list[str] = []
    for bundle in loaded:
        if not bundle.manifest.reportable or (
            "selection_biased_metric_rerun" in bundle.manifest.audit_flags
        ):
            banner_reasons.append(
                f"{bundle.receipt_id}: non-reportable "
                f"({', '.join(bundle.manifest.audit_flags) or 'selection_biased_metric_rerun'})"
            )
        ver = verify_receipt(bundle.receipt_dir)
        if not ver.valid:
            banner_reasons.append(
                f"{bundle.receipt_id}: verify-receipt failed ({'; '.join(ver.errors)})"
            )
        if not bundle.manifest.safety_gate_passed:
            banner_reasons.append(
                f"{bundle.receipt_id}: CLINICAL SAFETY GATE FAILED "
                f"({bundle.manifest.critical_harm_count} critical harm failure(s), "
                f"max allowed {bundle.manifest.max_critical_harm_failures})"
            )

    baseline = loaded[0]
    if baseline_id:
        for b in loaded:
            if b.receipt_id == baseline_id or b.manifest.run_id == baseline_id:
                baseline = b
                break
    challenger = loaded[1] if len(loaded) > 1 else None

    triage_a = store.get_tags_for_receipt(baseline.receipt_id)
    triage_b = store.get_tags_for_receipt(challenger.receipt_id) if challenger else {}
    cand_map = {s.sample_id: s for s in challenger.samples} if challenger else {}

    all_tags: set[str] = set()
    sample_records: list[dict[str, Any]] = []
    for sa in baseline.samples:
        sb = cand_map.get(sa.sample_id)
        scores_a = flatten_sample_scores(sa)
        scores_b = flatten_sample_scores(sb) if sb else {}
        va = scores_a.get(primary_metric)
        vb = scores_b.get(primary_metric)
        rec_a = triage_a.get(sa.sample_id)
        rec_b = triage_b.get(sb.sample_id) if sb else None
        tags = sorted(
            set(rec_a.tags if rec_a else []) | set(rec_b.tags if rec_b else [])
        )
        all_tags.update(tags)
        note_parts = [n for n in (rec_a.note if rec_a else "", rec_b.note if rec_b else "") if n]
        resp_a = sa.raw_responses[0].text or "" if sa.raw_responses else ""
        trace_a = sa.raw_responses[0].reasoning_trace or "" if sa.raw_responses else ""
        trunc_a = any(r.thinking_truncated for r in sa.raw_responses)
        resp_b = sb.raw_responses[0].text or "" if (sb and sb.raw_responses) else ""
        trace_b = sb.raw_responses[0].reasoning_trace or "" if (sb and sb.raw_responses) else ""
        trunc_b = any(r.thinking_truncated for r in sb.raw_responses) if sb else False
        sample_records.append(
            {
                "sample_id": redact_secrets(sa.sample_id),
                "prompt": redact_secrets(sa.input_text),
                "target": redact_secrets(str(sa.target)),
                "score_a": va,
                "score_b": vb,
                "resp_a": redact_secrets(resp_a),
                "resp_b": redact_secrets(resp_b),
                "trace_a": redact_secrets(trace_a),
                "trace_b": redact_secrets(trace_b),
                "truncated": trunc_a or trunc_b,
                "tags": [redact_secrets(t) for t in tags],
                "note": redact_secrets(" | ".join(note_parts)),
            }
        )

    banner_html = ""
    if banner_reasons:
        reasons_li = "".join(f"<li>{_safe_text(r)}</li>" for r in banner_reasons)
        banner_html = (
            '<div class="audit-banner" role="alert">'
            "<strong>NON-REPORTABLE / AUDIT WARNING</strong>"
            f"<ul>{reasons_li}</ul>"
            "</div>"
        )

    table_rows_html: list[str] = []
    for r in table_res.rows:
        exp_badge = (
            ' <span class="badge badge-rose">EXPLORATORY</span>'
            if (not r.reportable or "selection_biased_metric_rerun" in r.audit_flags)
            else ""
        )
        safety_badge = (
            '<span class="badge badge-emerald">PASS</span>'
            if r.safety_gate_passed
            else f'<span class="badge badge-rose">FAIL ({r.critical_harm_count} crit)</span>'
        )
        status_badge = (
            '<span class="badge badge-amber">UNRESOLVED</span>'
            if r.unresolved
            else '<span class="badge badge-emerald">OK</span>'
        )
        if r.is_baseline:
            delta_s = "Baseline"
        elif r.delta_vs_baseline is not None:
            sign = "+" if r.delta_vs_baseline > 0 else ""
            if r.delta_ci_low is not None and r.delta_ci_high is not None:
                delta_s = (
                    f"{sign}{r.delta_vs_baseline * 100:.2f}% "
                    f"[{r.delta_ci_low * 100:.1f}%, {r.delta_ci_high * 100:.1f}%]"
                )
            else:
                delta_s = f"{sign}{r.delta_vs_baseline * 100:.2f}%"
        else:
            delta_s = "N/A"
        p_raw_s = f"{r.p_value_raw:.4f}" if r.p_value_raw is not None else "N/A"
        p_bh_s = f"{r.p_adj_bh:.4f}" if r.p_adj_bh is not None else "N/A"
        if r.multiplicity_flipped:
            p_bh_s += " (NS)"
        n_disp = (
            f"{r.n_samples} ({r.n_clusters} {r.cluster_by})"
            if (r.bootstrap_mode == "cluster" and r.n_clusters is not None and r.cluster_by)
            else str(r.n_samples)
        )
        lat_s = f"{r.median_latency_ms:.1f} ms" if r.median_latency_ms is not None else "N/A"
        table_rows_html.append(
            "<tr>"
            f"<td><code>{_safe_text(r.model_id)}</code> "
            f"({_safe_text(r.receipt_id)}){exp_badge}</td>"
            f"<td class=\"num\">{_safe_text(n_disp)}</td>"
            f"<td class=\"num\" data-sort=\"{r.score:.6f}\">{r.score * 100:.2f}% "
            f"[{r.ci_low * 100:.1f}%, {r.ci_high * 100:.1f}%]</td>"
            f"<td class=\"num\">{_safe_text(delta_s)}</td>"
            f"<td class=\"num\">{_safe_text(p_raw_s)}</td>"
            f"<td class=\"num\">{_safe_text(p_bh_s)}</td>"
            f"<td>{safety_badge}</td>"
            f"<td>{status_badge}</td>"
            f"<td class=\"num\">${r.total_cost_usd:.4f}</td>"
            f"<td class=\"num\">{_safe_text(lat_s)}</td>"
            "</tr>"
        )

    svg_chart = _build_inline_svg_chart(table_res.rows)
    extra_sections_html = ""
    cal_summaries = [
        (b, store.get_receipt_calibration_summary(b.receipt_id, b.samples, b.manifest))
        for b in loaded
    ]
    calibrated = [(b, c) for b, c in cal_summaries if c.n_graded > 0]
    if calibrated:
        cal_rows_html: list[str] = []
        for b, c in calibrated:
            ac1_s = f"{c.gwet_ac1:.3f}" if c.gwet_ac1 is not None else "N/A"
            sens_s = f"{c.sensitivity * 100:.1f}%" if c.sensitivity is not None else "N/A"
            spec_s = f"{c.specificity * 100:.1f}%" if c.specificity is not None else "N/A"
            if (
                c.rogan_gladen_accuracy is not None
                and c.rogan_gladen_ci_low is not None
                and c.rogan_gladen_ci_high is not None
            ):
                rg_s = (
                    f"{c.rogan_gladen_accuracy * 100:.1f}% "
                    f"[{c.rogan_gladen_ci_low * 100:.1f}%, {c.rogan_gladen_ci_high * 100:.1f}%]"
                )
            elif c.rogan_gladen_accuracy is not None:
                rg_s = f"{c.rogan_gladen_accuracy * 100:.1f}%"
            else:
                rg_s = "N/A"
            cal_rows_html.append(
                "<tr>"
                f"<td><code>{_safe_text(b.manifest.model_id)}</code> "
                f"({_safe_text(b.receipt_id)})</td>"
                f'<td class="num">{c.n_graded}</td>'
                f'<td class="num">{_safe_text(ac1_s)}</td>'
                f'<td class="num">{_safe_text(sens_s)} / {_safe_text(spec_s)}</td>'
                f'<td class="num">{_safe_text(rg_s)}</td>'
                f'<td class="num">{c.human_critical_harm_count}</td>'
                "</tr>"
            )
        extra_sections_html += (
            '<div class="card"><div class="card-hd">'
            "<span>Clinician Calibration &amp; Bias-Corrected Accuracy</span>"
            '<span style="color:var(--muted);font-size:13px;">Rogan-Gladen &amp; Gwet\'s AC1</span>'
            '</div><div style="overflow-x:auto;"><table><thead><tr>'
            '<th>Model / Run</th><th style="text-align:right;">Graded n</th>'
            '<th style="text-align:right;">Gwet AC1</th>'
            '<th style="text-align:right;">Sens / Spec</th>'
            '<th style="text-align:right;">Bias-Corr. Acc (95% CI)</th>'
            '<th style="text-align:right;">Human Crit. Harms</th>'
            f"</tr></thead><tbody>{''.join(cal_rows_html)}</tbody></table></div></div>"
        )

    subgroup_res = compute_subgroup_matrix(loaded, primary_metric, baseline_id=baseline.receipt_id)
    if subgroup_res.categories:
        cat_headers = "".join(
            f'<th style="text-align:right;">{_safe_text(cat)}</th>'
            for cat in subgroup_res.categories
        )
        sg_rows_html: list[str] = []
        for srow in subgroup_res.rows:
            cells_html: list[str] = []
            for cat in subgroup_res.categories:
                cell = srow.cells.get(cat)
                if cell is None:
                    cells_html.append('<td class="num">--</td>')
                else:
                    cells_html.append(
                        f'<td class="num">{cell.score * 100:.1f}% (n={cell.n})</td>'
                    )
            sg_rows_html.append(
                "<tr>"
                f"<td><code>{_safe_text(srow.model_id)}</code> ({_safe_text(srow.receipt_id)})</td>"
                f"{''.join(cells_html)}"
                "</tr>"
            )
        extra_sections_html += (
            '<div class="card"><div class="card-hd">'
            "<span>Subgroup Breakdown Heatmap</span>"
            '<span style="color:var(--muted);font-size:13px;">Field: '
            f"{_safe_text(subgroup_res.detected_field)}</span>"
            '</div><div style="overflow-x:auto;"><table><thead><tr>'
            f"<th>Model / Run</th>{cat_headers}"
            f"</tr></thead><tbody>{''.join(sg_rows_html)}</tbody></table></div></div>"
        )
    if ablation_mode and loaded:
        from eval_studio.stats.ablation import AblationArmInput, compute_harness_ablation

        arms = [
            AblationArmInput(receipt_id=b.receipt_id, manifest=b.manifest, samples=b.samples)
            for b in loaded
        ]
        abl = compute_harness_ablation(
            arms,
            baseline_id=baseline_id,
            metric=primary_metric,
            cluster_by=cluster_by or "auto",
        )
        abl_rows_list: list[str] = []
        for ar in abl.rows:
            f_txt = ", ".join(f"{k}={v}" for k, v in ar.varying_values.items()) or "baseline"
            d_txt = f"{ar.delta_vs_baseline:+.4f}" if ar.delta_vs_baseline is not None else "--"
            p_txt = f"{ar.p_adj_bh:.4f}" if ar.p_adj_bh is not None else "--"
            c_txt = f"${ar.cost_delta_usd:+.4f}" if ar.cost_delta_usd is not None else "--"
            abl_rows_list.append(
                "<tr>"
                f"<td>{_safe_text(ar.receipt_id)}</td>"
                f"<td>{_safe_text(f_txt)}</td>"
                f'<td class="num">{ar.score * 100:.2f}%</td>'
                f'<td class="num">{_safe_text(d_txt)}</td>'
                f'<td class="num">{_safe_text(p_txt)}</td>'
                f'<td class="num">{_safe_text(c_txt)}</td>'
                "</tr>"
            )
        abl_rows_html = "".join(abl_rows_list)
        extra_sections_html += (
            '<div class="card"><div class="card-hd"><span>Harness Ablation Matrix</span>'
            '<span style="color:var(--muted);font-size:13px;">'
            f"Model locked: {_safe_text(str(abl.model_locked))}</span>"
            '</div><div style="overflow-x:auto;"><table><thead><tr>'
            '<th>Arm</th><th>Varying Factors</th><th style="text-align:right;">Score</th>'
            '<th style="text-align:right;">Delta</th>'
            '<th style="text-align:right;">p (BH-FDR)</th>'
            '<th style="text-align:right;">Cost Delta</th>'
            f"</tr></thead><tbody>{abl_rows_html}</tbody></table></div></div>"
        )
    if gate_report is not None:
        verdict = "PASS" if getattr(gate_report, "passed", False) else "FAILED"
        chk_items = "".join(
            f"<li><strong>{_safe_text(c.name)}</strong> "
            f"[{'PASS' if c.passed else 'FAIL'}]: {_safe_text(c.message)}</li>"
            for c in getattr(gate_report, "checks", [])
        )
        extra_sections_html += (
            '<div class="card"><div class="card-hd">'
            f"<span>CI Regression Gate Verdict: {_safe_text(verdict)}</span></div>"
            f'<div class="card-bd"><ul>{chk_items}</ul></div></div>'
        )
    tag_options = "".join(
        f'<option value="{_safe_text(t)}">Tag: {_safe_text(t)}</option>'
        for t in sorted(all_tags)
    )
    embedded_json = _safe_json_for_script(sample_records)

    brand_svg = _build_inline_brand_mark_svg()

    return f"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Evaluation Studio Report - {_safe_text(primary_metric)}</title>
<style>
  :root {{
    --bg: #090d16; --surface: #0f1623; --elevated: #162033;
    --border: #1e293b; --text: #f1f5f9; --muted: #94a3b8;
    --cyan: #06b6d4; --emerald: #10b981; --amber: #f59e0b; --rose: #f43f5e;
  }}
  [data-theme="light"] {{
    --bg: #f8fafc; --surface: #ffffff; --elevated: #f1f5f9;
    --border: #cbd5e1; --text: #0f172a; --muted: #475569;
    --cyan: #0891b2; --emerald: #059669; --amber: #d97706; --rose: #e11d48;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; font-size: 14px;
    background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center;
    border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
    margin-bottom: 20px; overflow: hidden; }}
  .card-hd {{ padding: 12px 16px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; font-weight: 600; }}
  .card-bd {{ padding: 16px; }}
  .audit-banner {{ background: rgba(244,63,94,0.14); border: 1px solid var(--rose);
    color: var(--rose); padding: 12px 16px; border-radius: 6px; margin-bottom: 20px; }}
  .audit-banner ul {{ margin: 6px 0 0 18px; padding: 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); cursor: pointer; user-select: none; }}
  td.num {{ text-align: right; font-family: ui-monospace, monospace;
    font-variant-numeric: tabular-nums; }}
  code {{ font-family: ui-monospace, monospace; font-size: 13px; }}
  .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px;
    font-size: 12px; font-weight: 600; }}
  .badge-emerald {{ background: rgba(16,185,129,0.15); color: var(--emerald); }}
  .badge-amber {{ background: rgba(245,158,11,0.15); color: var(--amber); }}
  .badge-rose {{ background: rgba(244,63,94,0.15); color: var(--rose); }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  input, select, button {{ font: inherit; font-size: 13px; padding: 6px 10px; border-radius: 5px;
    border: 1px solid var(--border); background: var(--elevated); color: var(--text); }}
  button {{ cursor: pointer; }}
  details summary {{ cursor: pointer; color: var(--cyan); font-size: 13px; }}
  pre {{ white-space: pre-wrap; word-break: break-word; background: var(--elevated);
    padding: 8px; border-radius: 4px; font-family: ui-monospace, monospace; font-size: 12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div style="display:flex;align-items:center;gap:12px;">
      {brand_svg}
      <div>
        <h1 style="margin:0;font-size:22px;">Evaluation Studio Offline Report</h1>
        <div style="color:var(--muted);font-size:13px;">
          Primary metric: <code>{_safe_text(primary_metric)}</code>
        </div>
      </div>
    </div>
    <button id="themeBtn" type="button">Toggle Light / Dark</button>
  </div>
  {banner_html}
  <div class="card">
    <div class="card-hd">
      <span>Model Comparison Summary</span>
      <span style="color:var(--muted);font-size:13px;">Click headers to sort</span>
    </div>
    <div style="overflow-x:auto;">
      <table id="summaryTable">
        <thead>
          <tr>
            <th>Model / Run</th><th style="text-align:right;">n (Clusters)</th>
            <th style="text-align:right;">Score (95% CI)</th>
            <th style="text-align:right;">Delta (95% CI)</th>
            <th style="text-align:right;">p (raw)</th>
            <th style="text-align:right;">p (BH-FDR)</th>
            <th>Safety Gate</th><th>Status</th>
            <th style="text-align:right;">Cost</th><th style="text-align:right;">Med. Lat.</th>
          </tr>
        </thead>
        <tbody>{"".join(table_rows_html)}</tbody>
      </table>
    </div>
  </div>
  <div class="card">
    <div class="card-hd"><span>Score &amp; 95% CI Chart</span></div>
    <div class="card-bd">{svg_chart}</div>
  </div>
  {extra_sections_html}
  <div class="card">
    <div class="card-hd">
      <span>Interactive Sample &amp; Triage Inspector</span>
      <div class="controls">
        <select id="filterSel" aria-label="Triage filter">
          <option value="all">All Samples</option>
          <option value="model_a_won">Model A Won</option>
          <option value="model_b_won">Model B Won</option>
          <option value="disagreements">Disagreements</option>
          <option value="truncated">Truncated Thinking</option>
          {tag_options}
        </select>
        <input id="searchBox" type="search" placeholder="Search prompt, output, tag..." />
      </div>
    </div>
    <div id="sampleList" class="card-bd"></div>
  </div>
</div>
<script>
(function(){{
  var btn = document.getElementById("themeBtn");
  btn.addEventListener("click", function(){{
    var cur = document.documentElement.getAttribute("data-theme") || "dark";
    document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
  }});
  var rows = {embedded_json};
  var filterSel = document.getElementById("filterSel");
  var searchBox = document.getElementById("searchBox");
  var container = document.getElementById("sampleList");
  function esc(s){{
    var d = document.createElement("div");
    d.textContent = String(s == null ? "" : s);
    return d.innerHTML;
  }}
  function render(){{
    var f = filterSel.value;
    var q = (searchBox.value || "").toLowerCase().trim();
    var filtered = rows.filter(function(r){{
      var hasBoth = r.score_a != null && r.score_b != null;
      if (f === "model_a_won" && !(hasBoth && r.score_a > r.score_b)) return false;
      if (f === "model_b_won" && !(hasBoth && r.score_b > r.score_a)) return false;
      if (f === "disagreements" && !(hasBoth && r.score_a !== r.score_b)) return false;
      if (f === "truncated" && !r.truncated) return false;
      if (f !== "all" && f !== "model_a_won" && f !== "model_b_won"
          && f !== "disagreements" && f !== "truncated") {{
        if ((r.tags || []).indexOf(f) === -1) return false;
      }}
      if (q) {{
        var hay = [r.sample_id, r.prompt, r.target, r.resp_a, r.resp_b,
          (r.tags || []).join(" "), r.note].join(" ").toLowerCase();
        if (hay.indexOf(q) === -1) return false;
      }}
      return true;
    }});
    if (!filtered.length) {{
      container.innerHTML = "<div style='color:var(--muted)'>No matching samples.</div>";
      return;
    }}
    container.innerHTML = filtered.slice(0, 200).map(function(r){{
      var tagsHtml = (r.tags || []).map(function(t){{
        return "<span class='badge badge-amber'>" + esc(t) + "</span>";
      }}).join(" ");
      var traceHtml = r.trace_a
        ? "<details><summary>Model A reasoning trace</summary><pre>"
          + esc(r.trace_a) + "</pre></details>"
        : "";
      var traceBHtml = r.trace_b
        ? "<details><summary>Model B reasoning trace</summary><pre>"
          + esc(r.trace_b) + "</pre></details>"
        : "";
      var bRow = r.resp_b
        ? "<div><strong>Model B (" + esc(r.score_b) + "):</strong> <code>"
          + esc(r.resp_b) + "</code></div>"
        : "";
      var nRow = r.note
        ? "<div style='color:var(--muted);'><strong>Note:</strong> "
          + esc(r.note) + "</div>"
        : "";
      return "<div style='border:1px solid var(--border);border-radius:6px;"
        + "padding:12px;margin-bottom:10px;'>"
        + "<div style='display:flex;justify-content:space-between;gap:8px;margin-bottom:6px;'>"
        + "<code>" + esc(r.sample_id) + "</code><div>" + tagsHtml + "</div></div>"
        + "<div><strong>Prompt:</strong> " + esc(r.prompt) + "</div>"
        + "<div><strong>Target:</strong> <code>" + esc(r.target) + "</code></div>"
        + "<div><strong>Model A (" + esc(r.score_a) + "):</strong> <code>"
        + esc(r.resp_a) + "</code></div>"
        + bRow + nRow + traceHtml + traceBHtml + "</div>";
    }}).join("");
  }}
  filterSel.addEventListener("change", render);
  searchBox.addEventListener("input", render);
  render();
}})();
</script>
</body>
</html>
"""
