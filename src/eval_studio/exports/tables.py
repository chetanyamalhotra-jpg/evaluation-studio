"""Publication-ready Markdown and LaTeX (booktabs) comparison tables."""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from eval_studio.core.schema import ScoredSample
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.receipts.triage import flatten_sample_scores, sample_latency_ms
from eval_studio.stats.aggregation import mcnemar_test
from eval_studio.stats.bootstrap import paired_bootstrap_test
from eval_studio.stats.noise_floor import measure_noise_floor

_LATEX_MAP: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_RE = re.compile("|".join(re.escape(k) for k in _LATEX_MAP))


def escape_latex(text: str) -> str:
    """Escape all 10 LaTeX special characters in a single pass."""
    return _LATEX_RE.sub(lambda m: _LATEX_MAP[m.group(0)], text)


@dataclass(frozen=True)
class LoadedReceiptBundle:
    """Loaded receipt directory, manifest, and scored samples."""

    receipt_id: str
    receipt_dir: Path
    manifest: ReceiptManifest
    samples: list[ScoredSample]


@dataclass(frozen=True)
class TableRowData:
    """Structured row metrics for Markdown/LaTeX/HTML comparison tables."""

    receipt_id: str
    run_id: str
    model_id: str
    task_name: str
    metric: str
    n_samples: int
    score: float
    ci_low: float
    ci_high: float
    delta_vs_baseline: float | None
    mcnemar_p_value: float | None
    unresolved: bool
    total_cost_usd: float
    median_latency_ms: float | None
    reportable: bool
    audit_flags: list[str] = field(default_factory=list)
    is_baseline: bool = False


@dataclass(frozen=True)
class TableExportResult:
    """Rendered Markdown + booktabs LaTeX tables with audit warnings."""

    markdown: str
    latex: str
    warnings: list[str]
    included_receipt_ids: list[str]
    excluded_unreportable_ids: list[str]
    primary_metric: str
    rows: list[TableRowData]


def _extract_decision(sample: ScoredSample) -> str:
    for outputs in sample.filtered_responses.values():
        if outputs:
            return str(outputs[0]).strip()
    if sample.raw_responses:
        return (sample.raw_responses[0].text or "").strip()
    return ""


def _is_binary(vals: Sequence[float]) -> bool:
    return bool(vals) and all(v in (0.0, 1.0) for v in vals)


def load_receipts_for_export(
    receipt_dirs: Sequence[Path],
    *,
    include_unreportable: bool = False,
) -> tuple[list[LoadedReceiptBundle], list[str], list[str]]:
    """Load receipts, excluding `reportable=False` runs unless explicitly opted in."""
    if not receipt_dirs:
        raise ValueError("At least one receipt directory is required for export.")

    loaded: list[LoadedReceiptBundle] = []
    excluded_ids: list[str] = []
    warnings: list[str] = []

    for rdir in receipt_dirs:
        manifest_path = rdir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest.json in receipt directory: {rdir}")
        manifest = ReceiptManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        is_tainted = (not manifest.reportable) or (
            "selection_biased_metric_rerun" in manifest.audit_flags
        )
        if is_tainted and not include_unreportable:
            excluded_ids.append(rdir.name)
            continue
        if is_tainted and include_unreportable:
            warnings.append(
                f"Receipt '{rdir.name}' ({manifest.model_id}) is non-reportable "
                f"({', '.join(manifest.audit_flags) or 'selection_biased_metric_rerun'}) "
                "and is included strictly as [EXPLORATORY / SELECTION-BIASED]."
            )

        samples_path = rdir / "samples.jsonl"
        samples: list[ScoredSample] = []
        if samples_path.is_file():
            for line in samples_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    samples.append(ScoredSample.model_validate_json(stripped))
        loaded.append(
            LoadedReceiptBundle(
                receipt_id=rdir.name,
                receipt_dir=rdir,
                manifest=manifest,
                samples=samples,
            )
        )

    if excluded_ids:
        warnings.append(
            "Excluded non-reportable selection-biased receipt(s): " + ", ".join(excluded_ids)
        )
    if not loaded:
        raise ValueError(
            "No reportable receipts remain for export. "
            "Pass include_unreportable=True to include exploratory selection-biased runs."
        )
    return loaded, excluded_ids, warnings


def _pick_primary_metric(
    loaded: Sequence[LoadedReceiptBundle],
    requested_metrics: Sequence[str] | None,
) -> str:
    if requested_metrics:
        for m in requested_metrics:
            if any(m in b.manifest.metrics for b in loaded):
                return m
        return requested_metrics[0]
    first_metrics = loaded[0].manifest.metrics
    for preferred in (
        "exact_match",
        "clinical_normalized_match",
        "acc_norm",
        "acc",
        "acc_bytes",
        "llm_judge",
        "token_f1",
    ):
        if preferred in first_metrics:
            return preferred
    return next(iter(first_metrics.keys()), "exact_match")


def build_comparison_tables(
    receipt_dirs: Sequence[Path],
    *,
    baseline_id: str | None = None,
    metrics: Sequence[str] | None = None,
    include_unreportable: bool = False,
    bootstrap_iters: int = 1000,
) -> TableExportResult:
    """Build publication-ready Markdown and booktabs LaTeX comparison tables."""
    loaded, excluded_ids, warnings = load_receipts_for_export(
        receipt_dirs,
        include_unreportable=include_unreportable,
    )
    primary_metric = _pick_primary_metric(loaded, metrics)

    baseline = loaded[0]
    if baseline_id:
        for b in loaded:
            if b.receipt_id == baseline_id or b.manifest.run_id == baseline_id:
                baseline = b
                break

    base_by_id = {s.sample_id: s for s in baseline.samples}
    rows: list[TableRowData] = []

    for bundle in loaded:
        summary = bundle.manifest.metrics.get(primary_metric)
        val = summary.value if summary is not None else 0.0
        se = summary.stderr if (summary is not None and summary.stderr is not None) else 0.0
        ci_low = val - 1.96 * se
        ci_high = val + 1.96 * se
        n_samples = summary.n_samples if summary is not None else len(bundle.samples)
        unresolved = bool(summary.unresolved) if summary is not None else False

        lats = [
            lat
            for s in bundle.samples
            if (lat := sample_latency_ms(s)) is not None
        ]
        median_lat = float(statistics.median(lats)) if lats else None

        delta_val: float | None = None
        mcnemar_p: float | None = None
        is_base = bundle.receipt_id == baseline.receipt_id

        if not is_base:
            cand_by_id = {s.sample_id: s for s in bundle.samples}
            common_ids = [sid for sid in base_by_id if sid in cand_by_id]
            scores_a: list[float] = []
            scores_b: list[float] = []
            decs_a: list[str] = []
            decs_b: list[str] = []
            for sid in common_ids:
                ma = flatten_sample_scores(base_by_id[sid])
                mb = flatten_sample_scores(cand_by_id[sid])
                if primary_metric in ma and primary_metric in mb:
                    scores_a.append(ma[primary_metric])
                    scores_b.append(mb[primary_metric])
                    decs_a.append(_extract_decision(base_by_id[sid]))
                    decs_b.append(_extract_decision(cand_by_id[sid]))
            if scores_a:
                pb = paired_bootstrap_test(
                    scores_a,
                    scores_b,
                    bootstrap_iters=bootstrap_iters,
                )
                delta_val = pb.mean_delta
                if not pb.significant:
                    unresolved = True
                nf = measure_noise_floor(decs_a, decs_b, perturbation="model_comparison")
                if nf.flip_rate > 0.0 and abs(pb.mean_delta) < (nf.flip_rate * 0.25):
                    unresolved = True
                if _is_binary(scores_a) and _is_binary(scores_b):
                    mcnemar_p = mcnemar_test(scores_a, scores_b).p_value

        rows.append(
            TableRowData(
                receipt_id=bundle.receipt_id,
                run_id=bundle.manifest.run_id,
                model_id=redact_secrets(bundle.manifest.model_id),
                task_name=redact_secrets(bundle.manifest.task_name),
                metric=primary_metric,
                n_samples=n_samples,
                score=val,
                ci_low=ci_low,
                ci_high=ci_high,
                delta_vs_baseline=delta_val,
                mcnemar_p_value=mcnemar_p,
                unresolved=unresolved,
                total_cost_usd=bundle.manifest.total_cost_usd,
                median_latency_ms=median_lat,
                reportable=bundle.manifest.reportable,
                audit_flags=list(bundle.manifest.audit_flags),
                is_baseline=is_base,
            )
        )

    md_lines = [
        f"### Evaluation Comparison (`{primary_metric}`)",
        "",
        "| Model / Run | n | Score (95% CI) | Delta vs Baseline | "
        "McNemar p | Status | Cost (USD) | Median Latency |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |",
    ]
    any_exploratory = False
    for r in rows:
        is_exp = (not r.reportable) or ("selection_biased_metric_rerun" in r.audit_flags)
        if is_exp:
            any_exploratory = True
        tag_s = " [EXPLORATORY / SELECTION-BIASED]" if is_exp else ""
        label = f"`{r.model_id}` ({r.receipt_id}){tag_s}"
        score_s = f"{r.score * 100:.2f}% [{r.ci_low * 100:.1f}%, {r.ci_high * 100:.1f}%]"
        if r.is_baseline:
            delta_s = "Baseline"
        elif r.delta_vs_baseline is not None:
            sign = "+" if r.delta_vs_baseline > 0 else ""
            delta_s = f"{sign}{r.delta_vs_baseline * 100:.2f}%"
        else:
            delta_s = "N/A"
        p_s = f"{r.mcnemar_p_value:.4f}" if r.mcnemar_p_value is not None else "N/A"
        status_s = "UNRESOLVED" if r.unresolved else "ok"
        if is_exp:
            status_s = f"{status_s} (EXPLORATORY)"
        cost_s = f"${r.total_cost_usd:.4f}"
        lat_s = f"{r.median_latency_ms:.1f} ms" if r.median_latency_ms is not None else "N/A"
        md_lines.append(
            f"| {label} | {r.n_samples} | {score_s} | {delta_s} | "
            f"{p_s} | {status_s} | {cost_s} | {lat_s} |"
        )

    if any_exploratory:
        md_lines.extend(
            [
                "",
                "> **Footnote [EXPLORATORY / SELECTION-BIASED]:** One or more rows were produced "
                "via `--rerun-failed --failed-mode metric` (`reportable=false`) and must not be "
                "cited as unbiased benchmark results.",
            ]
        )
    markdown = redact_secrets("\n".join(md_lines) + "\n")

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{lrrrrlrr}",
        r"\toprule",
        (
            r"Model / Run & $n$ & "
            + escape_latex(primary_metric)
            + r" (95\% CI) & $\Delta$ & $p$ & Status & Cost (USD) & Med. Lat. \\"
        ),
        r"\midrule",
    ]
    for r in rows:
        is_exp = (not r.reportable) or ("selection_biased_metric_rerun" in r.audit_flags)
        exp_mark = r" \textbf{[EXPLORATORY / SELECTION-BIASED]}" if is_exp else ""
        label_tex = escape_latex(f"{r.model_id} ({r.receipt_id})") + exp_mark
        score_tex = (
            f"{r.score * 100:.2f}\\% "
            f"[{r.ci_low * 100:.1f}\\%, {r.ci_high * 100:.1f}\\%]"
        )
        if r.is_baseline:
            delta_tex = "Baseline"
        elif r.delta_vs_baseline is not None:
            sign = "+" if r.delta_vs_baseline > 0 else ""
            delta_tex = f"{sign}{r.delta_vs_baseline * 100:.2f}\\%"
        else:
            delta_tex = "N/A"
        p_tex = f"{r.mcnemar_p_value:.4f}" if r.mcnemar_p_value is not None else "N/A"
        status_tex = "UNRESOLVED" if r.unresolved else "ok"
        cost_tex = f"\\${r.total_cost_usd:.4f}"
        lat_tex = f"{r.median_latency_ms:.1f} ms" if r.median_latency_ms is not None else "N/A"
        tex_lines.append(
            f"{label_tex} & {r.n_samples} & {score_tex} & {delta_tex} & "
            f"{p_tex} & {status_tex} & {cost_tex} & {lat_tex} \\\\"
        )

    tex_lines.append(r"\bottomrule")
    if any_exploratory:
        tex_lines.append(
            r"\multicolumn{8}{l}{\footnotesize \textbf{EXPLORATORY / SELECTION-BIASED:} "
            r"Includes non-reportable metric-mode rerun receipt(s).} \\"
        )
    tex_lines.extend(
        [
            r"\end{tabular}",
            r"\caption{Evaluation Studio comparison for "
            + escape_latex(primary_metric)
            + r".}",
            r"\end{table}",
        ]
    )
    latex = redact_secrets("\n".join(tex_lines) + "\n")

    return TableExportResult(
        markdown=markdown,
        latex=latex,
        warnings=warnings,
        included_receipt_ids=[b.receipt_id for b in loaded],
        excluded_unreportable_ids=excluded_ids,
        primary_metric=primary_metric,
        rows=rows,
    )
