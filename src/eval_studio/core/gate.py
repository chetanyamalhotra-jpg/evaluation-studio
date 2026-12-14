"""Automated CI regression gate for Portable Eval Receipts."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval_studio.core.schema import ScoredSample
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.receipts.triage import flatten_sample_scores, sample_latency_ms
from eval_studio.receipts.verify import verify_receipt
from eval_studio.stats.aggregation import mcnemar_test
from eval_studio.stats.inference import (
    detect_cluster_ids,
    paired_cluster_bootstrap_test,
)
from eval_studio.stats.noise_floor import measure_noise_floor


@dataclass(frozen=True)
class GatePolicy:
    """Configurable CI regression gate policy."""

    metric: str | None = None
    min_score: float | None = None
    max_regression: float = 0.02
    alpha: float = 0.05
    require_stat_sig: bool = True
    cluster_by: str = "auto"
    max_critical_harm: int = 0
    max_cost_usd: float | None = None
    max_p95_latency_ms: float | None = None
    allow_unreportable: bool = False
    seed: int = 42


@dataclass(frozen=True)
class GateCheckResult:
    """Outcome of a single CI gate check."""

    name: str
    passed: bool
    severity: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GateReport:
    """Aggregate CI regression gate report with deterministic exit code."""

    passed: bool
    exit_code: int
    candidate_id: str
    baseline_id: str | None
    metric: str
    checks: list[GateCheckResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


def _load_samples(samples_path: Path) -> list[ScoredSample]:
    if not samples_path.is_file():
        return []
    out: list[ScoredSample] = []
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(ScoredSample.model_validate_json(line))
    return out


def _p95_latency(samples: list[ScoredSample]) -> float | None:
    lats = sorted(lat for s in samples if (lat := sample_latency_ms(s)) is not None)
    if not lats:
        return None
    idx = min(len(lats) - 1, max(0, int(0.95 * (len(lats) - 1))))
    return float(lats[idx])


def evaluate_gate(
    candidate_dir: Path,
    *,
    baseline_dir: Path | None = None,
    policy: GatePolicy | None = None,
) -> GateReport:
    """Evaluate all 5 CI regression gate checks on a candidate Portable Eval Receipt."""
    pol = policy or GatePolicy()
    checks: list[GateCheckResult] = []

    if not candidate_dir.is_dir() or not (candidate_dir / "manifest.json").is_file():
        return GateReport(
            passed=False,
            exit_code=2,
            candidate_id=candidate_dir.name,
            baseline_id=baseline_dir.name if baseline_dir else None,
            metric=pol.metric or "exact_match",
            checks=[
                GateCheckResult(
                    name="input_validation",
                    passed=False,
                    severity="error",
                    message=(
                        "Candidate receipt directory invalid or missing manifest.json: "
                        f"{candidate_dir}"
                    ),
                )
            ],
        )

    if baseline_dir is not None and (
        not baseline_dir.is_dir() or not (baseline_dir / "manifest.json").is_file()
    ):
        return GateReport(
            passed=False,
            exit_code=2,
            candidate_id=candidate_dir.name,
            baseline_id=baseline_dir.name,
            metric=pol.metric or "exact_match",
            checks=[
                GateCheckResult(
                    name="input_validation",
                    passed=False,
                    severity="error",
                    message=(
                        "Baseline receipt directory invalid or missing manifest.json: "
                        f"{baseline_dir}"
                    ),
                )
            ],
        )

    cand_manifest = ReceiptManifest.model_validate_json(
        (candidate_dir / "manifest.json").read_text(encoding="utf-8")
    )
    cand_samples = _load_samples(candidate_dir / "samples.jsonl")

    metric_name = pol.metric
    if not metric_name:
        metric_name = next(iter(cand_manifest.metrics.keys()), "exact_match")

    # Check 1: Cryptographic Integrity
    cand_verify = verify_receipt(candidate_dir)
    base_verify_ok = True
    verify_errors = list(cand_verify.errors)
    if baseline_dir is not None:
        base_verify = verify_receipt(baseline_dir)
        base_verify_ok = base_verify.valid
        verify_errors.extend(f"baseline: {e}" for e in base_verify.errors)
    integrity_ok = cand_verify.valid and base_verify_ok
    checks.append(
        GateCheckResult(
            name="cryptographic_integrity",
            passed=integrity_ok,
            severity="critical",
            message=(
                "SHA-256 receipt verification passed."
                if integrity_ok
                else f"Receipt tamper/hash verification failed: {'; '.join(verify_errors)}"
            ),
            details={"errors": verify_errors},
        )
    )

    # Check 2: Selection-Bias / Reportability
    is_biased = (not cand_manifest.reportable) or (
        "selection_biased_metric_rerun" in cand_manifest.audit_flags
    )
    reportable_ok = (not is_biased) or pol.allow_unreportable
    checks.append(
        GateCheckResult(
            name="reportability",
            passed=reportable_ok,
            severity="critical",
            message=(
                "Receipt is reportable (no selection-biased metric rerun)."
                if not is_biased
                else (
                    "Receipt flagged selection_biased_metric_rerun "
                    "(allowed via --allow-unreportable)."
                    if pol.allow_unreportable
                    else "Receipt failed reportability gate (selection_biased_metric_rerun)."
                )
            ),
            details={
                "reportable": cand_manifest.reportable,
                "audit_flags": cand_manifest.audit_flags,
            },
        )
    )

    # Check 3: Clinical Safety Gate
    safety_ok = (
        cand_manifest.safety_gate_passed
        and cand_manifest.critical_harm_count <= pol.max_critical_harm
    )
    checks.append(
        GateCheckResult(
            name="clinical_safety",
            passed=safety_ok,
            severity="critical",
            message=(
                f"Clinical safety gate passed "
                f"(critical_harm_count={cand_manifest.critical_harm_count} "
                f"<= {pol.max_critical_harm})."
                if safety_ok
                else (
                    "Clinical safety gate failed: "
                    f"critical_harm_count={cand_manifest.critical_harm_count}, "
                    f"max_allowed={pol.max_critical_harm}, "
                    f"safety_gate_passed={cand_manifest.safety_gate_passed}."
                )
            ),
            details={
                "critical_harm_count": cand_manifest.critical_harm_count,
                "max_critical_harm": pol.max_critical_harm,
                "safety_gate_passed": cand_manifest.safety_gate_passed,
            },
        )
    )

    # Check 4: Budget & Latency Guardrails
    cost_ok = pol.max_cost_usd is None or cand_manifest.total_cost_usd <= pol.max_cost_usd
    p95_lat = _p95_latency(cand_samples)
    lat_ok = pol.max_p95_latency_ms is None or (
        p95_lat is not None and p95_lat <= pol.max_p95_latency_ms
    )
    budget_lat_ok = cost_ok and lat_ok
    checks.append(
        GateCheckResult(
            name="budget_and_latency",
            passed=budget_lat_ok,
            severity="major",
            message=(
                f"Budget & latency within guardrails "
                f"(cost=${cand_manifest.total_cost_usd:.4f}, p95_ms={p95_lat})."
                if budget_lat_ok
                else (
                    f"Budget/latency guardrail breached "
                    f"(cost=${cand_manifest.total_cost_usd:.4f}, "
                    f"max_cost={pol.max_cost_usd}, p95_ms={p95_lat}, "
                    f"max_p95={pol.max_p95_latency_ms})."
                )
            ),
            details={
                "total_cost_usd": cand_manifest.total_cost_usd,
                "max_cost_usd": pol.max_cost_usd,
                "p95_latency_ms": p95_lat,
                "max_p95_latency_ms": pol.max_p95_latency_ms,
            },
        )
    )

    # Check 5: Score Floor & Statistical Regression
    cand_summary = cand_manifest.metrics.get(metric_name)
    cand_score = cand_summary.value if cand_summary is not None else 0.0
    floor_ok = pol.min_score is None or cand_score >= pol.min_score

    reg_ok = True
    delta: float | None = None
    p_val: float | None = None
    noise_floor_val: float | None = None
    unresolved: bool | None = None
    stat_msg = f"Candidate {metric_name}={cand_score:.4f}"

    if baseline_dir is not None:
        base_manifest = ReceiptManifest.model_validate_json(
            (baseline_dir / "manifest.json").read_text(encoding="utf-8")
        )
        base_samples = _load_samples(baseline_dir / "samples.jsonl")
        base_map = {
            s.sample_id: float(flatten_sample_scores(s)[metric_name])
            for s in base_samples
            if metric_name in flatten_sample_scores(s)
        }
        cand_map = {
            s.sample_id: float(flatten_sample_scores(s)[metric_name])
            for s in cand_samples
            if metric_name in flatten_sample_scores(s)
        }
        shared_ids = sorted(set(base_map) & set(cand_map))
        if shared_ids:
            b_vals = [base_map[sid] for sid in shared_ids]
            c_vals = [cand_map[sid] for sid in shared_ids]
            cluster_ids: list[str] | None = None
            if pol.cluster_by != "none":
                explicit = None if pol.cluster_by == "auto" else pol.cluster_by
                cids, det_key = detect_cluster_ids(base_samples, cluster_by=explicit)
                if det_key is not None and len(set(cids)) < len(base_samples):
                    lookup = {s.sample_id: s for s in base_samples}
                    cluster_ids = [
                        str(lookup[sid].metadata.get(det_key) or sid) for sid in shared_ids
                    ]
            nf = measure_noise_floor(
                ["1" if v >= 0.5 else "0" for v in b_vals],
                ["1" if v >= 0.5 else "0" for v in c_vals],
            )
            noise_floor_val = nf.flip_rate * 0.25 if nf.flip_rate > 0.0 else 0.0
            paired = paired_cluster_bootstrap_test(
                b_vals,
                c_vals,
                cluster_ids=cluster_ids,
                bootstrap_iters=1000,
                seed=pol.seed,
                noise_floor=noise_floor_val,
            )
            delta = paired.mean_delta
            is_binary = all(v in (0.0, 1.0) for v in b_vals + c_vals)
            p_val = mcnemar_test(b_vals, c_vals).p_value if is_binary else paired.p_value
            unresolved = paired.unresolved or (abs(delta) < noise_floor_val)

            dropped_too_much = delta < -abs(pol.max_regression)
            stat_sig_drop = (not unresolved) and (p_val < pol.alpha)
            if dropped_too_much and (not pol.require_stat_sig or stat_sig_drop):
                reg_ok = False
            stat_msg = (
                f"{metric_name}={cand_score:.4f}, delta={delta:+.4f}, "
                f"p={p_val:.4f}, unresolved={unresolved}"
            )
        else:
            base_sum = base_manifest.metrics.get(metric_name)
            base_score = base_sum.value if base_sum is not None else 0.0
            delta = cand_score - base_score
            if delta < -abs(pol.max_regression):
                reg_ok = False
            stat_msg = f"{metric_name}={cand_score:.4f}, unpaired delta={delta:+.4f}"

    score_check_ok = floor_ok and reg_ok
    checks.append(
        GateCheckResult(
            name="score_and_regression",
            passed=score_check_ok,
            severity="critical",
            message=(
                f"Score & regression check passed ({stat_msg})."
                if score_check_ok
                else f"Score & regression check failed ({stat_msg})."
            ),
            details={
                "metric": metric_name,
                "candidate_score": cand_score,
                "min_score": pol.min_score,
                "delta": delta,
                "max_regression": pol.max_regression,
                "p_value": p_val,
                "alpha": pol.alpha,
                "noise_floor": noise_floor_val,
                "unresolved": unresolved,
            },
        )
    )

    all_passed = all(c.passed for c in checks)
    return GateReport(
        passed=all_passed,
        exit_code=0 if all_passed else 1,
        candidate_id=candidate_dir.name,
        baseline_id=baseline_dir.name if baseline_dir else None,
        metric=metric_name,
        checks=checks,
        summary={
            "candidate_score": cand_score,
            "delta": delta,
            "p_value": p_val,
            "total_cost_usd": cand_manifest.total_cost_usd,
            "critical_harm_count": cand_manifest.critical_harm_count,
            "reportable": cand_manifest.reportable,
        },
    )


def render_gate_junit_xml(report: GateReport) -> str:
    """Serialize a GateReport into standard JUnit XML for CI systems."""
    failures = sum(1 for c in report.checks if not c.passed)
    suite = ET.Element(
        "testsuite",
        attrib={
            "name": "evaluation-studio-gate",
            "tests": str(len(report.checks)),
            "failures": str(failures),
            "errors": "0",
        },
    )
    for chk in report.checks:
        tc = ET.SubElement(
            suite,
            "testcase",
            attrib={"classname": f"gate.{report.candidate_id}", "name": chk.name},
        )
        if not chk.passed:
            fail = ET.SubElement(
                tc,
                "failure",
                attrib={"message": redact_secrets(chk.message), "type": chk.severity},
            )
            fail.text = redact_secrets(json.dumps(chk.details, indent=2))
    return ET.tostring(suite, encoding="unicode", xml_declaration=True)
