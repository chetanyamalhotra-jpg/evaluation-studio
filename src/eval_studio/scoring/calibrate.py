"""Judge calibration rigor: Cohen's kappa, Gwet's AC1, Krippendorff's alpha, Rogan-Gladen."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass(frozen=True)
class CalibrationReport:
    """Agreement & bias-correction report between automated judge(s) and human gold labels."""

    n_samples: int
    cohens_kappa: float
    raw_agreement: float
    passed_threshold: bool
    threshold: float
    gwets_ac1: float = 0.0
    krippendorffs_alpha: float | None = None
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    sensitivity: float | None = None
    sensitivity_ci: tuple[float, float] | None = None
    specificity: float | None = None
    specificity_ci: tuple[float, float] | None = None
    rogan_gladen_accuracy: float | None = None
    rogan_gladen_ci: tuple[float, float] | None = None
    warnings: list[str] = field(default_factory=list)


def cohens_kappa(
    judge_labels: Sequence[str | int],
    human_labels: Sequence[str | int],
) -> float:
    """Compute unweighted Cohen's kappa between two equal-length label sequences."""
    if not judge_labels or len(judge_labels) != len(human_labels):
        raise ValueError("judge_labels and human_labels must be non-empty and equal length.")
    n = len(judge_labels)
    categories = sorted(set(judge_labels) | set(human_labels), key=str)
    p_o = sum(1 for j, h in zip(judge_labels, human_labels, strict=True) if j == h) / n
    p_e = sum(
        (sum(1 for j in judge_labels if j == c) / n)
        * (sum(1 for h in human_labels if h == c) / n)
        for c in categories
    )
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def gwets_ac1(
    labels_a: Sequence[str | int],
    labels_b: Sequence[str | int],
) -> float:
    """Compute Gwet's AC1 agreement coefficient (robust to high prevalence skew)."""
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must be non-empty and equal length.")
    n = len(labels_a)
    categories = sorted(set(labels_a) | set(labels_b), key=str)
    q = len(categories)
    p_o = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    if q <= 1:
        return 1.0 if p_o == 1.0 else 0.0
    pi_k = [
        (sum(1 for a in labels_a if a == c) + sum(1 for b in labels_b if b == c)) / (2.0 * n)
        for c in categories
    ]
    p_e = sum(pk * (1.0 - pk) for pk in pi_k) / (q - 1)
    if p_e >= 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def krippendorffs_alpha(
    ratings_matrix: Sequence[Sequence[str | int | float | None]],
    *,
    level: Literal["nominal", "interval"] = "nominal",
) -> float | None:
    """Compute Krippendorff's alpha for 2+ raters with optional None missing values.

    `ratings_matrix` is `n_raters x n_items`.
    """
    if not ratings_matrix or len(ratings_matrix) < 2:
        raise ValueError("ratings_matrix requires at least 2 raters.")
    n_items = len(ratings_matrix[0])
    if any(len(row) != n_items for row in ratings_matrix):
        raise ValueError("All rater rows in ratings_matrix must have equal length.")

    # Collect per-item non-missing ratings (need >=2 raters per item to form pairs)
    unit_vals: list[list[str | int | float]] = []
    all_vals: list[str | int | float] = []
    for item_idx in range(n_items):
        vals: list[str | int | float] = []
        for row in ratings_matrix:
            cell = row[item_idx]
            if cell is not None:
                vals.append(cell)
        if len(vals) >= 2:
            unit_vals.append(vals)
            all_vals.extend(vals)

    n_total = len(all_vals)
    if n_total < 2 or not unit_vals:
        return None

    def _delta_sq(u: str | int | float, v: str | int | float) -> float:
        if level == "interval":
            return float(u - v) ** 2  # type: ignore[operator]
        return 0.0 if u == v else 1.0

    # Observed disagreement D_o
    d_o_num = 0.0
    for vals in unit_vals:
        m_u = len(vals)
        pair_sum = 0.0
        for i in range(m_u):
            for j in range(i + 1, m_u):
                pair_sum += _delta_sq(vals[i], vals[j])
        d_o_num += (2.0 * pair_sum) / (m_u - 1)
    d_o = d_o_num / n_total

    # Expected disagreement D_e
    d_e_num = 0.0
    for i in range(n_total):
        for j in range(i + 1, n_total):
            d_e_num += _delta_sq(all_vals[i], all_vals[j])
    d_e = (2.0 * d_e_num) / (n_total * (n_total - 1))

    if d_e == 0.0:
        return 1.0 if d_o == 0.0 else 0.0
    return 1.0 - (d_o / d_e)


def wilson_ci(
    successes: int,
    n: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float] | None:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return None
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _infer_positive_label(labels: Sequence[str | int]) -> str | int | None:
    str_vals = {str(v).strip().lower(): v for v in labels}
    for cand in ("1", "true", "yes", "pass", "passed", "positive", "correct"):
        if cand in str_vals:
            return str_vals[cand]
    unique = sorted(set(labels), key=str)
    if len(unique) == 2:
        return unique[1]
    return None


def _is_binary_domain(labels_a: Sequence[str | int], labels_b: Sequence[str | int]) -> bool:
    return len(set(labels_a) | set(labels_b)) <= 2


def compute_calibration_report(
    judge_labels: Sequence[str | int],
    human_labels: Sequence[str | int],
    *,
    threshold: float = 0.40,
    observed_pass_rate: float | None = None,
    positive_label: str | int | None = None,
    multi_rater_matrix: Sequence[Sequence[str | int | float | None]] | None = None,
) -> CalibrationReport:
    """Compute kappa, Gwet's AC1, Krippendorff's alpha, TPR/TNR, and Rogan-Gladen accuracy."""
    if not judge_labels or len(judge_labels) != len(human_labels):
        raise ValueError("judge_labels and human_labels must be non-empty and equal length.")

    n = len(judge_labels)
    kappa = cohens_kappa(judge_labels, human_labels)
    ac1 = gwets_ac1(judge_labels, human_labels)
    raw_agree = sum(
        1 for j, h in zip(judge_labels, human_labels, strict=True) if j == h
    ) / n
    matrix: Sequence[Sequence[str | int | float | None]] = (
        multi_rater_matrix if multi_rater_matrix is not None else [judge_labels, human_labels]
    )
    alpha = krippendorffs_alpha(matrix, level="nominal")

    warnings: list[str] = []
    if n < 30:
        warnings.append(f"Small calibration sample size (n={n} < 30); intervals are wide.")
    if abs(ac1 - kappa) >= 0.20:
        warnings.append(
            f"Prevalence skew detected: Gwet's AC1 ({ac1:.3f}) diverges from "
            f"Cohen's kappa ({kappa:.3f})."
        )

    tp = fp = tn = fn = 0
    sens: float | None = None
    spec: float | None = None
    sens_ci: tuple[float, float] | None = None
    spec_ci: tuple[float, float] | None = None
    rg_acc: float | None = None
    rg_ci: tuple[float, float] | None = None

    if _is_binary_domain(judge_labels, human_labels):
        pos = positive_label if positive_label is not None else _infer_positive_label(
            list(human_labels) + list(judge_labels)
        )
        if pos is not None:
            for j, h in zip(judge_labels, human_labels, strict=True):
                j_pos = j == pos
                h_pos = h == pos
                if j_pos and h_pos:
                    tp += 1
                elif j_pos and not h_pos:
                    fp += 1
                elif not j_pos and not h_pos:
                    tn += 1
                else:
                    fn += 1

            n_pos = tp + fn
            n_neg = tn + fp
            sens = (tp / n_pos) if n_pos > 0 else None
            spec = (tn / n_neg) if n_neg > 0 else None
            sens_ci = wilson_ci(tp, n_pos)
            spec_ci = wilson_ci(tn, n_neg)

            p_obs = (
                float(observed_pass_rate)
                if observed_pass_rate is not None
                else ((tp + fp) / n)
            )
            if sens is not None and spec is not None:
                denom = sens + spec - 1.0
                if denom <= 0.0:
                    warnings.append(
                        "Rogan-Gladen estimator is undefined/degenerate because "
                        f"sensitivity + specificity = {sens + spec:.3f} <= 1.0."
                    )
                else:
                    raw_theta = (p_obs + spec - 1.0) / denom
                    rg_acc = max(0.0, min(1.0, raw_theta))
                    if sens_ci is not None and spec_ci is not None:
                        cand_thetas: list[float] = []
                        for s_bound in sens_ci:
                            for sp_bound in spec_ci:
                                d_b = s_bound + sp_bound - 1.0
                                if d_b > 0.05:
                                    cand_thetas.append(
                                        max(0.0, min(1.0, (p_obs + sp_bound - 1.0) / d_b))
                                    )
                        if cand_thetas:
                            rg_ci = (min(cand_thetas), max(cand_thetas))

    return CalibrationReport(
        n_samples=n,
        cohens_kappa=kappa,
        raw_agreement=raw_agree,
        passed_threshold=(kappa + 1e-12) >= threshold,
        threshold=threshold,
        gwets_ac1=ac1,
        krippendorffs_alpha=alpha,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        sensitivity=sens,
        sensitivity_ci=sens_ci,
        specificity=spec,
        specificity_ci=spec_ci,
        rogan_gladen_accuracy=rg_acc,
        rogan_gladen_ci=rg_ci,
        warnings=warnings,
    )


def calibrate_judge_file(path: Path, *, threshold: float = 0.40) -> CalibrationReport:
    """Load judge vs. human labels from JSONL and compute full calibration report."""
    if not path.is_file():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    judge_labels: list[str | int] = []
    human_labels: list[str | int] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "judge_label" not in row or "human_label" not in row:
            raise ValueError("Calibration JSONL rows must contain 'judge_label' and 'human_label'.")
        judge_labels.append(row["judge_label"])
        human_labels.append(row["human_label"])
    if not judge_labels:
        raise ValueError("Calibration file contains no labeled rows.")
    return compute_calibration_report(judge_labels, human_labels, threshold=threshold)
