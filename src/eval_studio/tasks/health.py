"""Pre-flight dataset health analysis and smart CSV/JSONL column auto-mapping."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from eval_studio.core.schema import Sample, TaskSpec
from eval_studio.gateway.secrets import redact_object
from eval_studio.stats.inference import DEFAULT_CLUSTER_KEYS
from eval_studio.tasks.loader import load_samples, load_task_spec
from eval_studio.tasks.templates import render_sandboxed_template

_CLINICAL_UNIT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:mg/dL|mmol/L|mEq/L|U/L|mmHg|mcg|ug|mg|kg|mL|IU|bpm|g|L)\b|"
    r"\b\d+(?:\.\d+)?\s*%)",
    re.IGNORECASE,
)

_PROMPT_COL_CANDIDATES = (
    "input_text",
    "prompt",
    "question",
    "query",
    "text",
    "instruction",
    "case",
)
_REF_COL_CANDIDATES = (
    "target",
    "answer",
    "reference",
    "reference_answer",
    "gold",
    "label",
    "ground_truth",
)
_CHOICES_COL_CANDIDATES = ("choices", "options", "candidates")
_CLUSTER_COL_CANDIDATES = ("cluster_id", "paper_id", "case_id", "vignette_id", "patient_id")
_CATEGORY_COL_CANDIDATES = ("category", "domain", "specialty", "section", "type")


class PromptLengthStats(BaseModel):
    """Estimated token-length distribution across task prompts."""

    min_tokens: int = 0
    median_tokens: int = 0
    p95_tokens: int = 0
    max_tokens: int = 0


class ClusterHealthSummary(BaseModel):
    """Detected cluster structure for cluster-bootstrap variance estimation."""

    detected_cluster_field: str | None = None
    n_clusters: int = 0
    clustered: bool = False


class TaskHealthReport(BaseModel):
    """Pre-flight dataset quality, imbalance, cluster, and clinical-unit diagnostics."""

    total_samples: int
    duplicate_prompt_count: int = 0
    duplicate_sample_ids: list[str] = Field(default_factory=list)
    empty_reference_count: int = 0
    empty_prompt_count: int = 0
    prompt_length_stats: PromptLengthStats = Field(default_factory=PromptLengthStats)
    context_limit_warning: bool = False
    choice_balance: dict[str, float] = Field(default_factory=dict)
    choice_imbalance_warning: bool = False
    cluster_summary: ClusterHealthSummary = Field(default_factory=ClusterHealthSummary)
    unit_bearing_reference_count: int = 0
    recommend_clinical_normalize: bool = False
    warnings: list[str] = Field(default_factory=list)


class ColumnInspectionResult(BaseModel):
    """Auto-detected column mappings and 5-row preview for uploaded CSV/JSONL."""

    filename: str
    headers: list[str] = Field(default_factory=list)
    prompt_col: str | None = None
    reference_col: str | None = None
    choices_col: str | None = None
    cluster_id_col: str | None = None
    category_col: str | None = None
    preview_rows: list[dict[str, Any]] = Field(default_factory=list)
    total_previewed: int = 0


def _estimate_tokens(text: str) -> int:
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, round(len(stripped) / 4))


def _percentile(sorted_vals: Sequence[int], pct: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, max(0, math.ceil(pct * len(sorted_vals)) - 1))
    return int(sorted_vals[idx])


def analyze_samples_health(samples: Sequence[Sample]) -> TaskHealthReport:
    """Compute pre-flight dataset health metrics directly from normalized samples."""
    total = len(samples)
    if total == 0:
        return TaskHealthReport(
            total_samples=0,
            warnings=["Dataset contains 0 samples."],
        )

    seen_hashes: set[str] = set()
    duplicate_ids: list[str] = []
    duplicate_count = 0
    empty_ref = 0
    empty_prompt = 0
    token_lengths: list[int] = []
    unit_bearing_refs = 0

    choice_counts: dict[str, int] = {}
    choice_total = 0

    for sample in samples:
        prompt_norm = " ".join(sample.input_text.strip().casefold().split())
        if not prompt_norm:
            empty_prompt += 1
        else:
            p_hash = hashlib.sha256(prompt_norm.encode("utf-8")).hexdigest()
            if p_hash in seen_hashes:
                duplicate_count += 1
                if len(duplicate_ids) < 10:
                    duplicate_ids.append(sample.sample_id)
            else:
                seen_hashes.add(p_hash)

        ref_raw = sample.target
        if isinstance(ref_raw, list):
            ref_text = " ".join(str(x) for x in ref_raw).strip()
        else:
            ref_text = str(ref_raw).strip()
        if not ref_text:
            empty_ref += 1
        elif _CLINICAL_UNIT_RE.search(ref_text):
            unit_bearing_refs += 1

        token_lengths.append(_estimate_tokens(sample.input_text))

        if sample.choices:
            choice_total += 1
            norm_t = ref_text.casefold()
            matched_opt: str | None = None
            for idx, ch in enumerate(sample.choices):
                letter = chr(ord("A") + idx) if idx < 26 else f"opt_{idx + 1}"
                if norm_t == ch.strip().casefold() or norm_t == letter.casefold():
                    matched_opt = letter
                    break
            key = matched_opt or (ref_text[:16] if ref_text else "unknown")
            choice_counts[key] = choice_counts.get(key, 0) + 1

    sorted_lens = sorted(token_lengths)
    mid = len(sorted_lens) // 2
    median_tok = (
        sorted_lens[mid]
        if len(sorted_lens) % 2 == 1
        else round((sorted_lens[mid - 1] + sorted_lens[mid]) / 2)
    )
    p95_tok = _percentile(sorted_lens, 0.95)
    len_stats = PromptLengthStats(
        min_tokens=sorted_lens[0],
        median_tokens=median_tok,
        p95_tokens=p95_tok,
        max_tokens=sorted_lens[-1],
    )
    ctx_warning = p95_tok > 3000

    choice_balance: dict[str, float] = {}
    choice_imbalance = False
    if choice_total > 0 and choice_counts:
        choice_balance = {
            k: round(v / choice_total, 4) for k, v in sorted(choice_counts.items())
        }
        if len(choice_balance) >= 2 and max(choice_balance.values()) > 0.45:
            choice_imbalance = True

    detected_field: str | None = None
    cluster_vals: list[str] = []
    for key in DEFAULT_CLUSTER_KEYS:
        vals = [
            str(s.metadata[key]).strip()
            for s in samples
            if str(s.metadata.get(key, "")).strip()
        ]
        if vals:
            detected_field = key
            cluster_vals = [
                str(s.metadata.get(key) or s.sample_id).strip() for s in samples
            ]
            break
    n_clusters = len(set(cluster_vals)) if detected_field else total
    clustered = bool(detected_field is not None and n_clusters < total)

    warnings: list[str] = []
    if duplicate_count > 0:
        warnings.append(f"{duplicate_count} duplicate prompt(s) detected.")
    if empty_ref > 0:
        warnings.append(f"{empty_ref} sample(s) have empty reference targets.")
    if empty_prompt > 0:
        warnings.append(f"{empty_prompt} sample(s) have empty prompt text.")
    if ctx_warning:
        warnings.append(f"P95 prompt length ({p95_tok} est. tokens) exceeds 3000 tokens.")
    elif len_stats.max_tokens > 3000:
        outlier_count = sum(1 for tok in token_lengths if tok > 3000)
        warnings.append(
            f"{outlier_count} outlier prompt(s) exceed 3000 est. tokens "
            f"(max {len_stats.max_tokens} est. tokens), though P95 is {p95_tok}."
        )
    if choice_imbalance:
        warnings.append("MCQA choice distribution exceeds 45% on a single option.")
    if unit_bearing_refs > 0:
        warnings.append(
            f"{unit_bearing_refs} reference(s) contain clinical units; "
            "enable clinical_normalize for unit-aware matching."
        )

    return TaskHealthReport(
        total_samples=total,
        duplicate_prompt_count=duplicate_count,
        duplicate_sample_ids=duplicate_ids,
        empty_reference_count=empty_ref,
        empty_prompt_count=empty_prompt,
        prompt_length_stats=len_stats,
        context_limit_warning=ctx_warning,
        choice_balance=choice_balance,
        choice_imbalance_warning=choice_imbalance,
        cluster_summary=ClusterHealthSummary(
            detected_cluster_field=detected_field,
            n_clusters=n_clusters,
            clustered=clustered,
        ),
        unit_bearing_reference_count=unit_bearing_refs,
        recommend_clinical_normalize=unit_bearing_refs > 0,
        warnings=warnings,
    )


def analyze_task_health(
    task_path: Path,
    *,
    candidate_dirs: Sequence[Path | None] = (),
    trust_remote_code: bool = False,
) -> TaskHealthReport:
    """Load a TaskSpec + dataset and compute pre-flight health diagnostics."""
    spec: TaskSpec = load_task_spec(task_path, trust_remote_code=trust_remote_code)
    samples: list[Sample] = []
    dirs_to_try = [task_path.parent, *(d for d in candidate_dirs if d is not None)]
    last_exc: Exception | None = None
    for base in dirs_to_try:
        try:
            samples = load_samples(spec, base_dir=base)
            last_exc = None
            break
        except Exception as exc:
            last_exc = exc
    if last_exc is not None and not samples:
        raise last_exc

    rendered_samples: list[Sample] = []
    for sample in samples:
        ctx = {
            "input_text": sample.input_text,
            "target": sample.target,
            "choices": sample.choices,
            **sample.metadata,
        }
        in_text = sample.input_text
        if not in_text.strip() and spec.doc_to_text:
            with contextlib.suppress(Exception):
                in_text = render_sandboxed_template(spec.doc_to_text, ctx)
        tgt = sample.target
        if (not str(tgt).strip()) and spec.doc_to_target:
            with contextlib.suppress(Exception):
                tgt = render_sandboxed_template(spec.doc_to_target, ctx)
        if in_text != sample.input_text or tgt != sample.target:
            rendered_samples.append(
                sample.model_copy(update={"input_text": in_text, "target": tgt})
            )
        else:
            rendered_samples.append(sample)

    return analyze_samples_health(rendered_samples)


def _pick_column(headers: Sequence[str], candidates: Sequence[str]) -> str | None:
    lowered = {h.strip().casefold(): h for h in headers}
    for cand in candidates:
        if cand in lowered:
            return lowered[cand]
    for h in headers:
        hl = h.strip().casefold()
        for cand in candidates:
            if cand in hl:
                return h
    return None


def inspect_tabular_columns(raw_bytes: bytes, filename: str) -> ColumnInspectionResult:
    """Inspect CSV or JSONL bytes, auto-map columns, and return up to 5 preview rows."""
    suffix = Path(filename).suffix.lower()
    text = raw_bytes.decode("utf-8", errors="replace")
    rows: list[dict[str, Any]] = []
    headers: list[str] = []

    if suffix == ".csv":
        reader = csv.DictReader(io.StringIO(text))
        headers = list(reader.fieldnames or [])
        for row in reader:
            rows.append(dict(row))
            if len(rows) >= 5:
                break
    elif suffix in (".jsonl", ".ndjson"):
        seen_keys: list[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                rows.append(parsed)
                for k in parsed:
                    ks = str(k)
                    if ks not in seen_keys:
                        seen_keys.append(ks)
                if len(rows) >= 5:
                    break
        headers = seen_keys
    elif suffix == ".json":
        parsed_json = json.loads(text)
        if isinstance(parsed_json, list):
            rows = [dict(r) for r in parsed_json[:5] if isinstance(r, dict)]
        elif isinstance(parsed_json, dict) and isinstance(parsed_json.get("items"), list):
            rows = [dict(r) for r in parsed_json["items"][:5] if isinstance(r, dict)]
        for r in rows:
            for k in r:
                ks = str(k)
                if ks not in headers:
                    headers.append(ks)
    else:
        raise ValueError(
            f"Unsupported dataset format '{suffix}'. Expected .csv, .jsonl, .ndjson, or .json."
        )

    safe_preview = [redact_object(r) for r in rows[:5]]
    return ColumnInspectionResult(
        filename=filename,
        headers=headers,
        prompt_col=_pick_column(headers, _PROMPT_COL_CANDIDATES),
        reference_col=_pick_column(headers, _REF_COL_CANDIDATES),
        choices_col=_pick_column(headers, _CHOICES_COL_CANDIDATES),
        cluster_id_col=_pick_column(headers, _CLUSTER_COL_CANDIDATES),
        category_col=_pick_column(headers, _CATEGORY_COL_CANDIDATES),
        preview_rows=[r for r in safe_preview if isinstance(r, dict)],
        total_previewed=len(safe_preview),
    )
