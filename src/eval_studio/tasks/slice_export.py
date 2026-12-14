"""Export filtered receipt or pairwise triage slices as runnable Tier 1 BYOT packs."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from eval_studio.core.schema import OutputType, ScoredSample
from eval_studio.gateway.secrets import contains_secret, redact_secrets
from eval_studio.tasks.loader import load_task_spec
from eval_studio.tasks.validator import validate_task_spec

_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


@dataclass(frozen=True)
class SliceExportResult:
    """Result of exporting a triage slice to a Tier 1 BYOT task pack."""

    task_name: str
    task_path: Path
    dataset_path: Path
    num_samples: int
    output_type: str
    metrics: list[str]


def _validate_slug(slug: str) -> str:
    cleaned = slug.strip()
    if cleaned.endswith((".yaml", ".yml")):
        cleaned = cleaned.rsplit(".", 1)[0]
    if (
        not cleaned
        or "\x00" in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or not _SLUG_RE.fullmatch(cleaned)
    ):
        raise ValueError(
            f"Invalid slice slug '{slug}'. Use alphanumeric characters, '_', '-', or '.' only."
        )
    return cleaned


def export_slice_as_byot_task(
    *,
    samples: Sequence[ScoredSample],
    tasks_dir: Path,
    slug: str,
    source_receipt_ids: Sequence[str],
    triage_filter: str,
    failure_tags: Sequence[str] = (),
    metrics: Sequence[str] | None = None,
    output_type: str | None = None,
) -> SliceExportResult:
    """Write a validated, path-confined Tier 1 BYOT task pack from filtered ScoredSamples."""
    if not samples:
        raise ValueError("Cannot export an empty slice: no samples matched the selected filter.")

    safe_slug = _validate_slug(slug)
    tasks_root = tasks_dir.resolve()
    tasks_root.mkdir(parents=True, exist_ok=True)

    dataset_path = (tasks_root / f"{safe_slug}_data.jsonl").resolve()
    task_path = (tasks_root / f"{safe_slug}.yaml").resolve()
    if not dataset_path.is_relative_to(tasks_root) or not task_path.is_relative_to(tasks_root):
        raise ValueError("Exported slice paths must remain inside the tasks directory.")

    has_choices = all(bool(s.choices) for s in samples)
    eff_output_type = output_type or (
        OutputType.MULTIPLE_CHOICE.value if has_choices else OutputType.GENERATE_UNTIL.value
    )
    eff_metrics = (
        list(metrics)
        if metrics
        else (
            ["acc_norm", "acc_bytes"]
            if eff_output_type == OutputType.MULTIPLE_CHOICE.value
            else ["exact_match", "token_f1"]
        )
    )

    rows: list[dict[str, Any]] = []
    for sample in samples:
        row: dict[str, Any] = {
            "sample_id": sample.sample_id,
            "question": redact_secrets(sample.input_text),
            "answer": (
                redact_secrets(sample.target)
                if isinstance(sample.target, str)
                else sample.target
            ),
        }
        if sample.choices:
            row["choices"] = [redact_secrets(c) for c in sample.choices]
        rows.append(row)

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    if contains_secret(jsonl_text):
        raise ValueError("Exported slice dataset contains an unredacted secret.")
    dataset_path.write_text(jsonl_text, encoding="utf-8")

    spec_dict: dict[str, Any] = {
        "name": safe_slug,
        "trust_tier": "tier1_zero_code",
        "output_type": eff_output_type,
        "dataset_path": dataset_path.name,
        "doc_to_text": "{{ question }}",
        "doc_to_target": "{{ answer }}",
        "metrics": eff_metrics,
        "metadata": {
            "source_receipt_ids": [redact_secrets(rid) for rid in source_receipt_ids],
            "triage_filter": redact_secrets(triage_filter),
            "failure_tags": [redact_secrets(t) for t in failure_tags],
            "exported_at": datetime.now(timezone.utc).isoformat(),
        },
    }
    if eff_output_type == OutputType.MULTIPLE_CHOICE.value:
        spec_dict["doc_to_choice"] = "{{ choices }}"

    yaml_text = yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True)
    if contains_secret(yaml_text):
        raise ValueError("Exported slice YAML contains an unredacted secret.")
    task_path.write_text(yaml_text, encoding="utf-8")

    loaded_spec = load_task_spec(task_path)
    val = validate_task_spec(loaded_spec, base_dir=tasks_root)
    if not val.valid:
        raise ValueError(f"Exported slice failed validation: {'; '.join(val.errors)}")

    return SliceExportResult(
        task_name=safe_slug,
        task_path=task_path,
        dataset_path=dataset_path,
        num_samples=len(rows),
        output_type=eff_output_type,
        metrics=eff_metrics,
    )
