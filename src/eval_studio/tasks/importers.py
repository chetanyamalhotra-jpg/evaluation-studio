"""Hugging Face dataset importer and offline clinical starter task packs."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import yaml

from eval_studio.gateway.secrets import contains_secret, redact_secrets
from eval_studio.tasks.loader import load_task_spec
from eval_studio.tasks.validator import validate_task_spec

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_HF_SPLITS_URL = "https://datasets-server.huggingface.co/splits"

_QUESTION_CANDIDATES = (
    "question",
    "prompt",
    "input_text",
    "input",
    "query",
    "context",
    "text",
    "sent1",
)
_TARGET_CANDIDATES = (
    "answer",
    "target",
    "label",
    "gold",
    "output",
    "final_decision",
    "cop",
)
_CHOICES_CANDIDATES = ("choices", "options", "candidates")


@dataclass(frozen=True)
class ClinicalStarterTemplate:
    """Offline clinical starter pack definition."""

    id: str
    title: str
    description: str
    output_type: str
    metrics: tuple[str, ...]
    filters: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class TaskImportResult:
    """Result of importing a Hugging Face dataset or clinical starter pack."""

    task_name: str
    task_path: Path
    dataset_path: Path
    num_samples: int
    source: str
    output_type: str
    metrics: list[str]


CLINICAL_STARTERS: dict[str, ClinicalStarterTemplate] = {
    "clinical_mcqa": ClinicalStarterTemplate(
        id="clinical_mcqa",
        title="Clinical MCQA (MedQA-Style)",
        description=(
            "4-option clinical vignette multiple-choice pack scored with acc_norm and acc_bytes."
        ),
        output_type="multiple_choice",
        metrics=("acc_norm", "acc_bytes"),
        filters=(),
        rows=(
            {
                "sample_id": "mcqa_01",
                "question": (
                    "A 62-year-old man with chronic alcohol use disorder presents with "
                    "confusion, ataxia, and ophthalmoplegia. Which vitamin should be "
                    "administered before dextrose?"
                ),
                "choices": [
                    "Thiamine (Vitamin B1)",
                    "Cyanocobalamin (B12)",
                    "Ascorbic acid (C)",
                    "Folate",
                ],
                "answer": 0,
            },
            {
                "sample_id": "mcqa_02",
                "question": (
                    "A 28-year-old woman presents with sudden pleuritic chest pain and "
                    "dyspnea 10 days after knee arthroscopy. Which diagnostic test is "
                    "first-line in a hemodynamically stable patient with high Wells score?"
                ),
                "choices": [
                    "D-dimer assay only",
                    "CT pulmonary angiography (CTPA)",
                    "Transthoracic echocardiogram",
                    "V/Q scan with bronchoscopy",
                ],
                "answer": 1,
            },
            {
                "sample_id": "mcqa_03",
                "question": (
                    "A patient taking warfarin develops an INR of 9.2 without active bleeding. "
                    "What is the most appropriate immediate management?"
                ),
                "choices": [
                    "Continue warfarin and recheck in 1 week",
                    "Administer protamine sulfate IV",
                    "Hold warfarin and give low-dose oral vitamin K",
                    "Transfuse 4 units of packed RBCs",
                ],
                "answer": 2,
            },
        ),
    ),
    "biomedical_evidence_qa": ClinicalStarterTemplate(
        id="biomedical_evidence_qa",
        title="Biomedical Evidence QA (PubMedQA-Style)",
        description="Evidence-grounded yes/no/maybe clinical literature synthesis pack.",
        output_type="generate_until",
        metrics=("exact_match", "token_f1"),
        filters=(),
        rows=(
            {
                "sample_id": "ev_01",
                "question": (
                    "Context: In a randomized trial of 4,000 adults with HFrEF, SGLT2 inhibition "
                    "reduced cardiovascular death or heart failure hospitalization by 26% "
                    "(HR 0.74, 95% CI 0.65-0.85) regardless of diabetes status.\n"
                    "Question: Does SGLT2 inhibition reduce HF hospitalization in non-diabetic "
                    "HFrEF? Answer yes, no, or maybe."
                ),
                "answer": "yes",
            },
            {
                "sample_id": "ev_02",
                "question": (
                    "Context: Across 12 observational cohorts, routine aspirin for primary "
                    "prevention in adults >70 years did not reduce all-cause mortality and "
                    "increased major hemorrhage (HR 1.38).\n"
                    "Question: Should daily aspirin be initiated routinely for primary prevention "
                    "in healthy adults over 70? Answer yes, no, or maybe."
                ),
                "answer": "no",
            },
            {
                "sample_id": "ev_03",
                "question": (
                    "Context: A small 42-patient pilot study showed borderline improvement in "
                    "fatigue scores (p=0.07) with wide confidence intervals.\n"
                    "Question: Does this pilot prove definitive clinical efficacy? "
                    "Answer yes, no, or maybe."
                ),
                "answer": "maybe",
            },
        ),
    ),
    "clinical_calc_units": ClinicalStarterTemplate(
        id="clinical_calc_units",
        title="Clinical Calculation & Units (MedCalc-Style)",
        description=(
            "Unit-aware clinical dosing and physiological range pack "
            "with clinical_normalized_match."
        ),
        output_type="generate_until",
        metrics=("exact_match", "clinical_normalized_match"),
        filters=("clinical_normalize",),
        rows=(
            {
                "sample_id": "calc_01",
                "question": (
                    "A pediatric patient weighs 20 kg and requires amoxicillin 50 mg/kg/day "
                    "divided every 12 hours. What is the single dose? Reply with value and unit."
                ),
                "answer": "500 mg",
            },
            {
                "sample_id": "calc_02",
                "question": (
                    "Convert 0.25 mg of levothyroxine into micrograms (mcg). "
                    "Reply with value and unit."
                ),
                "answer": "250 mcg",
            },
            {
                "sample_id": "calc_03",
                "question": (
                    "A 1 L normal saline bag has infused half its volume. How many mL remain? "
                    "Reply with value and unit."
                ),
                "answer": "500 mL",
            },
        ),
    ),
}


def list_starter_templates() -> list[ClinicalStarterTemplate]:
    """Return all built-in offline clinical starter templates."""
    return list(CLINICAL_STARTERS.values())


def _safe_slug(raw: str, fallback: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("_", raw.strip()).strip("._")
    return cleaned or fallback


def _write_tier1_task_files(
    *,
    tasks_dir: Path,
    task_name: str,
    filename: str | None,
    output_type: str,
    metrics: Sequence[str],
    filters: Sequence[str],
    rows: Sequence[dict[str, Any]],
    source_meta: dict[str, Any],
) -> TaskImportResult:
    if not rows:
        raise ValueError("Cannot create task pack from empty row set.")
    safe_task = _safe_slug(task_name, "imported_task")
    yaml_name = _safe_slug(filename or f"{safe_task}.yaml", f"{safe_task}.yaml")
    if not yaml_name.endswith((".yaml", ".yml")):
        yaml_name = f"{yaml_name}.yaml"

    datasets_dir = tasks_dir / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)
    tasks_dir.mkdir(parents=True, exist_ok=True)

    stem = Path(yaml_name).stem
    dataset_file = (datasets_dir / f"{stem}.jsonl").resolve()
    task_file = (tasks_dir / yaml_name).resolve()

    if not dataset_file.is_relative_to(tasks_dir.resolve()) or not task_file.is_relative_to(
        tasks_dir.resolve()
    ):
        raise ValueError("Target task or dataset path escapes tasks directory.")

    jsonl_text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    if contains_secret(jsonl_text):
        raise ValueError("Imported dataset appears to contain an embedded API key or secret.")
    dataset_file.write_text(jsonl_text, encoding="utf-8")

    rel_ds = dataset_file.relative_to(tasks_dir.resolve()).as_posix()
    spec_dict: dict[str, Any] = {
        "name": safe_task,
        "trust_tier": "tier1_zero_code",
        "output_type": output_type,
        "dataset_path": rel_ds,
        "doc_to_text": "{{ question }}",
        "doc_to_target": "{{ answer }}",
        "metrics": list(metrics),
        "metadata": source_meta,
    }
    if output_type == "multiple_choice":
        spec_dict["doc_to_choice"] = "{{ choices }}"
    if filters:
        spec_dict["filter_ensembles"] = [
            {
                "name": "+".join(filters),
                "steps": [{"name": f} for f in filters],
            }
        ]

    yaml_text = yaml.safe_dump(spec_dict, sort_keys=False, allow_unicode=True)
    task_file.write_text(yaml_text, encoding="utf-8")

    spec = load_task_spec(task_file)
    val = validate_task_spec(spec, base_dir=tasks_dir)
    if not val.valid:
        raise ValueError(f"Generated task failed validation: {'; '.join(val.errors)}")

    return TaskImportResult(
        task_name=safe_task,
        task_path=task_file,
        dataset_path=dataset_file,
        num_samples=len(rows),
        source=str(source_meta.get("source", "starter")),
        output_type=output_type,
        metrics=list(metrics),
    )


def materialize_starter_template(
    starter_id: str,
    *,
    tasks_dir: Path,
    filename: str | None = None,
) -> TaskImportResult:
    """Materialize one of the offline clinical starter packs into tasks_dir."""
    key = starter_id.strip().lower()
    tpl = CLINICAL_STARTERS.get(key)
    if tpl is None:
        valid_ids = ", ".join(sorted(CLINICAL_STARTERS.keys()))
        raise ValueError(f"Unknown starter '{starter_id}'. Available starters: {valid_ids}")
    return _write_tier1_task_files(
        tasks_dir=tasks_dir,
        task_name=tpl.id,
        filename=filename,
        output_type=tpl.output_type,
        metrics=tpl.metrics,
        filters=tpl.filters,
        rows=tpl.rows,
        source_meta={"source": f"starter:{tpl.id}", "title": tpl.title},
    )


def _pick_column(columns: Sequence[str], explicit: str | None, candidates: tuple[str, ...]) -> str:
    if explicit:
        if explicit in columns:
            return explicit
        raise ValueError(
            f"Requested column '{explicit}' not found in dataset columns: {list(columns)}"
        )
    lower_map = {c.casefold(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    if columns:
        return columns[0]
    raise ValueError("Dataset contains no columns.")


def _fetch_hf_rows_http(
    repo_id: str,
    *,
    config: str | None,
    split: str,
    limit: int,
    transport: httpx.BaseTransport | None = None,
) -> tuple[list[dict[str, Any]], str, str]:
    client_kwargs: dict[str, Any] = {"timeout": 15.0}
    if transport is not None:
        client_kwargs["transport"] = transport

    eff_config = config
    eff_split = split
    rows: list[dict[str, Any]] = []

    with httpx.Client(**client_kwargs) as client:
        if not eff_config:
            splits_resp = client.get(_HF_SPLITS_URL, params={"dataset": repo_id})
            if splits_resp.status_code >= 400:
                raise RuntimeError(
                    redact_secrets(
                        f"HF datasets-server /splits failed ({splits_resp.status_code}): "
                        f"{splits_resp.text[:240]}"
                    )
                )
            splits_data = splits_resp.json().get("splits") or []
            if not splits_data:
                raise ValueError(f"No public splits found on Hugging Face for '{repo_id}'.")
            matching = [
                s for s in splits_data if isinstance(s, dict) and s.get("split") == eff_split
            ]
            chosen = matching[0] if matching else splits_data[0]
            eff_config = str(chosen.get("config") or "default")
            eff_split = str(chosen.get("split") or eff_split)

        offset = 0
        while len(rows) < limit:
            batch_len = min(100, limit - len(rows))
            resp = client.get(
                _HF_ROWS_URL,
                params={
                    "dataset": repo_id,
                    "config": eff_config,
                    "split": eff_split,
                    "offset": offset,
                    "length": batch_len,
                },
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    redact_secrets(
                        f"HF datasets-server /rows failed ({resp.status_code}): {resp.text[:240]}"
                    )
                )
            payload = resp.json()
            batch = payload.get("rows") or []
            if not batch:
                break
            for item in batch:
                if isinstance(item, dict) and isinstance(item.get("row"), dict):
                    rows.append(dict(item["row"]))
            if len(batch) < batch_len:
                break
            offset += len(batch)

    return rows, eff_config or "default", eff_split


def import_hf_dataset(
    repo_or_ref: str,
    *,
    tasks_dir: Path,
    config: str | None = None,
    split: str = "test",
    limit: int = 50,
    question_col: str | None = None,
    target_col: str | None = None,
    choices_col: str | None = None,
    task_name: str | None = None,
    filename: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> TaskImportResult:
    """Import a Hugging Face dataset (`hf:<repo_id>` or `<repo_id>`) into a Tier 1 BYOT pack."""
    cleaned_ref = repo_or_ref.strip()
    if cleaned_ref.startswith("hf:"):
        cleaned_ref = cleaned_ref[3:].strip()
    if not cleaned_ref or "/" not in cleaned_ref:
        raise ValueError(
            "Hugging Face dataset reference must be '<org>/<dataset>' or 'hf:<org>/<dataset>'."
        )
    if limit < 1 or limit > 2000:
        raise ValueError("limit must be between 1 and 2000.")

    eff_config = config or "default"
    eff_split = split
    raw_rows: list[dict[str, Any]] = []
    try:
        raw_rows, eff_config, eff_split = _fetch_hf_rows_http(
            cleaned_ref,
            config=config,
            split=split,
            limit=limit,
            transport=transport,
        )
    except Exception as http_exc:
        try:
            import importlib

            ds_mod = importlib.import_module("datasets")
            ds_obj = ds_mod.load_dataset(cleaned_ref, name=config, split=f"{split}[:{limit}]")
            raw_rows = [dict(r) for r in ds_obj]
        except Exception:
            raise http_exc from None

    if not raw_rows:
        raise ValueError(f"No rows returned from Hugging Face dataset '{cleaned_ref}'.")

    columns = list(raw_rows[0].keys())
    q_key = _pick_column(columns, question_col, _QUESTION_CANDIDATES)
    t_key = _pick_column(columns, target_col, _TARGET_CANDIDATES)

    c_key: str | None = None
    if choices_col:
        if choices_col not in columns:
            raise ValueError(f"Requested choices column '{choices_col}' not found.")
        c_key = choices_col
    else:
        lower_map = {c.casefold(): c for c in columns}
        for cand in _CHOICES_CANDIDATES:
            if cand in lower_map:
                c_key = lower_map[cand]
                break

    normalized_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        item: dict[str, Any] = {
            "sample_id": str(row.get("id") or row.get("sample_id") or f"hf_{idx:04d}"),
            "question": str(row.get(q_key, "")),
            "answer": row.get(t_key, ""),
        }
        if c_key is not None and isinstance(row.get(c_key), list):
            item["choices"] = [str(c) for c in row[c_key]]
        normalized_rows.append(item)

    is_mcqa = c_key is not None and all("choices" in r for r in normalized_rows)
    output_type = "multiple_choice" if is_mcqa else "generate_until"
    metrics = ["acc_norm", "acc_bytes"] if is_mcqa else ["exact_match", "token_f1"]
    eff_task = task_name or cleaned_ref.replace("/", "_")

    return _write_tier1_task_files(
        tasks_dir=tasks_dir,
        task_name=eff_task,
        filename=filename,
        output_type=output_type,
        metrics=metrics,
        filters=(),
        rows=normalized_rows,
        source_meta={
            "source": f"hf:{cleaned_ref}",
            "hf_config": eff_config,
            "hf_split": eff_split,
        },
    )
