"""Unit tests for UX Phase 1 backend: dataset health, column inspect, and clinician reviews."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from eval_studio.cache.triage_store import TRIAGE_SCHEMA_VERSION, TriageStore
from eval_studio.tasks.health import analyze_task_health, inspect_tabular_columns


def test_triage_store_v1_to_v2_migration_and_concurrent_reviews(tmp_path: Path) -> None:
    db_path = tmp_path / "triage.sqlite3"
    # Seed a legacy v1 database
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE sample_triage (
            receipt_id TEXT NOT NULL,
            sample_id TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '',
            updated_at_utc TEXT NOT NULL,
            PRIMARY KEY (receipt_id, sample_id)
        )
        """
    )
    conn.execute(
        "INSERT INTO sample_triage VALUES (?, ?, ?, ?, ?)",
        ("r1", "s1", '["hallucination"]', "legacy note", "2026-01-01T00:00:00Z"),
    )
    conn.execute("PRAGMA user_version = 1;")
    conn.commit()
    conn.close()

    store = TriageStore(db_path)
    with sqlite3.connect(db_path) as check_conn:
        ver = check_conn.execute("PRAGMA user_version;").fetchone()[0]
    assert ver == TRIAGE_SCHEMA_VERSION == 2
    assert store.get_sample_triage("r1", "s1") is not None

    def _worker(idx: int) -> None:
        store.set_clinician_review(
            "r1",
            f"s-{idx}",
            human_verdict="pass" if idx % 2 == 0 else "critical_harm",
            human_note=f"note {idx}",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, range(12)))

    reviews = store.get_clinician_reviews("r1")
    assert len(reviews) == 12
    assert store.get_all_clinician_review_counts()["r1"] == 12
    store.delete_clinician_review("r1", "s-0")
    assert len(store.get_clinician_reviews("r1")) == 11


def test_analyze_task_health_and_inspect_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "clinical.csv"
    csv_bytes = (
        b"question,gold,choices,cluster_id\n"
        b'"What is normal resting HR?","60-100 bpm","[""A"",""B""]","case_1"\n'
        b'"What is normal resting HR?","60-100 bpm","[""A"",""B""]","case_1"\n'
        b'"Give dose of drug X","","[""A"",""B""]","case_2"\n'
    )
    csv_path.write_bytes(csv_bytes)

    insp = inspect_tabular_columns(csv_bytes, "clinical.csv")
    assert insp.prompt_col == "question"
    assert insp.reference_col == "gold"
    assert insp.choices_col == "choices"
    assert insp.cluster_id_col == "cluster_id"
    assert insp.total_previewed == 3

    task_yaml = tmp_path / "task.yaml"
    task_yaml.write_text(
        "name: health_smoke\n"
        "dataset_path: clinical.csv\n"
        "output_type: generate_until\n"
        'doc_to_text: "{{ question }}"\n'
        'doc_to_target: "{{ gold }}"\n'
        "metrics: [exact_match]\n",
        encoding="utf-8",
    )
    rep = analyze_task_health(task_yaml)
    assert rep.total_samples == 3
    assert rep.duplicate_prompt_count == 1
    assert rep.empty_reference_count == 1
    assert rep.unit_bearing_reference_count == 2
    assert rep.recommend_clinical_normalize is True
    assert rep.cluster_summary.detected_cluster_field == "cluster_id"
    assert rep.cluster_summary.n_clusters == 2
    assert rep.cluster_summary.clustered is True
