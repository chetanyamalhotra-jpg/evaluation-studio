"""SQLite-backed run state and per-sample checkpoint persistence store."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from eval_studio.cache.fingerprint import resolve_cache_dir
from eval_studio.core.schema import ScoredSample
from eval_studio.gateway.secrets import redact_object, redact_secrets

SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RunStateRecord(BaseModel):
    """Persisted metadata and progress state for an evaluation run."""

    run_id: str
    output_dir: str
    task_path: str
    task_sha256: str
    status: str
    config_json: dict[str, Any] = Field(default_factory=dict)
    total_samples: int = 0
    completed_samples: int = 0
    spent_usd: float = 0.0
    parent_run_id: str | None = None
    error: str | None = None
    created_at_utc: str
    updated_at_utc: str


class RunStateStore:
    """Thread-safe WAL SQLite store for run lifecycle and per-sample checkpoints."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            self.db_path = resolve_cache_dir() / "run_state.sqlite3"
        elif path.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
            self.db_path = path
        else:
            self.db_path = path / "run_state.sqlite3"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=30000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    @contextlib.contextmanager
    def _write_tx(self, conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
        conn.execute("BEGIN IMMEDIATE;")
        try:
            yield conn
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                conn.execute("ROLLBACK;")
            raise
        else:
            conn.execute("COMMIT;")

    def _init_schema(self) -> None:
        with self._lock, contextlib.closing(self._connect()) as conn, self._write_tx(conn):
            version_row = conn.execute("PRAGMA user_version;").fetchone()
            current_ver = int(version_row[0]) if version_row else 0
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    output_dir TEXT NOT NULL,
                    task_path TEXT NOT NULL,
                    task_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    total_samples INTEGER NOT NULL DEFAULT 0,
                    completed_samples INTEGER NOT NULL DEFAULT 0,
                    spent_usd REAL NOT NULL DEFAULT 0.0,
                    parent_run_id TEXT,
                    error TEXT,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sample_checkpoints (
                    run_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    sample_index INTEGER NOT NULL,
                    scored_sample_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    error TEXT,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (run_id, sample_id)
                )
                """
            )
            if current_ver < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RunStateRecord:
        raw_cfg = row["config_json"]
        parsed_cfg = json.loads(raw_cfg) if raw_cfg else {}
        if not isinstance(parsed_cfg, dict):
            parsed_cfg = {}
        return RunStateRecord(
            run_id=str(row["run_id"]),
            output_dir=str(row["output_dir"]),
            task_path=str(row["task_path"]),
            task_sha256=str(row["task_sha256"]),
            status=str(row["status"]),
            config_json=parsed_cfg,
            total_samples=int(row["total_samples"]),
            completed_samples=int(row["completed_samples"]),
            spent_usd=float(row["spent_usd"]),
            parent_run_id=str(row["parent_run_id"]) if row["parent_run_id"] is not None else None,
            error=str(row["error"]) if row["error"] is not None else None,
            created_at_utc=str(row["created_at_utc"]),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    def upsert_run(
        self,
        record: RunStateRecord | None = None,
        *,
        run_id: str | None = None,
        output_dir: str | Path | None = None,
        task_path: str | Path | None = None,
        task_sha256: str | None = None,
        status: str | None = None,
        config_json: dict[str, Any] | None = None,
        total_samples: int | None = None,
        completed_samples: int | None = None,
        spent_usd: float | None = None,
        parent_run_id: str | None = None,
        error: str | None = None,
        created_at_utc: str | None = None,
        updated_at_utc: str | None = None,
    ) -> RunStateRecord:
        """Insert or update a run state record with mandatory secret redaction."""
        now = _utc_now()
        if record is not None:
            eff_run_id = run_id if run_id is not None else record.run_id
            eff_output_dir = str(output_dir if output_dir is not None else record.output_dir)
            eff_task_path = str(task_path if task_path is not None else record.task_path)
            eff_task_sha256 = task_sha256 if task_sha256 is not None else record.task_sha256
            eff_status = status if status is not None else record.status
            eff_cfg_raw = config_json if config_json is not None else record.config_json
            eff_total = total_samples if total_samples is not None else record.total_samples
            eff_completed = (
                completed_samples if completed_samples is not None else record.completed_samples
            )
            eff_spent = spent_usd if spent_usd is not None else record.spent_usd
            eff_parent = parent_run_id if parent_run_id is not None else record.parent_run_id
            eff_error = error if error is not None else record.error
            eff_created = created_at_utc or record.created_at_utc or now
            eff_updated = updated_at_utc or record.updated_at_utc or now
        else:
            if not run_id:
                raise ValueError("run_id is required when record is not provided.")
            eff_run_id = run_id
            eff_output_dir = str(output_dir or "")
            eff_task_path = str(task_path or "")
            eff_task_sha256 = task_sha256 or ""
            eff_status = status or "queued"
            eff_cfg_raw = config_json or {}
            eff_total = total_samples if total_samples is not None else 0
            eff_completed = completed_samples if completed_samples is not None else 0
            eff_spent = spent_usd if spent_usd is not None else 0.0
            eff_parent = parent_run_id
            eff_error = error
            eff_created = created_at_utc or now
            eff_updated = updated_at_utc or now

        redacted_cfg_obj = redact_object(eff_cfg_raw)
        if not isinstance(redacted_cfg_obj, dict):
            redacted_cfg_obj = {}
        serialized_cfg = redact_secrets(
            json.dumps(redacted_cfg_obj, sort_keys=True, ensure_ascii=False)
        )
        redacted_cfg_dict: dict[str, Any] = json.loads(serialized_cfg)
        redacted_output_dir = redact_secrets(eff_output_dir)
        redacted_task_path = redact_secrets(eff_task_path)
        redacted_error = redact_secrets(eff_error) if eff_error is not None else None

        with self._lock, contextlib.closing(self._connect()) as conn, self._write_tx(conn):
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, output_dir, task_path, task_sha256, status, config_json,
                    total_samples, completed_samples, spent_usd, parent_run_id, error,
                    created_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    output_dir = excluded.output_dir,
                    task_path = excluded.task_path,
                    task_sha256 = excluded.task_sha256,
                    status = excluded.status,
                    config_json = excluded.config_json,
                    total_samples = excluded.total_samples,
                    completed_samples = excluded.completed_samples,
                    spent_usd = excluded.spent_usd,
                    parent_run_id = COALESCE(excluded.parent_run_id, runs.parent_run_id),
                    error = excluded.error,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    eff_run_id,
                    redacted_output_dir,
                    redacted_task_path,
                    eff_task_sha256,
                    eff_status,
                    serialized_cfg,
                    int(eff_total),
                    int(eff_completed),
                    float(eff_spent),
                    eff_parent,
                    redacted_error,
                    eff_created,
                    eff_updated,
                ),
            )
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (eff_run_id,)).fetchone()
        if row is not None:
            return self._row_to_record(row)
        return RunStateRecord(
            run_id=eff_run_id,
            output_dir=redacted_output_dir,
            task_path=redacted_task_path,
            task_sha256=eff_task_sha256,
            status=eff_status,
            config_json=redacted_cfg_dict,
            total_samples=int(eff_total),
            completed_samples=int(eff_completed),
            spent_usd=float(eff_spent),
            parent_run_id=eff_parent,
            error=redacted_error,
            created_at_utc=eff_created,
            updated_at_utc=eff_updated,
        )

    def update_run_status(
        self,
        run_id: str,
        *,
        status: str,
        completed_samples: int | None = None,
        spent_usd: float | None = None,
        error: str | None = None,
    ) -> None:
        """Update status, counters, spend, and optional secret-redacted error for a run."""
        now = _utc_now()
        assignments = ["status = ?", "updated_at_utc = ?"]
        params: list[Any] = [status, now]
        if completed_samples is not None:
            assignments.append("completed_samples = ?")
            params.append(int(completed_samples))
        if spent_usd is not None:
            assignments.append("spent_usd = ?")
            params.append(float(spent_usd))
        if error is not None:
            assignments.append("error = ?")
            params.append(redact_secrets(error))
        elif status in {"completed", "running", "queued"}:
            assignments.append("error = NULL")
        params.append(run_id)
        sql = f"UPDATE runs SET {', '.join(assignments)} WHERE run_id = ?"
        with self._lock, contextlib.closing(self._connect()) as conn, self._write_tx(conn):
            conn.execute(sql, tuple(params))

    def save_sample_checkpoint(
        self,
        run_id: str,
        sample_id: str,
        sample_index: int,
        scored_sample: ScoredSample | None,
        *,
        status: str = "completed",
        error: str | None = None,
    ) -> None:
        """Persist a secret-redacted per-sample checkpoint row."""
        now = _utc_now()
        if scored_sample is not None:
            raw_json = json.dumps(
                scored_sample.model_dump(mode="json"),
                sort_keys=True,
                ensure_ascii=False,
            )
            redacted_sample_json = redact_secrets(raw_json)
        else:
            redacted_sample_json = "{}"
        redacted_error = redact_secrets(error) if error is not None else None

        with self._lock, contextlib.closing(self._connect()) as conn, self._write_tx(conn):
            conn.execute(
                """
                INSERT INTO sample_checkpoints (
                    run_id, sample_id, sample_index, scored_sample_json, status, error,
                    updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id, sample_id) DO UPDATE SET
                    sample_index = excluded.sample_index,
                    scored_sample_json = excluded.scored_sample_json,
                    status = excluded.status,
                    error = excluded.error,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    run_id,
                    sample_id,
                    int(sample_index),
                    redacted_sample_json,
                    status,
                    redacted_error,
                    now,
                ),
            )

    def load_run(self, run_id_or_dir: str) -> RunStateRecord | None:
        """Load a run record by run_id, exact output_dir, or output_dir folder name."""
        key = str(run_id_or_dir)
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ? LIMIT 1",
                (key,),
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM runs WHERE output_dir = ? ORDER BY updated_at_utc DESC LIMIT 1",
                    (key,),
                ).fetchone()
            if row is None:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY updated_at_utc DESC"
                ).fetchall()
                target_name = Path(key).name
                for candidate in rows:
                    out_dir = str(candidate["output_dir"])
                    if out_dir and Path(out_dir).name == target_name:
                        row = candidate
                        break
        if row is None:
            return None
        return self._row_to_record(row)

    def load_completed_samples(self, run_id: str) -> dict[str, ScoredSample]:
        """Load all completed ScoredSample checkpoints for `run_id`, keyed by sample_id."""
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(
                """
                SELECT sample_id, scored_sample_json
                FROM sample_checkpoints
                WHERE run_id = ? AND status = 'completed'
                ORDER BY sample_index ASC
                """,
                (run_id,),
            ).fetchall()
        completed: dict[str, ScoredSample] = {}
        for row in rows:
            raw_json = str(row["scored_sample_json"])
            if not raw_json or raw_json == "{}":
                continue
            completed[str(row["sample_id"])] = ScoredSample.model_validate_json(raw_json)
        return completed

    def list_runs(self, limit: int = 50) -> list[RunStateRecord]:
        """Return recent run records ordered by updated_at_utc DESC."""
        eff_limit = max(1, int(limit))
        with self._lock, contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY updated_at_utc DESC LIMIT ?",
                (eff_limit,),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]
