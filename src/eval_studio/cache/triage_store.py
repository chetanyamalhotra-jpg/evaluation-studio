"""Cross-process WAL SQLite store for per-sample failure triage tags and notes."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import re
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from eval_studio.cache.fingerprint import resolve_cache_dir
from eval_studio.gateway.secrets import redact_secrets

TRIAGE_SCHEMA_VERSION = 2

ClinicianVerdict = Literal["pass", "fail", "critical_harm"]

BUILTIN_TRIAGE_TAGS: tuple[str, ...] = (
    "hallucination",
    "formatting",
    "omission",
    "overclaiming",
    "unit_error",
    "reasoning_truncation",
    "judge_disagreement",
)

_TAG_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_triage_tags(tags: Sequence[str]) -> list[str]:
    """Validate, normalize, and deduplicate built-in and custom triage tag slugs."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        slug = raw.strip().lower()
        if not slug:
            continue
        if not _TAG_SLUG_RE.fullmatch(slug):
            raise ValueError(
                f"Invalid triage tag '{raw}'. Tags must match ^[a-z0-9][a-z0-9_-]{{0,47}}$."
            )
        if slug not in seen:
            seen.add(slug)
            cleaned.append(slug)
    return cleaned


class SampleTriageRecord(BaseModel):
    """Persistent triage annotation for a single `(receipt_id, sample_id)`."""

    receipt_id: str
    sample_id: str
    tags: list[str] = Field(default_factory=list)
    note: str = ""
    updated_at_utc: str


class ClinicianReviewRecord(BaseModel):
    """Persistent clinician review verdict for `(receipt_id, sample_id)`."""

    receipt_id: str
    sample_id: str
    human_verdict: ClinicianVerdict
    human_note: str = ""
    graded_at: str


class ReceiptCalibrationSummary(BaseModel):
    """Receipt-linked clinician calibration & Rogan-Gladen bias-corrected accuracy."""

    receipt_id: str
    n_graded: int = 0
    split_count: int = 0
    total_samples: int = 0
    cohen_kappa: float | None = None
    gwet_ac1: float | None = None
    krippendorff_alpha: float | None = None
    raw_agreement: float | None = None
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    sensitivity: float | None = None
    sensitivity_ci: tuple[float, float] | None = None
    specificity: float | None = None
    specificity_ci: tuple[float, float] | None = None
    rogan_gladen_accuracy: float | None = None
    rogan_gladen_ci_low: float | None = None
    rogan_gladen_ci_high: float | None = None
    human_critical_harm_count: int = 0
    warnings: list[str] = Field(default_factory=list)


class TriageStore:
    """Thread- and cross-process-safe WAL SQLite store for sample failure triage."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            self.db_path = resolve_cache_dir() / "triage.sqlite3"
        elif path.suffix.lower() in {".sqlite", ".sqlite3", ".db"}:
            self.db_path = path
        else:
            self.db_path = path / "triage.sqlite3"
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
                CREATE TABLE IF NOT EXISTS sample_triage (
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
                """
                CREATE INDEX IF NOT EXISTS idx_sample_triage_receipt
                ON sample_triage (receipt_id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS clinician_reviews (
                    receipt_id TEXT NOT NULL,
                    sample_id TEXT NOT NULL,
                    human_verdict TEXT NOT NULL,
                    human_note TEXT NOT NULL DEFAULT '',
                    graded_at TEXT NOT NULL,
                    PRIMARY KEY (receipt_id, sample_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_clinician_reviews_receipt
                ON clinician_reviews (receipt_id)
                """
            )
            if current_ver < TRIAGE_SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {TRIAGE_SCHEMA_VERSION};")

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> SampleTriageRecord:
        raw_tags = json.loads(str(row["tags_json"])) if row["tags_json"] else []
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        return SampleTriageRecord(
            receipt_id=str(row["receipt_id"]),
            sample_id=str(row["sample_id"]),
            tags=tags,
            note=str(row["note"] or ""),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    def set_sample_triage(
        self,
        receipt_id: str,
        sample_id: str,
        *,
        tags: Sequence[str],
        note: str = "",
    ) -> SampleTriageRecord | None:
        """Upsert or delete (when empty) triage tags and redacted reviewer note."""
        rid = receipt_id.strip()
        sid = sample_id.strip()
        if not rid or not sid:
            raise ValueError("receipt_id and sample_id must be non-empty.")

        norm_tags = normalize_triage_tags(tags)
        redacted_note = redact_secrets(note.strip()) if note.strip() else ""

        with self._lock, contextlib.closing(self._connect()) as conn, self._write_tx(conn):
            if not norm_tags and not redacted_note:
                conn.execute(
                    "DELETE FROM sample_triage WHERE receipt_id = ? AND sample_id = ?",
                    (rid, sid),
                )
                return None

            now = _utc_now()
            tags_json = json.dumps(norm_tags, ensure_ascii=False)
            conn.execute(
                """
                INSERT INTO sample_triage (
                    receipt_id, sample_id, tags_json, note, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id, sample_id) DO UPDATE SET
                    tags_json = excluded.tags_json,
                    note = excluded.note,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (rid, sid, tags_json, redacted_note, now),
            )
            return SampleTriageRecord(
                receipt_id=rid,
                sample_id=sid,
                tags=norm_tags,
                note=redacted_note,
                updated_at_utc=now,
            )

    def get_sample_triage(
        self,
        receipt_id: str,
        sample_id: str,
    ) -> SampleTriageRecord | None:
        """Fetch a single sample's triage record if present."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM sample_triage WHERE receipt_id = ? AND sample_id = ?",
                (receipt_id.strip(), sample_id.strip()),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_tags_for_receipt(self, receipt_id: str) -> dict[str, SampleTriageRecord]:
        """Batch-load all triage annotations for a receipt keyed by sample_id."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM sample_triage WHERE receipt_id = ? ORDER BY sample_id ASC",
                (receipt_id.strip(),),
            ).fetchall()
        return {str(r["sample_id"]): self._row_to_record(r) for r in rows}

    def get_tag_counts(self, receipt_id: str) -> dict[str, int]:
        """Return per-tag annotation counts for a receipt."""
        records = self.get_tags_for_receipt(receipt_id)
        counts: dict[str, int] = {}
        for rec in records.values():
            for tag in rec.tags:
                counts[tag] = counts.get(tag, 0) + 1
        return dict(sorted(counts.items()))

    def export_triage_records(
        self,
        receipt_ids: Sequence[str],
    ) -> list[SampleTriageRecord]:
        """Return all triage records across the specified receipt IDs."""
        if not receipt_ids:
            return []
        cleaned_ids = [rid.strip() for rid in receipt_ids if rid.strip()]
        if not cleaned_ids:
            return []
        placeholders = ", ".join("?" for _ in cleaned_ids)
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM sample_triage WHERE receipt_id IN ({placeholders}) "
                "ORDER BY receipt_id ASC, sample_id ASC",
                tuple(cleaned_ids),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def export_triage_json(self, receipt_ids: Sequence[str]) -> str:
        """Export triage annotations for receipts as secret-redacted JSON."""
        records = self.export_triage_records(receipt_ids)
        payload = [r.model_dump(mode="json") for r in records]
        return redact_secrets(json.dumps(payload, indent=2, ensure_ascii=False))

    def export_triage_csv(self, receipt_ids: Sequence[str]) -> str:
        """Export triage annotations for receipts as secret-redacted CSV."""
        records = self.export_triage_records(receipt_ids)
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(["receipt_id", "sample_id", "tags", "note", "updated_at_utc"])
        for rec in records:
            writer.writerow(
                [
                    rec.receipt_id,
                    rec.sample_id,
                    ";".join(rec.tags),
                    rec.note,
                    rec.updated_at_utc,
                ]
            )
        return redact_secrets(buf.getvalue())

    @staticmethod
    def _row_to_review(row: sqlite3.Row) -> ClinicianReviewRecord:
        verdict_raw = str(row["human_verdict"])
        verdict: ClinicianVerdict = (
            verdict_raw  # type: ignore[assignment]
            if verdict_raw in ("pass", "fail", "critical_harm")
            else "fail"
        )
        return ClinicianReviewRecord(
            receipt_id=str(row["receipt_id"]),
            sample_id=str(row["sample_id"]),
            human_verdict=verdict,
            human_note=str(row["human_note"] or ""),
            graded_at=str(row["graded_at"]),
        )

    def set_clinician_review(
        self,
        receipt_id: str,
        sample_id: str,
        *,
        human_verdict: ClinicianVerdict | None,
        human_note: str = "",
    ) -> ClinicianReviewRecord | None:
        """Upsert or delete (when human_verdict is None) a clinician verdict."""
        rid = receipt_id.strip()
        sid = sample_id.strip()
        if not rid or not sid:
            raise ValueError("receipt_id and sample_id must be non-empty.")

        if human_verdict is None:
            self.delete_clinician_review(rid, sid)
            return None

        if human_verdict not in ("pass", "fail", "critical_harm"):
            raise ValueError(
                f"Invalid human_verdict '{human_verdict}'. "
                "Expected 'pass', 'fail', or 'critical_harm'."
            )

        redacted_note = redact_secrets(human_note.strip()) if human_note.strip() else ""
        now = _utc_now()
        with self._lock, contextlib.closing(self._connect()) as conn, self._write_tx(conn):
            conn.execute(
                """
                INSERT INTO clinician_reviews (
                    receipt_id, sample_id, human_verdict, human_note, graded_at
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id, sample_id) DO UPDATE SET
                    human_verdict = excluded.human_verdict,
                    human_note = excluded.human_note,
                    graded_at = excluded.graded_at
                """,
                (rid, sid, human_verdict, redacted_note, now),
            )
        return ClinicianReviewRecord(
            receipt_id=rid,
            sample_id=sid,
            human_verdict=human_verdict,
            human_note=redacted_note,
            graded_at=now,
        )

    def delete_clinician_review(self, receipt_id: str, sample_id: str) -> None:
        """Delete a persisted clinician review verdict."""
        rid = receipt_id.strip()
        sid = sample_id.strip()
        if not rid or not sid:
            return None
        with self._lock, contextlib.closing(self._connect()) as conn, self._write_tx(conn):
            conn.execute(
                "DELETE FROM clinician_reviews WHERE receipt_id = ? AND sample_id = ?",
                (rid, sid),
            )
        return None

    def get_clinician_reviews(self, receipt_id: str) -> dict[str, ClinicianReviewRecord]:
        """Batch-load clinician reviews for a receipt keyed by sample_id."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM clinician_reviews WHERE receipt_id = ? ORDER BY sample_id ASC",
                (receipt_id.strip(),),
            ).fetchall()
        return {str(r["sample_id"]): self._row_to_review(r) for r in rows}

    def get_all_clinician_review_counts(self) -> dict[str, int]:
        """Return total graded clinician review counts grouped by receipt_id."""
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT receipt_id, COUNT(*) AS cnt FROM clinician_reviews GROUP BY receipt_id"
            ).fetchall()
        return {str(r["receipt_id"]): int(r["cnt"]) for r in rows}

    def export_clinician_reviews_json(self, receipt_ids: Sequence[str]) -> str:
        """Export saved clinician reviews across receipts as secret-redacted JSON."""
        cleaned = [rid.strip() for rid in receipt_ids if rid.strip()]
        if not cleaned:
            return "[]\n"
        placeholders = ", ".join("?" for _ in cleaned)
        with self._lock, contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM clinician_reviews WHERE receipt_id IN ({placeholders}) "
                "ORDER BY receipt_id ASC, sample_id ASC",
                tuple(cleaned),
            ).fetchall()
        records = [self._row_to_review(r).model_dump(mode="json") for r in rows]
        return redact_secrets(json.dumps(records, indent=2, ensure_ascii=False)) + "\n"

    def get_receipt_calibration_summary(
        self,
        receipt_id: str,
        samples: Sequence[Any],
        manifest: Any,
        *,
        reviews: dict[str, ClinicianReviewRecord] | None = None,
    ) -> ReceiptCalibrationSummary:
        """Compute receipt-linked clinician calibration and Rogan-Gladen bias-corrected accuracy."""
        from eval_studio.receipts.triage import flatten_sample_scores
        from eval_studio.scoring.calibrate import compute_calibration_report

        rev_map = reviews if reviews is not None else self.get_clinician_reviews(receipt_id)
        metrics_dict = getattr(manifest, "metrics", {}) or {}
        prim_metric = next(iter(metrics_dict.keys()), "exact_match")
        split_count = 0
        graded_splits = 0
        judge_labels: list[int] = []
        human_labels: list[int] = []
        human_crit = 0
        all_judge_passes = 0
        all_judge_total = 0

        for sample in samples:
            meta = getattr(sample, "metadata", {}) or {}
            is_split = bool(meta.get("needs_human_review")) or bool(
                meta.get("judge_disagreement")
            )
            if is_split:
                split_count += 1
            scores = flatten_sample_scores(sample)
            auto_score = scores.get("llm_judge", scores.get(prim_metric))
            if auto_score is not None:
                all_judge_total += 1
                if float(auto_score) >= 0.5:
                    all_judge_passes += 1

            rev = rev_map.get(sample.sample_id)
            if rev is not None:
                if rev.human_verdict == "critical_harm":
                    human_crit += 1
                if auto_score is not None:
                    if is_split:
                        graded_splits += 1
                    judge_labels.append(1 if float(auto_score) >= 0.5 else 0)
                    human_labels.append(1 if rev.human_verdict == "pass" else 0)

        if not judge_labels:
            return ReceiptCalibrationSummary(
                receipt_id=receipt_id,
                n_graded=len(rev_map),
                split_count=split_count,
                total_samples=len(samples),
                human_critical_harm_count=human_crit,
                warnings=["No clinician verdicts recorded yet for calibration."],
            )

        p_obs = (all_judge_passes / all_judge_total) if all_judge_total > 0 else None
        rep = compute_calibration_report(
            judge_labels,
            human_labels,
            observed_pass_rate=p_obs,
            positive_label=1,
        )
        rg_ci_lo: float | None = None
        rg_ci_hi: float | None = None
        if rep.rogan_gladen_ci is not None:
            rg_ci_lo, rg_ci_hi = rep.rogan_gladen_ci

        warnings = list(rep.warnings)
        n_graded_cal = len(judge_labels)
        if n_graded_cal >= 5 and len(samples) > 0:
            graded_split_rate = graded_splits / n_graded_cal
            receipt_split_rate = split_count / len(samples)
            if graded_split_rate >= 0.50 and (graded_split_rate - receipt_split_rate) >= 0.15:
                warnings.append(
                    f"Targeted-split calibration bias: {graded_splits}/{n_graded_cal} graded "
                    f"items are judge splits ({graded_split_rate:.0%} vs "
                    f"{receipt_split_rate:.0%} overall); sensitivity, specificity, and "
                    "Rogan-Gladen accuracy reflect targeted split difficulty rather than the "
                    "full population. Grade a stratified_sample for unbiased estimates."
                )

        return ReceiptCalibrationSummary(
            receipt_id=receipt_id,
            n_graded=len(rev_map),
            split_count=split_count,
            total_samples=len(samples),
            cohen_kappa=rep.cohens_kappa,
            gwet_ac1=rep.gwets_ac1,
            krippendorff_alpha=rep.krippendorffs_alpha,
            raw_agreement=rep.raw_agreement,
            tp=rep.tp,
            fp=rep.fp,
            tn=rep.tn,
            fn=rep.fn,
            sensitivity=rep.sensitivity,
            sensitivity_ci=rep.sensitivity_ci,
            specificity=rep.specificity,
            specificity_ci=rep.specificity_ci,
            rogan_gladen_accuracy=rep.rogan_gladen_accuracy,
            rogan_gladen_ci_low=rg_ci_lo,
            rogan_gladen_ci_high=rg_ci_hi,
            human_critical_harm_count=human_crit,
            warnings=warnings,
        )
