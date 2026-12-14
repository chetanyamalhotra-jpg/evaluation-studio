"""Workspace Mission Control overview derived automatically from receipts & SQLite state."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends

from eval_studio.cache.run_state import RunStateStore
from eval_studio.cache.triage_store import TriageStore
from eval_studio.core.schema import ScoredSample
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.manifest import ReceiptManifest
from eval_studio.web.schemas import (
    ActiveRunItem,
    PendingHumanReviewItem,
    RunGroupSummary,
    SafetyFailureItem,
    WorkspaceOverviewResponse,
)
from eval_studio.web.server import AppState, get_studio_state

router = APIRouter(prefix="/api/workspace", tags=["workspace"])
StateDep = Annotated[AppState, Depends(get_studio_state)]


def _parse_iso_utc(raw: str) -> datetime | None:
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


@router.get("/overview", response_model=WorkspaceOverviewResponse)
def get_workspace_overview(state: StateDep) -> WorkspaceOverviewResponse:
    """Return Mission Control KPIs, attention queue, and auto-grouped run clusters."""
    cache_dir = state.effective_cache_dir()
    run_store = RunStateStore(cache_dir)
    triage_store = TriageStore(cache_dir)
    review_counts = triage_store.get_all_clinician_review_counts()

    # 1. Active & resumable jobs from RunStateStore
    active_and_resumable: list[ActiveRunItem] = []
    for rec in run_store.list_runs(limit=50):
        if rec.status in {"queued", "running", "failed", "budget_exceeded"}:
            cfg = rec.config_json or {}
            raw_limits = cfg.get("limits")
            limits: dict[str, Any] = raw_limits if isinstance(raw_limits, dict) else {}
            task_label = str(cfg.get("task_name") or Path(rec.task_path).stem or rec.task_path)
            model_label = str(cfg.get("model_id") or cfg.get("model_backend") or "unknown")
            max_cost = float(limits.get("max_cost_usd", 0.0) or 0.0)
            active_and_resumable.append(
                ActiveRunItem(
                    run_id=rec.run_id,
                    task_name=redact_secrets(task_label),
                    model_id=redact_secrets(model_label),
                    status=rec.status,
                    total_samples=rec.total_samples,
                    completed_samples=rec.completed_samples,
                    spent_usd=rec.spent_usd,
                    max_cost_usd=max_cost,
                    output_dir=rec.output_dir,
                    updated_at_utc=rec.updated_at_utc,
                )
            )

    # 2. Scan receipts/ manifests
    receipts_root = state.config.receipts_dir
    cutoff_7d = datetime.now(timezone.utc) - timedelta(days=7)
    spend_7d = 0.0
    runs_7d = 0
    safety_failures: list[SafetyFailureItem] = []
    pending_reviews: list[PendingHumanReviewItem] = []

    groups: dict[str, dict[str, Any]] = {}

    if receipts_root.is_dir():
        for entry in sorted(receipts_root.iterdir(), reverse=True):
            manifest_path = entry / "manifest.json"
            if not entry.is_dir() or not manifest_path.is_file():
                continue
            try:
                manifest = ReceiptManifest.model_validate_json(
                    manifest_path.read_text(encoding="utf-8")
                )
            except Exception:
                continue

            created_dt = _parse_iso_utc(manifest.created_at_utc)
            if created_dt is not None and created_dt >= cutoff_7d:
                runs_7d += 1
                spend_7d += float(manifest.total_cost_usd)

            if not manifest.safety_gate_passed:
                safety_failures.append(
                    SafetyFailureItem(
                        receipt_id=entry.name,
                        run_id=manifest.run_id,
                        model_id=redact_secrets(manifest.model_id),
                        task_name=redact_secrets(manifest.task_name),
                        critical_harm_count=manifest.critical_harm_count,
                        created_at_utc=manifest.created_at_utc,
                    )
                )

            # Judge split / human review queue detection
            split_count = 0
            total_samples = 0
            samples_path = entry / "samples.jsonl"
            if samples_path.is_file():
                try:
                    for raw_line in samples_path.read_text(encoding="utf-8").splitlines():
                        if not raw_line.strip():
                            continue
                        total_samples += 1
                        sample = ScoredSample.model_validate_json(raw_line)
                        if bool(sample.metadata.get("needs_human_review")) or bool(
                            sample.metadata.get("judge_disagreement")
                        ):
                            split_count += 1
                except Exception:
                    pass

            graded_count = review_counts.get(entry.name, 0)
            if split_count > 0 or manifest.critical_harm_count > 0:
                pending_reviews.append(
                    PendingHumanReviewItem(
                        receipt_id=entry.name,
                        task_name=redact_secrets(manifest.task_name),
                        model_id=redact_secrets(manifest.model_id),
                        split_count=split_count,
                        critical_harm_count=manifest.critical_harm_count,
                        graded_count=graded_count,
                        total_samples=total_samples,
                    )
                )

            # Auto-grouping: ablation_group_id -> source_paper_path -> task_name
            rc = manifest.redacted_config or {}
            ablation_gid = rc.get("ablation_group_id")
            if isinstance(ablation_gid, str) and ablation_gid.strip():
                g_key = f"ablation:{ablation_gid.strip()}"
                g_type = "ablation"
                g_label = ablation_gid.strip()
            elif manifest.source_paper_path:
                g_key = f"paper:{manifest.source_paper_path}"
                g_type = "paper"
                g_label = manifest.source_paper_path
            else:
                g_key = f"task:{manifest.task_name}"
                g_type = "task"
                g_label = manifest.task_name

            prim_metric = next(iter(manifest.metrics.keys()), None)
            prim_val = manifest.metrics[prim_metric].value if prim_metric else None

            grp = groups.get(g_key)
            if grp is None:
                groups[g_key] = {
                    "group_key": g_key,
                    "group_type": g_type,
                    "label": redact_secrets(g_label),
                    "receipt_ids": [entry.name],
                    "latest_created_at_utc": manifest.created_at_utc,
                    "best_score": prim_val,
                    "primary_metric": prim_metric,
                    "has_safety_failure": not manifest.safety_gate_passed,
                    "has_unreportable": not manifest.reportable,
                }
            else:
                grp["receipt_ids"].append(entry.name)
                if manifest.created_at_utc > grp["latest_created_at_utc"]:
                    grp["latest_created_at_utc"] = manifest.created_at_utc
                if prim_val is not None and (
                    grp["best_score"] is None or prim_val > grp["best_score"]
                ):
                    grp["best_score"] = prim_val
                if not manifest.safety_gate_passed:
                    grp["has_safety_failure"] = True
                if not manifest.reportable:
                    grp["has_unreportable"] = True

    run_groups = [
        RunGroupSummary(**g)
        for g in sorted(
            groups.values(),
            key=lambda x: str(x["latest_created_at_utc"]),
            reverse=True,
        )[:25]
    ]

    return WorkspaceOverviewResponse(
        active_and_resumable_runs=active_and_resumable,
        spend_7d_usd=round(spend_7d, 6),
        total_runs_7d=runs_7d,
        safety_gate_failures=safety_failures,
        pending_human_reviews=pending_reviews,
        run_groups=run_groups,
    )
