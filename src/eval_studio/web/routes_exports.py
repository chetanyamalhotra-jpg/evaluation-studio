"""1-Click Work Deliverables (Markdown/LaTeX tables, HTML report, OSF ZIP) & pairwise slices."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response

from eval_studio.cache.triage_store import TriageStore
from eval_studio.exports import (
    build_comparison_tables,
    build_reproducibility_bundle,
    build_standalone_html_report,
)
from eval_studio.gateway.secrets import redact_secrets
from eval_studio.receipts.triage import filter_pairwise_samples
from eval_studio.tasks.slice_export import export_slice_as_byot_task
from eval_studio.web.routes_receipts import (
    _load_manifest_and_samples,
    _primary_metric_name,
    _resolve_receipt_dir,
)
from eval_studio.web.schemas import (
    CompareSliceExportRequest,
    ExportDeliverableRequest,
    ExportTablesResponse,
    SliceExportResponse,
)
from eval_studio.web.server import AppState, get_studio_state

router = APIRouter(prefix="/api/exports", tags=["exports"])
compare_router = APIRouter(prefix="/api/compare", tags=["compare"])

StateDep = Annotated[AppState, Depends(get_studio_state)]


def _resolve_export_dirs(
    receipt_ids: list[str],
    state: AppState,
    *,
    include_unreportable: bool,
) -> list[Path]:
    dirs: list[Path] = []
    for rid in receipt_ids:
        rdir = _resolve_receipt_dir(rid, state)
        manifest, _ = _load_manifest_and_samples(rdir)
        is_tainted = (not manifest.reportable) or (
            "selection_biased_metric_rerun" in manifest.audit_flags
        )
        if is_tainted and not include_unreportable:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Receipt '{rid}' is marked non-reportable (selection_biased_metric_rerun). "
                    "Pass include_unreportable=true to export it as exploratory."
                ),
            )
        dirs.append(rdir)
    return dirs


@router.post("/tables", response_model=ExportTablesResponse)
def export_tables_endpoint(
    payload: ExportDeliverableRequest,
    state: StateDep,
) -> ExportTablesResponse:
    """Return publication-ready Markdown and booktabs LaTeX comparison tables."""
    dirs = _resolve_export_dirs(
        payload.receipt_ids,
        state,
        include_unreportable=payload.include_unreportable,
    )
    store = TriageStore(state.effective_cache_dir())
    try:
        res = build_comparison_tables(
            dirs,
            baseline_id=payload.baseline_id,
            metrics=payload.metrics,
            include_unreportable=payload.include_unreportable,
            cluster_by=payload.cluster_by,
            bootstrap_mode=payload.bootstrap_mode,
            triage_store=store,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from None
    return ExportTablesResponse(
        markdown=res.markdown,
        latex=res.latex,
        warnings=res.warnings,
        included_receipt_ids=res.included_receipt_ids,
        excluded_unreportable_ids=res.excluded_unreportable_ids,
        primary_metric=res.primary_metric,
    )


@router.post("/html")
def export_html_endpoint(
    payload: ExportDeliverableRequest,
    state: StateDep,
) -> Response:
    """Generate and download a self-contained offline HTML report."""
    dirs = _resolve_export_dirs(
        payload.receipt_ids,
        state,
        include_unreportable=payload.include_unreportable,
    )
    store = TriageStore(state.effective_cache_dir())
    try:
        html_str = build_standalone_html_report(
            dirs,
            baseline_id=payload.baseline_id,
            metrics=payload.metrics,
            include_unreportable=payload.include_unreportable,
            triage_store=store,
            cluster_by=payload.cluster_by,
            bootstrap_mode=payload.bootstrap_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from None
    return Response(
        content=html_str.encode("utf-8"),
        media_type="text/html; charset=utf-8",
        headers={
            "Content-Disposition": 'attachment; filename="evaluation-studio-report.html"'
        },
    )


@router.post("/bundle")
def export_bundle_endpoint(
    payload: ExportDeliverableRequest,
    state: StateDep,
) -> Response:
    """Generate and download a verifiable OSF-ready reproducibility ZIP bundle."""
    dirs = _resolve_export_dirs(
        payload.receipt_ids,
        state,
        include_unreportable=payload.include_unreportable,
    )
    store = TriageStore(state.effective_cache_dir())
    try:
        zip_bytes = build_reproducibility_bundle(
            dirs,
            baseline_id=payload.baseline_id,
            metrics=payload.metrics,
            include_unreportable=payload.include_unreportable,
            triage_store=store,
            cluster_by=payload.cluster_by,
            bootstrap_mode=payload.bootstrap_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from None
    return Response(
        content=zip_bytes,
        media_type="application/zip",
        headers={
            "Content-Disposition": (
                'attachment; filename="evaluation-studio-reproducibility-bundle.zip"'
            )
        },
    )


@compare_router.post("/export-slice", response_model=SliceExportResponse)
def export_compare_slice_endpoint(
    payload: CompareSliceExportRequest,
    state: StateDep,
) -> SliceExportResponse:
    """Export a pairwise disagreement triage slice as a runnable Tier 1 BYOT task pack."""
    base_dir = _resolve_receipt_dir(payload.baseline_id, state)
    chal_dir = _resolve_receipt_dir(payload.challenger_id, state)
    base_manifest, base_samples = _load_manifest_and_samples(base_dir)
    _, chal_samples = _load_manifest_and_samples(chal_dir)

    metric = payload.metric or _primary_metric_name(base_manifest) or "exact_match"
    store = TriageStore(state.effective_cache_dir())
    tmap_a = store.get_tags_for_receipt(base_dir.name)
    tmap_b = store.get_tags_for_receipt(chal_dir.name)

    selected = filter_pairwise_samples(
        base_samples,
        chal_samples,
        metric=metric,
        pairwise_filter=payload.pairwise_filter,
        tag=payload.tag,
        triage_map_a=tmap_a,
        triage_map_b=tmap_b,
    )
    try:
        res = export_slice_as_byot_task(
            samples=selected,
            tasks_dir=state.config.tasks_dir,
            slug=payload.slug,
            source_receipt_ids=[base_dir.name, chal_dir.name],
            triage_filter=f"pairwise:{payload.pairwise_filter}",
            failure_tags=[payload.tag] if payload.tag else (),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=redact_secrets(str(exc))) from None

    ws = state.config.workspace_dir.resolve()
    rel_task = (
        res.task_path.relative_to(ws).as_posix()
        if res.task_path.is_relative_to(ws)
        else res.task_path.as_posix()
    )
    rel_ds = (
        res.dataset_path.relative_to(ws).as_posix()
        if res.dataset_path.is_relative_to(ws)
        else res.dataset_path.as_posix()
    )
    return SliceExportResponse(
        task_name=res.task_name,
        task_path=rel_task,
        dataset_path=rel_ds,
        num_samples=res.num_samples,
        output_type=res.output_type,
        metrics=res.metrics,
    )
