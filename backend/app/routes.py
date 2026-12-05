"""Versioned REST and SSE endpoints for Semantrix."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncGenerator, Literal
import uuid

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
import numpy as np
from sqlalchemy import asc, desc, func, select

from app.schemas import (
    BatchClusterGroupOut,
    BatchIngestRequest,
    BatchIngestResponse,
    CandidateOut,
    ClusterDetailResponse,
    ClusterEventOut,
    ClusterListResponse,
    ClusterMapClusterOut,
    ClusterMapPointOut,
    ClusterMapResponse,
    ClusterSummaryOut,
    EventFeedResponse,
    IngestRecordRequest,
    IngestRecordResponse,
    LifecycleActionOut,
    LLMCallOut,
    ManualMergeRequest,
    MergeSuggestionOut,
    RecordDetailResponse,
    RecordOut,
    ResetDemoResponse,
    SummarizeClusterResponse,
    SystemStatsResponse,
)
from semantrix_core.clustering import AssignmentResult
from semantrix_core.models import Cluster, ClusterEvent, LLMCall, Record


router = APIRouter(prefix="/api/v1", tags=["semantrix"])


def _parse_json_dict(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    try:
        val = json.loads(raw)
        return val if isinstance(val, dict) else {"value": val}
    except json.JSONDecodeError:
        return None


def _cluster_to_out(c: Cluster) -> ClusterSummaryOut:
    return ClusterSummaryOut(
        id=c.id,
        label=c.label,
        summary=c.summary,
        size=c.size,
        confidence=c.confidence,
        medoid_record_id=c.medoid_record_id,
        status=c.status,
        created_at=c.created_at,
        updated_at=c.updated_at,
    )


def _record_to_out(r: Record) -> RecordOut:
    return RecordOut(
        id=r.id,
        source=r.source,
        title=r.title,
        body=r.body,
        clean_text=r.clean_text,
        cluster_id=r.cluster_id,
        assignment_method=r.assignment_method,
        similarity_score=r.similarity_score,
        source_created_at=r.source_created_at,
        ingested_at=r.ingested_at,
    )


def _event_to_out(ev: ClusterEvent) -> ClusterEventOut:
    return ClusterEventOut(
        id=ev.id,
        cluster_id=ev.cluster_id,
        event_type=ev.event_type,
        reason=ev.reason,
        evidence=_parse_json_dict(ev.evidence_json),
        created_at=ev.created_at,
    )


def _llm_to_out(row: LLMCall) -> LLMCallOut:
    return LLMCallOut(
        id=row.id,
        record_id=row.record_id,
        candidate_cluster_id=row.candidate_cluster_id,
        provider=row.provider,
        model=row.model,
        purpose=row.purpose,
        decision=row.decision,
        explanation=row.explanation,
        prompt_tokens=row.prompt_tokens,
        completion_tokens=row.completion_tokens,
        latency_ms=row.latency_ms,
        estimated_cost_usd=row.estimated_cost_usd,
        status=row.status,
        created_at=row.created_at,
    )


def _assignment_to_response(res: AssignmentResult) -> IngestRecordResponse:
    lc = None
    if res.lifecycle is not None:
        lc = LifecycleActionOut(
            merged_into_cluster_id=res.lifecycle.merged_into_cluster_id,
            retired_merged_cluster_id=res.lifecycle.retired_merged_cluster_id,
            split_origin_cluster_id=res.lifecycle.split_origin_cluster_id,
            split_child_ids=list(res.lifecycle.split_child_ids) if res.lifecycle.split_child_ids else None,
            emerging_flagged_cluster_id=res.lifecycle.emerging_flagged_cluster_id,
        )
    return IngestRecordResponse(
        record_id=res.record_id,
        cluster_id=res.cluster_id,
        decision=res.decision,
        top_similarity=round(float(res.top_similarity), 4),
        candidate_cluster_id=res.candidate_cluster_id,
        candidates=[CandidateOut(cluster_id=cid, similarity=round(float(sim), 4)) for cid, sim in res.candidates],
        was_ambiguous=res.was_ambiguous,
        skipped_idempotent=res.skipped_idempotent,
        llm_decision=res.llm_decision,
        llm_explanation=res.llm_explanation,
        llm_status=res.llm_status,
        lifecycle=lc,
    )


def _compute_stats_sync(app_state) -> SystemStatsResponse:
    with app_state.session_factory() as session:
        total_records = session.scalar(select(func.count()).select_from(Record)) or 0
        total_clusters = session.scalar(select(func.count()).select_from(Cluster)) or 0
        active_clusters = session.scalar(select(func.count()).select_from(Cluster).where(Cluster.status == "active")) or 0
        merged_clusters = session.scalar(select(func.count()).select_from(Cluster).where(Cluster.status == "merged")) or 0
        split_clusters = session.scalar(select(func.count()).select_from(Cluster).where(Cluster.status == "split")) or 0
        avg_conf = session.scalar(select(func.avg(Cluster.confidence)).where(Cluster.status == "active")) or 0.0
        emerging_count = (
            session.scalar(
                select(func.count()).select_from(ClusterEvent).where(ClusterEvent.event_type == "emerging_issue_flagged")
            )
            or 0
        )

        method_rows = session.execute(
            select(Record.assignment_method, func.count()).group_by(Record.assignment_method)
        ).all()
        method_counts = {(m or "unknown"): int(cnt) for m, cnt in method_rows}

        llm_total = session.scalar(select(func.count()).select_from(LLMCall)) or 0
        llm_fallbacks = (
            session.scalar(select(func.count()).select_from(LLMCall).where(LLMCall.status == "fallback_on_error")) or 0
        )
        prompt_toks = session.scalar(select(func.coalesce(func.sum(LLMCall.prompt_tokens), 0))) or 0
        comp_toks = session.scalar(select(func.coalesce(func.sum(LLMCall.completion_tokens), 0))) or 0
        total_cost = session.scalar(select(func.coalesce(func.sum(LLMCall.estimated_cost_usd), 0.0))) or 0.0

    adjudicator = getattr(app_state.clusterer, "adjudicator", None)
    provider = getattr(adjudicator, "provider_name", "none") if adjudicator is not None else "none"

    return SystemStatsResponse(
        total_records=int(total_records),
        total_clusters=int(total_clusters),
        active_clusters=int(active_clusters),
        merged_clusters=int(merged_clusters),
        split_clusters=int(split_clusters),
        avg_cluster_confidence=round(float(avg_conf), 4),
        emerging_events_count=int(emerging_count),
        assignment_method_counts=method_counts,
        llm_total_calls=int(llm_total),
        llm_fallback_calls=int(llm_fallbacks),
        llm_total_prompt_tokens=int(prompt_toks),
        llm_total_completion_tokens=int(comp_toks),
        llm_total_estimated_cost_usd=round(float(total_cost), 6),
        llm_provider=provider,
    )


def _ingest_sync_locked(
    app_state,
    record_id: str,
    title: str,
    body: str,
    clean_text: str,
    vector: np.ndarray,
    source_created_at: Any,
    source: str,
) -> AssignmentResult:
    """Serialize write mutations across SQLite + CentroidIndex under a threading lock."""
    with app_state.ingest_lock:
        return app_state.clusterer.ingest_record(
            record_id=record_id,
            title=title,
            body=body,
            clean_text=clean_text,
            vector=vector,
            source_created_at=source_created_at,
            source=source,
        )


@router.post("/records/ingest", response_model=IngestRecordResponse)
async def ingest_record(payload: IngestRecordRequest, request: Request) -> IngestRecordResponse:
    """Embed and incrementally cluster an incoming text record (CPU embedding offloaded via asyncio.to_thread)."""
    app_state = request.app.state
    record_id = payload.record_id or f"rec_{uuid.uuid4().hex[:12]}"
    clean_text = f"{payload.title}\n\n{payload.body}".strip() if payload.body.strip() else payload.title

    # CPU-bound ONNX embedding offloaded from the asyncio event loop
    vectors = await asyncio.to_thread(app_state.embedder.embed_texts, [clean_text], 1)
    vector = vectors[0]

    # DB + centroid index mutation offloaded to threadpool under write lock
    res = await asyncio.to_thread(
        _ingest_sync_locked,
        app_state,
        record_id,
        payload.title,
        payload.body,
        clean_text,
        vector,
        payload.source_created_at,
        payload.source,
    )
    return _assignment_to_response(res)


def _ingest_batch_sync(
    app_state,
    prepared: list[tuple[str, str, str, str, np.ndarray]],
    source: str,
) -> BatchIngestResponse:
    """Ingest pre-embedded batch items sequentially under write lock and return grouped clusters."""
    llm_calls_made = 0
    touched_cluster_ids: set[str] = set()

    with app_state.ingest_lock:
        for rec_id, title, body, clean_text, vec in prepared:
            res = app_state.clusterer.ingest_record(
                record_id=rec_id,
                title=title,
                body=body,
                clean_text=clean_text,
                vector=vec,
                source_created_at=None,
                source=source,
            )
            touched_cluster_ids.add(res.cluster_id)
            if res.llm_status is not None or res.llm_decision is not None:
                llm_calls_made += 1

    with app_state.session_factory() as session:
        clusters = session.scalars(
            select(Cluster)
            .where(Cluster.status == "active")
            .order_by(desc(Cluster.size), desc(Cluster.confidence), asc(Cluster.id))
        ).all()

        groups: list[BatchClusterGroupOut] = []
        for cl in clusters:
            members = session.scalars(
                select(Record)
                .where(Record.cluster_id == cl.id)
                .order_by(desc(Record.similarity_score), asc(Record.id))
            ).all()
            groups.append(
                BatchClusterGroupOut(
                    cluster_id=cl.id,
                    label=cl.label,
                    summary=cl.summary,
                    size=cl.size,
                    confidence=cl.confidence,
                    members=[_record_to_out(m) for m in members],
                )
            )

    return BatchIngestResponse(
        processed=len(prepared),
        total_clusters=len(groups),
        llm_calls_made=llm_calls_made,
        clusters=groups,
    )


@router.post("/records/ingest-batch", response_model=BatchIngestResponse)
async def ingest_record_batch(payload: BatchIngestRequest, request: Request) -> BatchIngestResponse:
    """Batch-embed and cluster user-submitted questions or responses, optionally resetting prior state."""
    app_state = request.app.state
    if payload.reset_before:
        await asyncio.to_thread(_reset_state_sync, app_state)

    clean_texts: list[str] = []
    meta_rows: list[tuple[str, str, str, str]] = []
    for idx, item in enumerate(payload.items, start=1):
        rec_id = item.record_id or f"usr_{idx:03d}_{uuid.uuid4().hex[:6]}"
        clean_text = f"{item.title}\n\n{item.body}".strip() if item.body.strip() else item.title
        clean_texts.append(clean_text)
        meta_rows.append((rec_id, item.title, item.body, clean_text))

    vectors = await asyncio.to_thread(app_state.embedder.embed_texts, clean_texts, 64)
    prepared = [
        (rec_id, title, body, clean_text, vectors[i])
        for i, (rec_id, title, body, clean_text) in enumerate(meta_rows)
    ]
    return await asyncio.to_thread(_ingest_batch_sync, app_state, prepared, payload.source)


@router.get("/clusters", response_model=ClusterListResponse)
def list_clusters(
    request: Request,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    status: Literal["active", "merged", "split", "all"] = Query(default="active"),
    search: str | None = Query(default=None, max_length=200),
    min_size: int = Query(default=1, ge=0),
    sort_by: Literal["size", "confidence", "updated_at", "created_at"] = Query(default="size"),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
) -> ClusterListResponse:
    """List and filter clusters with pagination backed directly by SQLite."""
    app_state = request.app.state
    sort_cols = {
        "size": Cluster.size,
        "confidence": Cluster.confidence,
        "updated_at": Cluster.updated_at,
        "created_at": Cluster.created_at,
    }
    order_fn = desc if sort_order == "desc" else asc

    with app_state.session_factory() as session:
        stmt = select(Cluster)
        count_stmt = select(func.count()).select_from(Cluster)

        if status != "all":
            stmt = stmt.where(Cluster.status == status)
            count_stmt = count_stmt.where(Cluster.status == status)
        if min_size > 0:
            stmt = stmt.where(Cluster.size >= min_size)
            count_stmt = count_stmt.where(Cluster.size >= min_size)
        if search and search.strip():
            pattern = f"%{search.strip()}%"
            stmt = stmt.where(Cluster.label.ilike(pattern))
            count_stmt = count_stmt.where(Cluster.label.ilike(pattern))

        total = int(session.scalar(count_stmt) or 0)
        offset = (page - 1) * page_size
        rows = session.scalars(
            stmt.order_by(order_fn(sort_cols[sort_by]), desc(Cluster.updated_at)).offset(offset).limit(page_size)
        ).all()

    return ClusterListResponse(
        items=[_cluster_to_out(c) for c in rows],
        total=total,
        page=page,
        page_size=page_size,
        has_next=(offset + len(rows)) < total,
    )


@router.get("/clusters/{cluster_id}", response_model=ClusterDetailResponse)
def get_cluster_detail(cluster_id: str, request: Request) -> ClusterDetailResponse:
    """Fetch a single cluster with its members, lifecycle event log, and LLM calls."""
    with request.app.state.session_factory() as session:
        cluster = session.get(Cluster, cluster_id)
        if cluster is None:
            raise HTTPException(status_code=404, detail=f"Cluster '{cluster_id}' not found")

        members = session.scalars(
            select(Record).where(Record.cluster_id == cluster_id).order_by(desc(Record.similarity_score))
        ).all()
        events = session.scalars(
            select(ClusterEvent).where(ClusterEvent.cluster_id == cluster_id).order_by(desc(ClusterEvent.id))
        ).all()
        llm_calls = session.scalars(
            select(LLMCall).where(LLMCall.candidate_cluster_id == cluster_id).order_by(desc(LLMCall.id))
        ).all()

    suggested = request.app.state.clusterer.suggest_merge_candidates(cluster_id, limit=3)

    return ClusterDetailResponse(
        cluster=_cluster_to_out(cluster),
        members=[_record_to_out(m) for m in members],
        events=[_event_to_out(ev) for ev in events],
        llm_calls=[_llm_to_out(call) for call in llm_calls],
        suggested_merges=[MergeSuggestionOut(**item) for item in suggested],
    )


@router.post("/clusters/{cluster_id}/merge", response_model=LifecycleActionOut)
async def merge_cluster_manual(
    cluster_id: str,
    payload: ManualMergeRequest,
    request: Request,
) -> LifecycleActionOut:
    """Human-in-the-loop override: merge `cluster_id` into `payload.target_cluster_id`."""
    app_state = request.app.state

    def _run():
        with app_state.ingest_lock:
            return app_state.clusterer.manual_merge(
                source_cluster_id=cluster_id,
                target_cluster_id=payload.target_cluster_id,
            )

    try:
        res = await asyncio.to_thread(_run)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return LifecycleActionOut(
        merged_into_cluster_id=res.merged_into_cluster_id,
        retired_merged_cluster_id=res.retired_merged_cluster_id,
    )


@router.post("/clusters/{cluster_id}/split", response_model=LifecycleActionOut)
async def split_cluster_manual(cluster_id: str, request: Request) -> LifecycleActionOut:
    """Human-in-the-loop override: split an active cluster into two child clusters."""
    app_state = request.app.state

    def _run():
        with app_state.ingest_lock:
            return app_state.clusterer.manual_split(cluster_id, embedder=app_state.embedder)

    try:
        res = await asyncio.to_thread(_run)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return LifecycleActionOut(
        split_origin_cluster_id=res.split_origin_cluster_id,
        split_child_ids=list(res.split_child_ids) if res.split_child_ids else None,
    )


@router.post("/clusters/{cluster_id}/summarize", response_model=SummarizeClusterResponse)
async def summarize_cluster(cluster_id: str, request: Request) -> SummarizeClusterResponse:
    """Generate and persist an LLM summary/label for a cluster."""
    app_state = request.app.state
    with app_state.session_factory() as session:
        cluster = session.get(Cluster, cluster_id)
        if cluster is None:
            raise HTTPException(status_code=404, detail=f"Cluster '{cluster_id}' not found")

    if app_state.clusterer.adjudicator is None:
        raise HTTPException(status_code=400, detail="No LLMAdjudicator configured")

    summary_res = await asyncio.to_thread(app_state.clusterer.summarize_and_save_cluster, cluster_id)
    if summary_res is None:
        raise HTTPException(status_code=404, detail=f"Cluster '{cluster_id}' has no member texts to summarize")

    return SummarizeClusterResponse(
        cluster_id=cluster_id,
        label=summary_res.label,
        summary=summary_res.summary,
        provider=summary_res.provider,
        model=summary_res.model,
        status=summary_res.status,
        estimated_cost_usd=summary_res.estimated_cost_usd,
    )


@router.get("/records/{record_id}", response_model=RecordDetailResponse)
def get_record_detail(record_id: str, request: Request) -> RecordDetailResponse:
    """Fetch a record's assignment state, cluster context, and LLM adjudication history."""
    with request.app.state.session_factory() as session:
        rec = session.get(Record, record_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Record '{record_id}' not found")

        cluster = session.get(Cluster, rec.cluster_id) if rec.cluster_id else None
        events = (
            session.scalars(
                select(ClusterEvent).where(ClusterEvent.cluster_id == rec.cluster_id).order_by(desc(ClusterEvent.id))
            ).all()
            if rec.cluster_id
            else []
        )
        llm_calls = session.scalars(
            select(LLMCall).where(LLMCall.record_id == record_id).order_by(desc(LLMCall.id))
        ).all()

    return RecordDetailResponse(
        record=_record_to_out(rec),
        cluster=_cluster_to_out(cluster) if cluster is not None else None,
        cluster_events=[_event_to_out(ev) for ev in events],
        llm_calls=[_llm_to_out(c) for c in llm_calls],
    )


@router.get("/events", response_model=EventFeedResponse)
def list_events(
    request: Request,
    event_type: str | None = Query(default=None, max_length=64),
    limit: int = Query(default=50, ge=1, le=200),
) -> EventFeedResponse:
    """Return recent cluster lifecycle events."""
    with request.app.state.session_factory() as session:
        stmt = select(ClusterEvent)
        count_stmt = select(func.count()).select_from(ClusterEvent)
        if event_type:
            stmt = stmt.where(ClusterEvent.event_type == event_type)
            count_stmt = count_stmt.where(ClusterEvent.event_type == event_type)
        total = int(session.scalar(count_stmt) or 0)
        rows = session.scalars(stmt.order_by(desc(ClusterEvent.id)).limit(limit)).all()

    return EventFeedResponse(items=[_event_to_out(ev) for ev in rows], total=total)


@router.get("/stats", response_model=SystemStatsResponse)
def get_stats(request: Request) -> SystemStatsResponse:
    """Return aggregate record, cluster, lifecycle, and LLM cost metrics."""
    return _compute_stats_sync(request.app.state)


def _project_vectors_to_2d(vectors: np.ndarray, method: Literal["tsne", "pca"]) -> np.ndarray:
    """Project high-dimensional embeddings to normalized [8, 92] 2D coordinates."""
    n = vectors.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if n == 1:
        return np.array([[50.0, 50.0]], dtype=np.float32)

    coords: np.ndarray | None = None
    if method == "tsne" and n >= 4:
        try:
            from sklearn.manifold import TSNE

            perplexity = float(min(12.0, max(2.0, (n - 1) / 3.0)))
            tsne = TSNE(
                n_components=2,
                metric="cosine",
                perplexity=perplexity,
                init="pca",
                learning_rate="auto",
                random_state=42,
                max_iter=500,
            )
            coords = tsne.fit_transform(vectors.astype(np.float32))
        except Exception:
            coords = None

    if coords is None:
        centered = vectors.astype(np.float32) - np.mean(vectors, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        if vt.shape[0] >= 2:
            coords = centered @ vt[:2].T
        else:
            coords = np.column_stack([centered @ vt[0], np.zeros(n, dtype=np.float32)])

    # Normalize each axis into [8, 92] so edge points never clip inside SVG viewport
    out = np.empty((n, 2), dtype=np.float32)
    for axis in (0, 1):
        col = coords[:, axis]
        span = float(np.max(col) - np.min(col))
        if span < 1e-6:
            out[:, axis] = 50.0
        else:
            out[:, axis] = 8.0 + ((col - float(np.min(col))) / span) * 84.0
    return out


def _build_cluster_map_sync(app_state, limit: int, method: Literal["tsne", "pca"]) -> ClusterMapResponse:
    """Load recent clustered records, resolve embeddings, and compute 2D coordinates."""
    with app_state.session_factory() as session:
        rows = session.execute(
            select(Record, Cluster)
            .join(Cluster, Record.cluster_id == Cluster.id)
            .order_by(asc(Record.id))
            .limit(limit)
        ).all()

    if not rows:
        return ClusterMapResponse(method=method, total_points=0, points=[], clusters=[])

    # Resolve vectors from in-memory cache first, batch-embedding only missing texts
    member_cache = getattr(app_state.clusterer, "_member_vectors", {})
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    vectors_list: list[np.ndarray | None] = []

    for idx, (rec, _cl) in enumerate(rows):
        cached = member_cache.get(rec.id)
        if cached is not None:
            vectors_list.append(np.asarray(cached, dtype=np.float32))
        else:
            vectors_list.append(None)
            missing_indices.append(idx)
            missing_texts.append(rec.clean_text)

    if missing_texts:
        computed = app_state.embedder.embed_texts(missing_texts, batch_size=64)
        for pos, vec in zip(missing_indices, computed):
            vectors_list[pos] = np.asarray(vec, dtype=np.float32)
            rec_id = rows[pos][0].id
            member_cache[rec_id] = vectors_list[pos]

    matrix = np.vstack([v for v in vectors_list if v is not None])
    coords = _project_vectors_to_2d(matrix, method=method)

    points: list[ClusterMapPointOut] = []
    grouped_coords: dict[str, list[tuple[float, float]]] = {}
    cluster_meta: dict[str, Cluster] = {}

    for (rec, cl), (px, py) in zip(rows, coords):
        x_val = round(float(px), 2)
        y_val = round(float(py), 2)
        points.append(
            ClusterMapPointOut(
                record_id=rec.id,
                title=rec.title,
                cluster_id=cl.id,
                cluster_label=cl.label,
                cluster_size=cl.size,
                cluster_status=cl.status,
                is_medoid=(cl.medoid_record_id == rec.id),
                assignment_method=rec.assignment_method,
                similarity_score=rec.similarity_score,
                x=x_val,
                y=y_val,
            )
        )
        grouped_coords.setdefault(cl.id, []).append((x_val, y_val))
        cluster_meta[cl.id] = cl

    clusters_out: list[ClusterMapClusterOut] = []
    for cid, pts in grouped_coords.items():
        cl = cluster_meta[cid]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        max_dist = max((((p[0] - cx) ** 2 + (p[1] - cy) ** 2) ** 0.5 for p in pts), default=0.0)
        clusters_out.append(
            ClusterMapClusterOut(
                cluster_id=cid,
                label=cl.label,
                size=cl.size,
                confidence=cl.confidence,
                status=cl.status,
                center_x=round(cx, 2),
                center_y=round(cy, 2),
                radius=round(max_dist + 2.8, 2),
            )
        )

    clusters_out.sort(key=lambda c: (-c.size, c.cluster_id))
    return ClusterMapResponse(
        method=method,
        total_points=len(points),
        points=points,
        clusters=clusters_out,
    )


@router.get("/analytics/cluster-map", response_model=ClusterMapResponse)
async def get_cluster_map(
    request: Request,
    limit: int = Query(default=300, ge=1, le=500),
    method: Literal["tsne", "pca"] = Query(default="tsne"),
) -> ClusterMapResponse:
    """Return 2D projected coordinates for ingested records and their assigned clusters."""
    return await asyncio.to_thread(_build_cluster_map_sync, request.app.state, limit, method)


def _reset_state_sync(app_state) -> tuple[int, int]:
    """Clear SQLite tables and reset the centroid index for fresh replay demos."""
    with app_state.ingest_lock:
        with app_state.session_factory() as session:
            rec_count = int(session.scalar(select(func.count()).select_from(Record)) or 0)
            cl_count = int(session.scalar(select(func.count()).select_from(Cluster)) or 0)
            session.query(LLMCall).delete()
            session.query(ClusterEvent).delete()
            session.query(Record).delete()
            session.query(Cluster).delete()
            session.commit()
        app_state.clusterer._member_vectors.clear()
        if hasattr(app_state, "reset_centroid_index"):
            app_state.reset_centroid_index()
    return rec_count, cl_count


@router.post("/replay/reset", response_model=ResetDemoResponse)
def reset_replay_state(request: Request) -> ResetDemoResponse:
    """Reset SQLite and centroid index state so a live replay demo can restart cleanly."""
    cleared_records, cleared_clusters = _reset_state_sync(request.app.state)
    return ResetDemoResponse(
        status="reset",
        cleared_records=cleared_records,
        cleared_clusters=cleared_clusters,
    )


def _load_replay_stream_items(app_state, offset: int, limit: int) -> list[tuple[dict, np.ndarray | None]]:
    """Load up to `limit` chronological replay items from app_state override or working JSONL + vector cache."""
    override = getattr(app_state, "replay_items", None)
    if override is not None:
        return list(override[offset : offset + limit])

    settings = app_state.settings
    backend_root = Path(__file__).resolve().parents[1]
    dataset_path = Path(settings.working_dataset_path)
    if not dataset_path.is_absolute():
        dataset_path = (backend_root / dataset_path).resolve()

    used_fallback_demo = False
    if not dataset_path.exists():
        bundled_demo = backend_root / "demo_data" / "synthetic_dev_bugs.jsonl"
        if bundled_demo.is_file():
            dataset_path = bundled_demo
            used_fallback_demo = True
        else:
            raise HTTPException(status_code=404, detail=f"Replay dataset not found at {dataset_path}")

    cached_vectors: np.ndarray | None = None
    if not used_fallback_demo and settings.embeddings_cache_path.strip():
        cache_path = Path(settings.embeddings_cache_path)
        if not cache_path.is_absolute():
            cache_path = (backend_root / cache_path).resolve()
        if cache_path.is_file():
            cached_vectors = np.load(cache_path, allow_pickle=False)["vectors"]

    items: list[tuple[dict, np.ndarray | None]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if idx < offset:
                continue
            if len(items) >= limit:
                break
            rec = json.loads(line)
            vec = cached_vectors[idx] if cached_vectors is not None and idx < len(cached_vectors) else None
            items.append((rec, vec))
    return items


@router.get("/replay/stream")
async def stream_replay(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    delay_ms: int = Query(default=100, ge=0, le=5000),
    reset: bool = Query(default=False),
) -> StreamingResponse:
    """Stream chronological dataset replay over Server-Sent Events (SSE) with disconnect handling."""
    app_state = request.app.state
    if reset:
        await asyncio.to_thread(_reset_state_sync, app_state)

    items = await asyncio.to_thread(_load_replay_stream_items, app_state, offset, limit)

    async def event_generator() -> AsyncGenerator[str, None]:
        processed = 0
        for rec, cached_vec in items:
            if await request.is_disconnected():
                break

            vec = cached_vec
            if vec is None:
                vecs = await asyncio.to_thread(app_state.embedder.embed_texts, [str(rec["clean_text"])], 1)
                vec = vecs[0]

            res = await asyncio.to_thread(
                _ingest_sync_locked,
                app_state,
                str(rec["id"]),
                str(rec["title"]),
                str(rec.get("body", "")),
                str(rec["clean_text"]),
                vec,
                rec.get("creation_date"),
                "stackexchange_replay",
            )
            stats = await asyncio.to_thread(_compute_stats_sync, app_state)
            processed += 1

            payload = {
                "sequence": processed,
                "record": {
                    "id": str(rec["id"]),
                    "title": str(rec["title"]),
                    "creation_date": rec.get("creation_date"),
                },
                "assignment": _assignment_to_response(res).model_dump(),
                "stats": stats.model_dump(),
            }
            yield f"event: record_ingested\ndata: {json.dumps(payload)}\n\n"

            if delay_ms > 0:
                await asyncio.sleep(delay_ms / 1000.0)

        final_stats = await asyncio.to_thread(_compute_stats_sync, app_state)
        yield f"event: replay_complete\ndata: {json.dumps({'processed': processed, 'stats': final_stats.model_dump()})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
