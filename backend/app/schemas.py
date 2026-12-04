"""Pydantic request and response schemas for the Semantrix FastAPI layer."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field, field_validator


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Any | None = None


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


class IngestRecordRequest(BaseModel):
    record_id: str | None = Field(default=None, max_length=64)
    title: str = Field(..., min_length=1, max_length=500)
    body: str = Field(default="", max_length=20000)
    source: str = Field(default="api", min_length=1, max_length=64)
    source_created_at: datetime | None = None

    @field_validator("title")
    @classmethod
    def _strip_non_empty_title(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("title must not be blank")
        return cleaned


class LifecycleActionOut(BaseModel):
    merged_into_cluster_id: str | None = None
    retired_merged_cluster_id: str | None = None
    split_origin_cluster_id: str | None = None
    split_child_ids: list[str] | None = None
    emerging_flagged_cluster_id: str | None = None


class CandidateOut(BaseModel):
    cluster_id: str
    similarity: float


class IngestRecordResponse(BaseModel):
    record_id: str
    cluster_id: str
    decision: str
    top_similarity: float
    candidate_cluster_id: str | None = None
    candidates: list[CandidateOut] = Field(default_factory=list)
    was_ambiguous: bool = False
    skipped_idempotent: bool = False
    llm_decision: str | None = None
    llm_explanation: str | None = None
    llm_status: str | None = None
    lifecycle: LifecycleActionOut | None = None


class ClusterSummaryOut(BaseModel):
    id: str
    label: str | None = None
    summary: str | None = None
    size: int
    confidence: float
    medoid_record_id: str | None = None
    status: str
    created_at: datetime
    updated_at: datetime


class ClusterListResponse(BaseModel):
    items: list[ClusterSummaryOut]
    total: int
    page: int
    page_size: int
    has_next: bool


class RecordOut(BaseModel):
    id: str
    source: str
    title: str
    body: str
    clean_text: str
    cluster_id: str | None = None
    assignment_method: str | None = None
    similarity_score: float | None = None
    source_created_at: datetime | None = None
    ingested_at: datetime


class ClusterEventOut(BaseModel):
    id: int
    cluster_id: str
    event_type: str
    reason: str
    evidence: dict[str, Any] | None = None
    created_at: datetime


class LLMCallOut(BaseModel):
    id: int
    record_id: str | None = None
    candidate_cluster_id: str | None = None
    provider: str
    model: str
    purpose: str
    decision: str | None = None
    explanation: str | None = None
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_cost_usd: float
    status: str
    created_at: datetime


class MergeSuggestionOut(BaseModel):
    cluster_id: str
    label: str | None = None
    size: int
    similarity: float
    recommended: bool


class ManualMergeRequest(BaseModel):
    target_cluster_id: str = Field(..., min_length=1, max_length=64)


class ClusterDetailResponse(BaseModel):
    cluster: ClusterSummaryOut
    members: list[RecordOut]
    events: list[ClusterEventOut]
    llm_calls: list[LLMCallOut]
    suggested_merges: list[MergeSuggestionOut] = Field(default_factory=list)


class RecordDetailResponse(BaseModel):
    record: RecordOut
    cluster: ClusterSummaryOut | None = None
    cluster_events: list[ClusterEventOut]
    llm_calls: list[LLMCallOut]


class SummarizeClusterResponse(BaseModel):
    cluster_id: str
    label: str
    summary: str
    provider: str
    model: str
    status: str
    estimated_cost_usd: float


class SystemStatsResponse(BaseModel):
    total_records: int
    total_clusters: int
    active_clusters: int
    merged_clusters: int
    split_clusters: int
    avg_cluster_confidence: float
    emerging_events_count: int
    assignment_method_counts: dict[str, int]
    llm_total_calls: int
    llm_fallback_calls: int
    llm_total_prompt_tokens: int
    llm_total_completion_tokens: int
    llm_total_estimated_cost_usd: float
    llm_provider: str


class EventFeedResponse(BaseModel):
    items: list[ClusterEventOut]
    total: int


class ResetDemoResponse(BaseModel):
    status: str
    cleared_records: int
    cleared_clusters: int


class ClusterMapPointOut(BaseModel):
    record_id: str
    title: str
    cluster_id: str
    cluster_label: str | None = None
    cluster_size: int
    cluster_status: str
    is_medoid: bool = False
    assignment_method: str | None = None
    similarity_score: float | None = None
    x: float
    y: float


class ClusterMapClusterOut(BaseModel):
    cluster_id: str
    label: str | None = None
    size: int
    confidence: float
    status: str
    center_x: float
    center_y: float
    radius: float


class ClusterMapResponse(BaseModel):
    method: str
    total_points: int
    points: list[ClusterMapPointOut]
    clusters: list[ClusterMapClusterOut]


class BatchIngestItem(BaseModel):
    record_id: str | None = Field(default=None, max_length=64)
    title: str = Field(..., min_length=1, max_length=2000)
    body: str = Field(default="", max_length=20000)

    @field_validator("title")
    @classmethod
    def _strip_non_empty_title(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("title must not be blank")
        return cleaned


class BatchIngestRequest(BaseModel):
    items: list[BatchIngestItem] = Field(..., min_length=1, max_length=500)
    reset_before: bool = False
    source: str = Field(default="custom_batch", min_length=1, max_length=64)


class BatchClusterGroupOut(BaseModel):
    cluster_id: str
    label: str | None = None
    summary: str | None = None
    size: int
    confidence: float
    members: list[RecordOut]


class BatchIngestResponse(BaseModel):
    processed: int
    total_clusters: int
    llm_calls_made: int
    clusters: list[BatchClusterGroupOut]
