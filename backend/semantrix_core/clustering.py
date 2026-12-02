"""Incremental clustering engine with SQLite persistence, centroid search, and L2 re-normalization."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Literal, Protocol, Sequence
import uuid

import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from semantrix_core.embedder import l2_normalize
from semantrix_core.lifecycle import (
    ClusterLifecycleManager,
    LifecycleActionResult,
    LifecycleConfig,
    compute_cluster_confidence,
)
from semantrix_core.llm_adjudicator import (
    AdjudicationRequest,
    AdjudicationResult,
    CandidateClusterContext,
    ClusterSummaryResult,
    LLMAdjudicator,
)
from semantrix_core.models import Cluster, ClusterEvent, LLMCall, Record
from semantrix_core.vector_store import CENTROIDS_COLLECTION, NeighborHit, QdrantVectorStore


CentroidUpdateMode = Literal["running_mean", "decay_weighted"]


@dataclass(slots=True)
class ClusteringConfig:
    """Thresholds and update parameters for incremental clustering."""

    high_threshold: float = 0.56
    low_threshold: float = 0.42
    update_mode: CentroidUpdateMode = "running_mean"
    decay_alpha: float = 0.20
    top_k_candidates: int = 3
    # In Phase 3 (before Phase 4 LLM adjudication), ambiguous records spawn conservatively
    # under strict duplicate-equivalence while recording candidate info for Phase 4.
    assign_ambiguous_to_candidate: bool = False
    related_distinct_policy: Literal["new_cluster", "join_candidate"] = "new_cluster"
    enable_lifecycle: bool = True


@dataclass(slots=True)
class AssignmentResult:
    """Outcome of ingesting one record into the incremental clusterer."""

    record_id: str
    cluster_id: str
    decision: str  # "assigned" | "llm_assigned" | "ambiguous_new" | "new_cluster" | "duplicate_idempotent"
    top_similarity: float
    candidate_cluster_id: str | None = None
    candidates: list[tuple[str, float]] = field(default_factory=list)
    was_ambiguous: bool = False
    skipped_idempotent: bool = False
    llm_decision: str | None = None
    llm_explanation: str | None = None
    llm_status: str | None = None
    lifecycle: LifecycleActionResult | None = None


@dataclass(slots=True)
class RepresentativeMember:
    """Member record ranked by proximity to its cluster centroid."""

    record_id: str
    title: str
    clean_text: str
    similarity_to_centroid: float


class CentroidIndex(Protocol):
    """Abstraction over centroid vector search (Qdrant in runtime, in-memory for fast dev sweeps)."""

    def upsert(self, cluster_id: str, centroid: np.ndarray, size: int, label: str | None) -> None: ...
    def delete(self, cluster_id: str) -> None: ...
    def search(self, vector: np.ndarray, limit: int = 3, exclude_cluster_id: str | None = None) -> list[NeighborHit]: ...


class InMemoryCentroidIndex:
    """Exact cosine-similarity centroid index backed by a contiguous numpy matrix."""

    def __init__(self, initial_capacity: int = 1024) -> None:
        self._id_to_row: dict[str, int] = {}
        self._row_to_id: list[str] = []
        self._meta: dict[str, dict] = {}
        self._matrix: np.ndarray | None = None
        self._capacity = initial_capacity
        self._size = 0

    def upsert(self, cluster_id: str, centroid: np.ndarray, size: int, label: str | None) -> None:
        vec = l2_normalize(centroid)
        if self._matrix is None:
            self._matrix = np.empty((self._capacity, vec.shape[0]), dtype=np.float32)

        if cluster_id in self._id_to_row:
            row = self._id_to_row[cluster_id]
            self._matrix[row] = vec
        else:
            if self._size >= self._capacity:
                new_cap = self._capacity * 2
                expanded = np.empty((new_cap, vec.shape[0]), dtype=np.float32)
                expanded[: self._size] = self._matrix[: self._size]
                self._matrix = expanded
                self._capacity = new_cap
            row = self._size
            self._id_to_row[cluster_id] = row
            self._row_to_id.append(cluster_id)
            self._matrix[row] = vec
            self._size += 1

        self._meta[cluster_id] = {"cluster_id": cluster_id, "size": size, "label": label or ""}

    def delete(self, cluster_id: str) -> None:
        row = self._id_to_row.pop(cluster_id, None)
        self._meta.pop(cluster_id, None)
        if row is None or self._matrix is None:
            return
        last_row = self._size - 1
        if row != last_row:
            moved_id = self._row_to_id[last_row]
            self._matrix[row] = self._matrix[last_row]
            self._row_to_id[row] = moved_id
            self._id_to_row[moved_id] = row
        self._row_to_id.pop()
        self._size -= 1

    def search(self, vector: np.ndarray, limit: int = 3, exclude_cluster_id: str | None = None) -> list[NeighborHit]:
        if self._size == 0 or self._matrix is None:
            return []
        q = l2_normalize(vector)
        sims = self._matrix[: self._size] @ q
        k = min(limit + (1 if exclude_cluster_id in self._id_to_row else 0), self._size)
        if k <= 0:
            return []
        if k < self._size:
            cand_idx = np.argpartition(-sims, k - 1)[:k]
            top_idx = cand_idx[np.argsort(-sims[cand_idx])]
        else:
            top_idx = np.argsort(-sims)

        hits: list[NeighborHit] = []
        for i in top_idx:
            cid = self._row_to_id[int(i)]
            if cid == exclude_cluster_id:
                continue
            hits.append(NeighborHit(item_id=cid, score=float(sims[int(i)]), payload=self._meta[cid]))
            if len(hits) >= limit:
                break
        return hits


class QdrantCentroidIndex:
    """Qdrant-backed centroid vector index."""

    def __init__(
        self,
        store: QdrantVectorStore,
        vector_size: int,
        collection_name: str = CENTROIDS_COLLECTION,
        recreate: bool = False,
    ) -> None:
        self.store = store
        self.collection_name = collection_name
        self.store.ensure_collection(collection_name, vector_size=vector_size, recreate=recreate)

    def upsert(self, cluster_id: str, centroid: np.ndarray, size: int, label: str | None) -> None:
        self.store.upsert_centroid(
            cluster_id=cluster_id,
            centroid_vector=l2_normalize(centroid),
            size=size,
            label=label,
            collection_name=self.collection_name,
        )

    def delete(self, cluster_id: str) -> None:
        self.store.delete_centroid(cluster_id=cluster_id, collection_name=self.collection_name)

    def search(self, vector: np.ndarray, limit: int = 3, exclude_cluster_id: str | None = None) -> list[NeighborHit]:
        return self.store.search_centroids(
            query_vector=vector,
            limit=limit,
            exclude_cluster_id=exclude_cluster_id,
            collection_name=self.collection_name,
        )


def update_centroid(
    current_centroid: np.ndarray,
    new_vector: np.ndarray,
    current_size: int,
    mode: CentroidUpdateMode = "running_mean",
    decay_alpha: float = 0.20,
) -> np.ndarray:
    """Update a cluster centroid and explicitly re-normalize it to unit L2 length."""
    c = np.asarray(current_centroid, dtype=np.float32)
    v = l2_normalize(new_vector)

    if mode == "running_mean":
        raw = (c * float(current_size) + v) / float(current_size + 1)
    elif mode == "decay_weighted":
        raw = (1.0 - decay_alpha) * c + decay_alpha * v
    else:
        raise ValueError(f"Unsupported centroid update mode: {mode}")

    return l2_normalize(raw)


def _parse_dt(raw: str | datetime | None) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class FastIncrementalClusterer:
    """Lightweight in-memory clusterer with identical math to DB-backed engine for dev threshold sweeps."""

    def __init__(self, config: ClusteringConfig | None = None) -> None:
        self.config = config or ClusteringConfig()
        self.index = InMemoryCentroidIndex()
        self.record_to_cluster: dict[str, str] = {}
        self.centroids: dict[str, np.ndarray] = {}
        self.sizes: dict[str, int] = {}
        self._next_id = 1
        self.ambiguous_count = 0
        self.total_ingested = 0

    def ingest(self, record_id: str, vector: np.ndarray) -> AssignmentResult:
        if record_id in self.record_to_cluster:
            cid = self.record_to_cluster[record_id]
            return AssignmentResult(
                record_id=record_id,
                cluster_id=cid,
                decision="duplicate_idempotent",
                top_similarity=1.0,
                skipped_idempotent=True,
            )

        self.total_ingested += 1
        unit_vec = l2_normalize(vector)
        hits = self.index.search(unit_vec, limit=self.config.top_k_candidates)
        candidates = [(h.item_id, h.score) for h in hits]
        top_cid = hits[0].item_id if hits else None
        top_sim = hits[0].score if hits else 0.0

        if top_cid is not None and top_sim >= self.config.high_threshold:
            new_c = update_centroid(
                self.centroids[top_cid],
                unit_vec,
                self.sizes[top_cid],
                mode=self.config.update_mode,
                decay_alpha=self.config.decay_alpha,
            )
            self.centroids[top_cid] = new_c
            self.sizes[top_cid] += 1
            self.record_to_cluster[record_id] = top_cid
            self.index.upsert(top_cid, new_c, self.sizes[top_cid], None)
            return AssignmentResult(
                record_id=record_id,
                cluster_id=top_cid,
                decision="assigned",
                top_similarity=top_sim,
                candidate_cluster_id=top_cid,
                candidates=candidates,
            )

        was_ambiguous = top_cid is not None and top_sim >= self.config.low_threshold
        if was_ambiguous:
            self.ambiguous_count += 1
            if self.config.assign_ambiguous_to_candidate and top_cid is not None:
                new_c = update_centroid(
                    self.centroids[top_cid],
                    unit_vec,
                    self.sizes[top_cid],
                    mode=self.config.update_mode,
                    decay_alpha=self.config.decay_alpha,
                )
                self.centroids[top_cid] = new_c
                self.sizes[top_cid] += 1
                self.record_to_cluster[record_id] = top_cid
                self.index.upsert(top_cid, new_c, self.sizes[top_cid], None)
                return AssignmentResult(
                    record_id=record_id,
                    cluster_id=top_cid,
                    decision="ambiguous_assigned",
                    top_similarity=top_sim,
                    candidate_cluster_id=top_cid,
                    candidates=candidates,
                    was_ambiguous=True,
                )

        new_cid = f"c_{self._next_id}"
        self._next_id += 1
        self.centroids[new_cid] = unit_vec
        self.sizes[new_cid] = 1
        self.record_to_cluster[record_id] = new_cid
        self.index.upsert(new_cid, unit_vec, 1, None)
        return AssignmentResult(
            record_id=record_id,
            cluster_id=new_cid,
            decision="ambiguous_new" if was_ambiguous else "new_cluster",
            top_similarity=top_sim,
            candidate_cluster_id=top_cid,
            candidates=candidates,
            was_ambiguous=was_ambiguous,
        )


class IncrementalClusteringEngine:
    """Authoritative SQLite + CentroidIndex incremental clustering engine."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        centroid_index: CentroidIndex,
        config: ClusteringConfig | None = None,
        adjudicator: LLMAdjudicator | None = None,
        lifecycle_config: LifecycleConfig | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.centroid_index = centroid_index
        self.config = config or ClusteringConfig()
        self.adjudicator = adjudicator
        self.lifecycle_manager = ClusterLifecycleManager(lifecycle_config)
        self.vector_store = vector_store
        # Keep in-memory cache of member vectors keyed by record_id for O(cluster_size) medoid/split lookups
        self._member_vectors: dict[str, np.ndarray] = {}

    def _hydrate_cluster_vectors(self, session: Session, cluster_id: str) -> None:
        """Load missing member vectors from Qdrant records collection if available."""
        if self.vector_store is None:
            return
        members = session.query(Record).filter(Record.cluster_id == cluster_id).all()
        missing = [m.id for m in members if m.id not in self._member_vectors]
        if missing:
            fetched = self.vector_store.get_record_vectors(missing)
            self._member_vectors.update(fetched)

    def _run_localized_lifecycle_in_session(
        self,
        session: Session,
        cluster: Cluster,
        record_id: str,
    ) -> tuple[str, LifecycleActionResult]:
        """Run O(log C) localized checks (emerging, split, merge) on the touched cluster."""
        action = LifecycleActionResult()
        if not self.config.enable_lifecycle or cluster.status != "active":
            return cluster.id, action

        self._hydrate_cluster_vectors(session, cluster.id)

        if self.lifecycle_manager.check_emerging_issue(session, cluster):
            action.emerging_flagged_cluster_id = cluster.id

        split_res = self.lifecycle_manager.maybe_split_cluster(session, cluster, self._member_vectors)
        if split_res is not None:
            origin_id, (child_a, child_b) = split_res
            action.split_origin_cluster_id = origin_id
            action.split_child_ids = (child_a[0], child_b[0])
            session.flush()
            rec = session.get(Record, record_id)
            active_cid = rec.cluster_id if rec and rec.cluster_id else child_a[0]
            return active_cid, action

        merge_res = self.lifecycle_manager.maybe_merge_with_neighbors(
            session, cluster, self.centroid_index, self._member_vectors
        )
        if merge_res is not None:
            survivor_id, retired_id, _c, _sz, _lbl = merge_res
            action.merged_into_cluster_id = survivor_id
            action.retired_merged_cluster_id = retired_id
            return survivor_id, action

        return cluster.id, action

    def _sync_centroid_index_after_lifecycle(
        self,
        session: Session,
        action: LifecycleActionResult,
    ) -> None:
        """Keep CentroidIndex in sync with any split or merge committed to SQLite."""
        if action.split_origin_cluster_id is not None and action.split_child_ids is not None:
            self.centroid_index.delete(action.split_origin_cluster_id)
            for child_id in action.split_child_ids:
                c = session.get(Cluster, child_id)
                if c is not None and c.centroid_json:
                    self.centroid_index.upsert(
                        c.id, np.array(json.loads(c.centroid_json), dtype=np.float32), c.size, c.label
                    )
        if action.retired_merged_cluster_id is not None and action.merged_into_cluster_id is not None:
            self.centroid_index.delete(action.retired_merged_cluster_id)
            surv = session.get(Cluster, action.merged_into_cluster_id)
            if surv is not None and surv.centroid_json:
                self.centroid_index.upsert(
                    surv.id, np.array(json.loads(surv.centroid_json), dtype=np.float32), surv.size, surv.label
                )

    def run_lifecycle_checks(self, cluster_id: str) -> LifecycleActionResult:
        """Run localized lifecycle checks explicitly on an existing cluster."""
        with self.session_factory() as session:
            cluster = session.get(Cluster, cluster_id)
            if cluster is None:
                return LifecycleActionResult()
            _, action = self._run_localized_lifecycle_in_session(session, cluster, cluster.medoid_record_id or "")
            session.commit()
            self._sync_centroid_index_after_lifecycle(session, action)
            return action

    def suggest_merge_candidates(self, cluster_id: str, limit: int = 3) -> list[dict]:
        """Return system-suggested nearest merge candidate clusters for human-in-the-loop review."""
        with self.session_factory() as session:
            cluster = session.get(Cluster, cluster_id)
            if cluster is None or cluster.status != "active" or not cluster.centroid_json:
                return []
            c_vec = l2_normalize(np.array(json.loads(cluster.centroid_json), dtype=np.float32))
            hits = self.centroid_index.search(c_vec, limit=limit, exclude_cluster_id=cluster_id)
            suggestions: list[dict] = []
            for h in hits:
                cand = session.get(Cluster, h.item_id)
                if cand is None or cand.status != "active":
                    continue
                suggestions.append(
                    {
                        "cluster_id": cand.id,
                        "label": cand.label,
                        "size": cand.size,
                        "similarity": round(float(h.score), 4),
                        "recommended": float(h.score) >= self.lifecycle_manager.config.merge_similarity_threshold,
                    }
                )
            return suggestions

    def manual_merge(self, source_cluster_id: str, target_cluster_id: str) -> LifecycleActionResult:
        """Human-in-the-loop override: merge `source_cluster_id` into `target_cluster_id`."""
        if source_cluster_id == target_cluster_id:
            raise ValueError("Cannot merge a cluster into itself")
        with self.session_factory() as session:
            target = session.get(Cluster, target_cluster_id)
            source = session.get(Cluster, source_cluster_id)
            if target is None or source is None:
                raise LookupError("One or both clusters not found")
            if target.status != "active" or source.status != "active":
                raise ValueError("Both clusters must be active to merge")
            self._hydrate_cluster_vectors(session, target.id)
            self._hydrate_cluster_vectors(session, source.id)
            survivor_id, retired_id, _c, _sz, _lbl = self.lifecycle_manager.force_merge(
                session, survivor=target, retired=source, vectors_by_id=self._member_vectors
            )
            action = LifecycleActionResult(
                merged_into_cluster_id=survivor_id,
                retired_merged_cluster_id=retired_id,
            )
            session.commit()
            self._sync_centroid_index_after_lifecycle(session, action)
            return action

    def manual_split(self, cluster_id: str, embedder=None) -> LifecycleActionResult:
        """Human-in-the-loop override: split an active cluster (>= 2 members) via 2-means."""
        with self.session_factory() as session:
            cluster = session.get(Cluster, cluster_id)
            if cluster is None:
                raise LookupError(f"Cluster '{cluster_id}' not found")
            if cluster.status != "active":
                raise ValueError("Only active clusters can be split")
            members = session.query(Record).filter(Record.cluster_id == cluster_id).all()
            if len(members) < 2:
                raise ValueError("Cluster must have at least 2 members to split")
            self._hydrate_cluster_vectors(session, cluster_id)
            missing = [m for m in members if m.id not in self._member_vectors]
            if missing and embedder is not None:
                vecs = embedder.embed_texts([m.clean_text for m in missing], batch_size=32)
                for m, v in zip(missing, vecs, strict=True):
                    self._member_vectors[m.id] = l2_normalize(v)
            split_res = self.lifecycle_manager.force_split(session, cluster, self._member_vectors)
            if split_res is None:
                raise ValueError("Unable to split cluster (missing vectors or non-separable members)")
            origin_id, (child_a, child_b) = split_res
            action = LifecycleActionResult(
                split_origin_cluster_id=origin_id,
                split_child_ids=(child_a[0], child_b[0]),
            )
            session.commit()
            self._sync_centroid_index_after_lifecycle(session, action)
            return action

    def _assign_to_existing_cluster(
        self,
        session: Session,
        cluster: Cluster,
        record_id: str,
        title: str,
        body: str,
        clean_text: str,
        unit_vec: np.ndarray,
        similarity: float,
        parsed_dt: datetime | None,
        source: str,
        assignment_method: str,
        event_type: str,
        reason: str,
        evidence: dict,
    ) -> np.ndarray:
        """Shared transactional assignment path for direct and LLM-adjudicated duplicates."""
        old_conf = cluster.confidence
        old_centroid = np.array(json.loads(cluster.centroid_json or "[]"), dtype=np.float32)
        new_centroid = update_centroid(
            old_centroid,
            unit_vec,
            cluster.size,
            mode=self.config.update_mode,
            decay_alpha=self.config.decay_alpha,
        )
        cluster.size += 1
        cluster.centroid_json = json.dumps(new_centroid.tolist())

        record = Record(
            id=record_id,
            source=source,
            title=title,
            body=body,
            clean_text=clean_text,
            cluster_id=cluster.id,
            assignment_method=assignment_method,
            similarity_score=similarity,
            source_created_at=parsed_dt,
        )
        session.add(record)
        session.flush()

        all_members = session.query(Record).filter(Record.cluster_id == cluster.id).all()
        sims = [
            float(np.dot(self._member_vectors[m.id], new_centroid))
            if m.id in self._member_vectors
            else float(m.similarity_score or similarity)
            for m in all_members
        ]
        new_conf = compute_cluster_confidence(sims, [m.assignment_method or "" for m in all_members])
        cluster.confidence = new_conf

        medoid_id, medoid_title = self._compute_medoid(session, cluster.id, new_centroid)
        if medoid_id is not None:
            cluster.medoid_record_id = medoid_id
            cluster.label = medoid_title[:256]

        session.add(
            ClusterEvent(
                cluster_id=cluster.id,
                event_type=event_type,
                reason=reason,
                evidence_json=json.dumps(evidence),
            )
        )
        if abs(new_conf - old_conf) >= 0.05:
            session.add(
                ClusterEvent(
                    cluster_id=cluster.id,
                    event_type="confidence_updated",
                    reason=f"Cluster confidence shifted from {old_conf:.4f} to {new_conf:.4f}",
                    evidence_json=json.dumps(
                        {"old_confidence": old_conf, "new_confidence": new_conf, "size": cluster.size}
                    ),
                )
            )
        return new_centroid

    def _build_adjudication_candidates(
        self,
        session: Session,
        hits: Sequence[NeighborHit],
    ) -> list[CandidateClusterContext]:
        """Resolve top-k candidate clusters into representative member texts for LLM adjudication."""
        contexts: list[CandidateClusterContext] = []
        for hit in hits:
            if hit.score < self.config.low_threshold:
                continue
            cluster = session.get(Cluster, hit.item_id)
            if cluster is None or not cluster.centroid_json:
                continue
            centroid = l2_normalize(np.array(json.loads(cluster.centroid_json), dtype=np.float32))
            members = session.query(Record).filter(Record.cluster_id == cluster.id).all()
            ranked: list[tuple[float, str]] = []
            for m in members:
                vec = self._member_vectors.get(m.id)
                sim = float(np.dot(vec, centroid)) if vec is not None else float(m.similarity_score or 0.0)
                ranked.append((sim, m.clean_text))
            ranked.sort(key=lambda item: item[0], reverse=True)
            rep_texts = [text for _, text in ranked[:2]] or ([cluster.label] if cluster.label else [])
            contexts.append(
                CandidateClusterContext(
                    cluster_id=cluster.id,
                    similarity=float(hit.score),
                    label=cluster.label,
                    representative_texts=rep_texts,
                )
            )
        return contexts

    def ingest_record(
        self,
        record_id: str,
        title: str,
        body: str,
        clean_text: str,
        vector: np.ndarray,
        source_created_at: str | datetime | None = None,
        source: str = "stackexchange",
    ) -> AssignmentResult:
        """Ingest one record idempotently, updating SQLite atomically and syncing centroid index."""
        unit_vec = l2_normalize(vector)
        self._member_vectors[record_id] = unit_vec
        parsed_dt = _parse_dt(source_created_at)

        with self.session_factory() as session:
            existing = session.get(Record, record_id)
            if existing is not None:
                return AssignmentResult(
                    record_id=record_id,
                    cluster_id=existing.cluster_id or "",
                    decision="duplicate_idempotent",
                    top_similarity=float(existing.similarity_score or 1.0),
                    skipped_idempotent=True,
                )

            hits = self.centroid_index.search(unit_vec, limit=self.config.top_k_candidates)
            candidates = [(h.item_id, h.score) for h in hits]
            top_cid = hits[0].item_id if hits else None
            top_sim = hits[0].score if hits else 0.0

            if top_cid is not None and top_sim >= self.config.high_threshold:
                cluster = session.get(Cluster, top_cid)
                if cluster is not None:
                    new_centroid = self._assign_to_existing_cluster(
                        session=session,
                        cluster=cluster,
                        record_id=record_id,
                        title=title,
                        body=body,
                        clean_text=clean_text,
                        unit_vec=unit_vec,
                        similarity=top_sim,
                        parsed_dt=parsed_dt,
                        source=source,
                        assignment_method="centroid_direct",
                        event_type="record_assigned",
                        reason=f"Assigned record {record_id} directly (cosine={top_sim:.4f} >= {self.config.high_threshold})",
                        evidence={"record_id": record_id, "similarity": round(top_sim, 4)},
                    )
                    self.centroid_index.upsert(cluster.id, new_centroid, cluster.size, cluster.label)
                    final_cid, lifecycle_action = self._run_localized_lifecycle_in_session(session, cluster, record_id)
                    session.commit()
                    self._sync_centroid_index_after_lifecycle(session, lifecycle_action)

                    return AssignmentResult(
                        record_id=record_id,
                        cluster_id=final_cid,
                        decision="assigned",
                        top_similarity=top_sim,
                        candidate_cluster_id=top_cid,
                        candidates=candidates,
                        lifecycle=lifecycle_action,
                    )

            was_ambiguous = top_cid is not None and top_sim >= self.config.low_threshold
            llm_res: AdjudicationResult | None = None

            if was_ambiguous and self.adjudicator is not None:
                cand_contexts = self._build_adjudication_candidates(session, hits)
                if cand_contexts:
                    req = AdjudicationRequest(
                        record_id=record_id,
                        record_title=title,
                        record_text=clean_text,
                        candidates=cand_contexts,
                    )
                    llm_res = self.adjudicator.adjudicate(req)
                    session.add(
                        LLMCall(
                            record_id=record_id,
                            candidate_cluster_id=llm_res.target_cluster_id or top_cid,
                            provider=llm_res.provider,
                            model=llm_res.model,
                            purpose="adjudication",
                            decision=llm_res.decision,
                            explanation=llm_res.explanation,
                            prompt_tokens=llm_res.prompt_tokens,
                            completion_tokens=llm_res.completion_tokens,
                            latency_ms=llm_res.latency_ms,
                            estimated_cost_usd=llm_res.estimated_cost_usd,
                            status=llm_res.status,
                        )
                    )

                    # Explicit 3-way transition mapping
                    join_cid: str | None = None
                    if llm_res.decision == "duplicate" and llm_res.target_cluster_id is not None:
                        join_cid = llm_res.target_cluster_id
                    elif (
                        llm_res.decision == "related-but-distinct"
                        and self.config.related_distinct_policy == "join_candidate"
                    ):
                        join_cid = llm_res.target_cluster_id or top_cid

                    if join_cid is not None:
                        target_cluster = session.get(Cluster, join_cid)
                        if target_cluster is not None:
                            matched_sim = next((sc for cid, sc in candidates if cid == join_cid), top_sim)
                            new_centroid = self._assign_to_existing_cluster(
                                session=session,
                                cluster=target_cluster,
                                record_id=record_id,
                                title=title,
                                body=body,
                                clean_text=clean_text,
                                unit_vec=unit_vec,
                                similarity=matched_sim,
                                parsed_dt=parsed_dt,
                                source=source,
                                assignment_method="llm_adjudicated",
                                event_type="record_assigned",
                                reason=f"LLM ({llm_res.provider}) adjudicated record {record_id} as {llm_res.decision} -> {join_cid}",
                                evidence={
                                    "record_id": record_id,
                                    "similarity": round(matched_sim, 4),
                                    "llm_decision": llm_res.decision,
                                    "llm_explanation": llm_res.explanation,
                                    "llm_status": llm_res.status,
                                },
                            )
                            self.centroid_index.upsert(
                                target_cluster.id, new_centroid, target_cluster.size, target_cluster.label
                            )
                            final_cid, lifecycle_action = self._run_localized_lifecycle_in_session(
                                session, target_cluster, record_id
                            )
                            session.commit()
                            self._sync_centroid_index_after_lifecycle(session, lifecycle_action)
                            return AssignmentResult(
                                record_id=record_id,
                                cluster_id=final_cid,
                                decision="llm_assigned",
                                top_similarity=matched_sim,
                                candidate_cluster_id=join_cid,
                                candidates=candidates,
                                was_ambiguous=True,
                                llm_decision=llm_res.decision,
                                llm_explanation=llm_res.explanation,
                                llm_status=llm_res.status,
                                lifecycle=lifecycle_action,
                            )

            new_cid = f"cl_{uuid.uuid4().hex[:12]}"
            cluster = Cluster(
                id=new_cid,
                label=title[:256],
                size=1,
                confidence=1.0,
                medoid_record_id=record_id,
                centroid_json=json.dumps(unit_vec.tolist()),
                status="active",
            )
            session.add(cluster)
            session.flush()

            if llm_res is not None:
                if llm_res.status == "fallback_on_error":
                    assignment_method = "llm_fallback_new"
                    event_type = "llm_fallback"
                elif llm_res.decision == "related-but-distinct":
                    assignment_method = "llm_related_distinct"
                    event_type = "cluster_created"
                else:
                    assignment_method = "llm_new_topic"
                    event_type = "cluster_created"
                reason = f"LLM ({llm_res.provider}) classified record {record_id} as {llm_res.decision} ({llm_res.status}); spawned {new_cid}"
            elif was_ambiguous:
                assignment_method = "ambiguous_pending_llm"
                event_type = "ambiguous_flagged"
                reason = (
                    f"Ambiguous similarity ({top_sim:.4f} in [{self.config.low_threshold}, {self.config.high_threshold})) "
                    f"to {top_cid}; spawned conservative cluster {new_cid}"
                )
            else:
                assignment_method = "new_cluster"
                event_type = "cluster_created"
                reason = f"Spawned new cluster {new_cid} (max similarity={top_sim:.4f} < {self.config.low_threshold})"

            record = Record(
                id=record_id,
                source=source,
                title=title,
                body=body,
                clean_text=clean_text,
                cluster_id=new_cid,
                assignment_method=assignment_method,
                similarity_score=top_sim if top_cid is not None else 1.0,
                source_created_at=parsed_dt,
            )
            session.add(record)

            evidence_payload: dict = {
                "record_id": record_id,
                "top_candidate_cluster_id": top_cid,
                "top_similarity": round(top_sim, 4),
                "candidates": [(cid, round(sc, 4)) for cid, sc in candidates],
            }
            if llm_res is not None:
                evidence_payload.update(
                    {
                        "llm_decision": llm_res.decision,
                        "llm_explanation": llm_res.explanation,
                        "llm_status": llm_res.status,
                        "related_to_cluster_id": llm_res.target_cluster_id or top_cid,
                    }
                )

            session.add(
                ClusterEvent(
                    cluster_id=new_cid,
                    event_type=event_type,
                    reason=reason,
                    evidence_json=json.dumps(evidence_payload),
                )
            )
            session.commit()
            self.centroid_index.upsert(new_cid, unit_vec, 1, cluster.label)

            return AssignmentResult(
                record_id=record_id,
                cluster_id=new_cid,
                decision="ambiguous_new" if was_ambiguous else "new_cluster",
                top_similarity=top_sim,
                candidate_cluster_id=top_cid,
                candidates=candidates,
                was_ambiguous=was_ambiguous,
                llm_decision=llm_res.decision if llm_res else None,
                llm_explanation=llm_res.explanation if llm_res else None,
                llm_status=llm_res.status if llm_res else None,
            )

    def summarize_and_save_cluster(self, cluster_id: str, k: int = 5) -> ClusterSummaryResult | None:
        """Generate and persist a short label and summary for a cluster using the configured adjudicator."""
        if self.adjudicator is None:
            return None
        reps = self.get_cluster_representatives(cluster_id, k=k)
        if not reps:
            return None
        summary_res = self.adjudicator.summarize_cluster(cluster_id, [r.clean_text for r in reps])
        with self.session_factory() as session:
            cluster = session.get(Cluster, cluster_id)
            if cluster is not None:
                cluster.label = summary_res.label[:256]
                cluster.summary = summary_res.summary
            session.add(
                LLMCall(
                    record_id=None,
                    candidate_cluster_id=cluster_id,
                    provider=summary_res.provider,
                    model=summary_res.model,
                    purpose="summarization",
                    decision=summary_res.label[:32],
                    explanation=summary_res.summary,
                    prompt_tokens=summary_res.prompt_tokens,
                    completion_tokens=summary_res.completion_tokens,
                    latency_ms=summary_res.latency_ms,
                    estimated_cost_usd=summary_res.estimated_cost_usd,
                    status=summary_res.status,
                )
            )
            session.commit()
        return summary_res

    def _compute_medoid(self, session: Session, cluster_id: str, centroid: np.ndarray) -> tuple[str | None, str]:
        members = session.query(Record).filter(Record.cluster_id == cluster_id).all()
        if not members:
            return None, ""
        best_id = members[0].id
        best_title = members[0].title
        best_sim = -2.0
        for m in members:
            vec = self._member_vectors.get(m.id)
            if vec is None:
                continue
            sim = float(np.dot(vec, centroid))
            if sim > best_sim:
                best_sim = sim
                best_id = m.id
                best_title = m.title
        return best_id, best_title

    def get_cluster_representatives(
        self,
        cluster_id: str,
        k: int = 3,
    ) -> list[RepresentativeMember]:
        """Return up to k member records ranked closest to the cluster centroid (medoid first)."""
        with self.session_factory() as session:
            cluster = session.get(Cluster, cluster_id)
            if cluster is None or not cluster.centroid_json:
                return []
            centroid = l2_normalize(np.array(json.loads(cluster.centroid_json), dtype=np.float32))
            members = session.query(Record).filter(Record.cluster_id == cluster_id).all()

            ranked: list[RepresentativeMember] = []
            for m in members:
                vec = self._member_vectors.get(m.id)
                sim = float(np.dot(vec, centroid)) if vec is not None else float(m.similarity_score or 0.0)
                ranked.append(
                    RepresentativeMember(
                        record_id=m.id,
                        title=m.title,
                        clean_text=m.clean_text,
                        similarity_to_centroid=round(sim, 4),
                    )
                )
            ranked.sort(key=lambda item: item.similarity_to_centroid, reverse=True)
            return ranked[:k]


def evaluate_chronological_pairs(
    records_ordered: Sequence[dict],
    vectors_ordered: np.ndarray,
    pairs: Sequence[dict],
    config: ClusteringConfig,
) -> tuple[dict, FastIncrementalClusterer]:
    """Run Protocol (a): stream records chronologically and check pair co-assignment at arrival of later post."""
    clusterer = FastIncrementalClusterer(config=config)
    id_to_cluster_at_arrival: dict[str, str] = {}

    # Index pairs by the later-posted question ID so we check cluster membership at the exact arrival moment
    pair_by_later_id: dict[str, list[tuple[int, dict, str]]] = {}
    for idx, pair in enumerate(pairs):
        ca = pair["post_a"]["creation_date"]
        cb = pair["post_b"]["creation_date"]
        if (ca, pair["post_a_id"]) <= (cb, pair["post_b_id"]):
            earlier_id, later_id = str(pair["post_a_id"]), str(pair["post_b_id"])
        else:
            earlier_id, later_id = str(pair["post_b_id"]), str(pair["post_a_id"])
        pair_by_later_id.setdefault(later_id, []).append((idx, pair, earlier_id))

    predictions = [0] * len(pairs)

    for rec, vec in zip(records_ordered, vectors_ordered, strict=True):
        rid = str(rec["id"])
        res = clusterer.ingest(rid, vec)
        id_to_cluster_at_arrival[rid] = res.cluster_id

        if rid in pair_by_later_id:
            for idx, _pair, earlier_id in pair_by_later_id[rid]:
                earlier_cid = id_to_cluster_at_arrival.get(earlier_id)
                if earlier_cid is not None and earlier_cid == res.cluster_id:
                    predictions[idx] = 1

    # Compute precision / recall / F1 + hard-negative breakdown
    tp = fp = tn = fn = 0
    hard_total = hard_fp = opp_total = opp_fp = 0
    for pred, pair in zip(predictions, pairs, strict=True):
        label = int(pair["label"])
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

        if pair.get("pair_type") == "hard_negative":
            hard_total += 1
            if pred == 1:
                hard_fp += 1
        if label == 0 and "opposite_intent" in pair.get("flags", []):
            opp_total += 1
            if pred == 1:
                opp_fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    metrics = {
        "high_threshold": config.high_threshold,
        "low_threshold": config.low_threshold,
        "update_mode": config.update_mode,
        "total_pairs": len(pairs),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "hard_negative_fpr": round(hard_fp / hard_total, 4) if hard_total > 0 else 0.0,
        "opposite_intent_fpr": round(opp_fp / opp_total, 4) if opp_total > 0 else 0.0,
        "total_clusters": len(clusterer.centroids),
        "ambiguous_count": clusterer.ambiguous_count,
        "ambiguous_pct": round((clusterer.ambiguous_count / max(1, clusterer.total_ingested)) * 100.0, 2),
    }
    return metrics, clusterer
