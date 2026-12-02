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
from semantrix_core.models import Cluster, ClusterEvent, Record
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


@dataclass(slots=True)
class AssignmentResult:
    """Outcome of ingesting one record into the incremental clusterer."""

    record_id: str
    cluster_id: str
    decision: str  # "assigned" | "ambiguous_new" | "new_cluster" | "duplicate_idempotent"
    top_similarity: float
    candidate_cluster_id: str | None = None
    candidates: list[tuple[str, float]] = field(default_factory=list)
    was_ambiguous: bool = False
    skipped_idempotent: bool = False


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
    ) -> None:
        self.session_factory = session_factory
        self.centroid_index = centroid_index
        self.config = config or ClusteringConfig()
        # Keep in-memory cache of member vectors keyed by record_id for O(cluster_size) medoid lookups
        self._member_vectors: dict[str, np.ndarray] = {}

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
                    cluster.confidence = round(min(1.0, (cluster.confidence * (cluster.size - 1) + top_sim) / cluster.size), 4)

                    record = Record(
                        id=record_id,
                        source=source,
                        title=title,
                        body=body,
                        clean_text=clean_text,
                        cluster_id=cluster.id,
                        assignment_method="centroid_direct",
                        similarity_score=top_sim,
                        source_created_at=parsed_dt,
                    )
                    session.add(record)
                    session.flush()

                    # Update medoid if member vectors are cached
                    medoid_id, medoid_title = self._compute_medoid(session, cluster.id, new_centroid)
                    if medoid_id is not None:
                        cluster.medoid_record_id = medoid_id
                        cluster.label = medoid_title[:256]

                    session.add(
                        ClusterEvent(
                            cluster_id=cluster.id,
                            event_type="record_assigned",
                            reason=f"Assigned record {record_id} directly (cosine={top_sim:.4f} >= {self.config.high_threshold})",
                            evidence_json=json.dumps({"record_id": record_id, "similarity": round(top_sim, 4)}),
                        )
                    )
                    session.commit()
                    self.centroid_index.upsert(cluster.id, new_centroid, cluster.size, cluster.label)

                    return AssignmentResult(
                        record_id=record_id,
                        cluster_id=cluster.id,
                        decision="assigned",
                        top_similarity=top_sim,
                        candidate_cluster_id=top_cid,
                        candidates=candidates,
                    )

            was_ambiguous = top_cid is not None and top_sim >= self.config.low_threshold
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

            record = Record(
                id=record_id,
                source=source,
                title=title,
                body=body,
                clean_text=clean_text,
                cluster_id=new_cid,
                assignment_method="ambiguous_pending_llm" if was_ambiguous else "new_cluster",
                similarity_score=top_sim if top_cid is not None else 1.0,
                source_created_at=parsed_dt,
            )
            session.add(record)

            event_type = "ambiguous_flagged" if was_ambiguous else "cluster_created"
            reason = (
                f"Ambiguous similarity ({top_sim:.4f} in [{self.config.low_threshold}, {self.config.high_threshold})) to {top_cid}; spawned conservative cluster {new_cid}"
                if was_ambiguous
                else f"Spawned new cluster {new_cid} (max similarity={top_sim:.4f} < {self.config.low_threshold})"
            )
            session.add(
                ClusterEvent(
                    cluster_id=new_cid,
                    event_type=event_type,
                    reason=reason,
                    evidence_json=json.dumps(
                        {
                            "record_id": record_id,
                            "top_candidate_cluster_id": top_cid,
                            "top_similarity": round(top_sim, 4),
                            "candidates": [(cid, round(sc, 4)) for cid, sc in candidates],
                        }
                    ),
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
            )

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
