"""Cluster lifecycle management: localized merge, bisecting split with anti-oscillation, confidence, and emerging detection."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import uuid

import numpy as np
from sqlalchemy.orm import Session

from semantrix_core.embedder import l2_normalize
from semantrix_core.models import Cluster, ClusterEvent, Record


@dataclass(slots=True)
class LifecycleConfig:
    """Thresholds and hysteresis settings for cluster lifecycle management."""

    # Merge when two active clusters' centroids reach >= merge_similarity_threshold
    merge_similarity_threshold: float = 0.72
    merge_neighbor_k: int = 3

    # Split when size >= min_split_size and internal dispersion exceeds thresholds
    min_split_size: int = 4
    split_max_mean_distance: float = 0.34   # i.e. mean member cosine sim to centroid < 0.66
    split_min_member_similarity: float = 0.50
    # Hysteresis guard: child centroids after split must be <= (merge_threshold - hysteresis_margin)
    hysteresis_margin: float = 0.10

    # Emerging-issue detection: >= min_records arriving within window_minutes
    emerging_window_minutes: int = 120
    emerging_min_records: int = 5


def compute_cluster_confidence(member_similarities: list[float], assignment_methods: list[str]) -> float:
    """Compute explainable confidence in [0, 1]: 0.6 * mean_intra_sim + 0.4 * confident_assignment_rate."""
    if not member_similarities:
        return 1.0
    if len(member_similarities) == 1:
        return 1.0
    mean_sim = float(np.clip(np.mean(member_similarities), 0.0, 1.0))
    confident = sum(m in {"centroid_direct", "llm_adjudicated", "new_cluster"} for m in assignment_methods)
    agreement_rate = confident / max(1, len(assignment_methods))
    return round(float(np.clip(0.6 * mean_sim + 0.4 * agreement_rate, 0.0, 1.0)), 4)


def compute_cluster_dispersion(member_vectors: np.ndarray, centroid: np.ndarray) -> tuple[float, float]:
    """Return (mean_cosine_distance_to_centroid, min_member_similarity)."""
    c = l2_normalize(centroid)
    sims = member_vectors @ c
    mean_dist = float(1.0 - np.mean(sims))
    min_sim = float(np.min(sims))
    return mean_dist, min_sim


def bisect_vectors_2means(
    vectors: np.ndarray,
    max_iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split unit vectors into two partitions via furthest-pair seeding + spherical 2-means.

    Returns (mask_left, mask_right, centroid_left, centroid_right).
    """
    n = vectors.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 vectors to bisect")

    # Deterministic furthest-pair seeding: pick point furthest from mean, then point furthest from it
    mean_vec = l2_normalize(vectors.mean(axis=0))
    seed_a_idx = int(np.argmin(vectors @ mean_vec))
    c_a = vectors[seed_a_idx]
    seed_b_idx = int(np.argmin(vectors @ c_a))
    c_b = vectors[seed_b_idx]

    if seed_a_idx == seed_b_idx:
        seed_b_idx = (seed_a_idx + 1) % n
        c_b = vectors[seed_b_idx]

    labels = np.zeros(n, dtype=np.int32)
    for _ in range(max_iters):
        sim_a = vectors @ c_a
        sim_b = vectors @ c_b
        new_labels = (sim_b > sim_a).astype(np.int32)

        # Prevent degenerate empty partition
        if np.all(new_labels == 0) or np.all(new_labels == 1):
            order = np.argsort(sim_b - sim_a)
            new_labels = np.zeros(n, dtype=np.int32)
            new_labels[order[n // 2 :]] = 1

        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        c_a = l2_normalize(vectors[labels == 0].mean(axis=0))
        c_b = l2_normalize(vectors[labels == 1].mean(axis=0))

    mask_left = labels == 0
    mask_right = labels == 1
    return mask_left, mask_right, c_a, c_b


@dataclass(slots=True)
class LifecycleActionResult:
    """Summary of lifecycle actions triggered after a cluster update."""

    merged_into_cluster_id: str | None = None
    retired_merged_cluster_id: str | None = None
    split_origin_cluster_id: str | None = None
    split_child_ids: tuple[str, str] | None = None
    emerging_flagged_cluster_id: str | None = None


def _pick_medoid(records: list[Record], vectors_by_id: dict[str, np.ndarray], centroid: np.ndarray) -> tuple[str, str]:
    best_id = records[0].id
    best_title = records[0].title
    best_sim = -2.0
    for rec in records:
        vec = vectors_by_id.get(rec.id)
        if vec is None:
            continue
        sim = float(np.dot(vec, centroid))
        if sim > best_sim:
            best_sim = sim
            best_id = rec.id
            best_title = rec.title
    return best_id, best_title


class ClusterLifecycleManager:
    """Executes localized merge, split, confidence tracking, and emerging-issue detection."""

    def __init__(self, config: LifecycleConfig | None = None) -> None:
        self.config = config or LifecycleConfig()

    def maybe_merge_with_neighbors(
        self,
        session: Session,
        cluster: Cluster,
        centroid_index,
        vectors_by_id: dict[str, np.ndarray],
    ) -> tuple[str, str, np.ndarray, int, str | None] | None:
        """Check top-k nearest centroids to `cluster` and merge if similarity >= merge_similarity_threshold.

        Returns (survivor_id, retired_id, new_centroid, new_size, new_label) if merged, else None.
        """
        if cluster.status != "active" or not cluster.centroid_json:
            return None

        c_vec = l2_normalize(np.array(json.loads(cluster.centroid_json), dtype=np.float32))
        neighbors = centroid_index.search(
            c_vec,
            limit=self.config.merge_neighbor_k,
            exclude_cluster_id=cluster.id,
        )
        if not neighbors:
            return None

        best = neighbors[0]
        if best.score < self.config.merge_similarity_threshold:
            return None

        other = session.get(Cluster, best.item_id)
        if other is None or other.status != "active" or not other.centroid_json:
            return None

        # Anti-oscillation cooldown: never immediately re-merge sibling clusters born from the same split
        if self._are_recent_split_siblings(session, cluster.id, other.id):
            return None

        # Keep larger (tie-break by older/smaller ID) cluster as survivor
        if (cluster.size, -len(cluster.id)) >= (other.size, -len(other.id)):
            survivor, retired = cluster, other
        else:
            survivor, retired = other, cluster

        return self._execute_merge(
            session=session,
            survivor=survivor,
            retired=retired,
            similarity=float(best.score),
            vectors_by_id=vectors_by_id,
            reason_prefix="Merged",
        )

    def force_merge(
        self,
        session: Session,
        survivor: Cluster,
        retired: Cluster,
        vectors_by_id: dict[str, np.ndarray],
    ) -> tuple[str, str, np.ndarray, int, str | None]:
        """Human-in-the-loop manual merge of `retired` into `survivor`."""
        c_surv = l2_normalize(np.array(json.loads(survivor.centroid_json or "[]"), dtype=np.float32))
        c_ret = l2_normalize(np.array(json.loads(retired.centroid_json or "[]"), dtype=np.float32))
        sim = float(np.dot(c_surv, c_ret))
        return self._execute_merge(
            session=session,
            survivor=survivor,
            retired=retired,
            similarity=sim,
            vectors_by_id=vectors_by_id,
            reason_prefix="Manual admin merge:",
        )

    def _execute_merge(
        self,
        session: Session,
        survivor: Cluster,
        retired: Cluster,
        similarity: float,
        vectors_by_id: dict[str, np.ndarray],
        reason_prefix: str,
    ) -> tuple[str, str, np.ndarray, int, str | None]:
        c_surv = np.array(json.loads(survivor.centroid_json or "[]"), dtype=np.float32)
        c_ret = np.array(json.loads(retired.centroid_json or "[]"), dtype=np.float32)
        new_size = survivor.size + retired.size
        new_centroid = l2_normalize((c_surv * float(survivor.size) + c_ret * float(retired.size)) / float(new_size))

        retired_records = session.query(Record).filter(Record.cluster_id == retired.id).all()
        for rec in retired_records:
            rec.cluster_id = survivor.id
        session.flush()

        all_members = session.query(Record).filter(Record.cluster_id == survivor.id).all()
        sims = [
            float(np.dot(vectors_by_id[m.id], new_centroid))
            if m.id in vectors_by_id
            else float(m.similarity_score or similarity)
            for m in all_members
        ]
        new_conf = compute_cluster_confidence(sims, [m.assignment_method or "" for m in all_members])
        medoid_id, medoid_title = _pick_medoid(all_members, vectors_by_id, new_centroid)

        survivor.size = len(all_members)
        survivor.centroid_json = json.dumps(new_centroid.tolist())
        survivor.confidence = new_conf
        survivor.medoid_record_id = medoid_id
        survivor.label = medoid_title[:256]

        retired.status = "merged"
        retired.size = 0

        evidence = {
            "survivor_cluster_id": survivor.id,
            "retired_cluster_id": retired.id,
            "centroid_similarity": round(similarity, 4),
            "merge_threshold": self.config.merge_similarity_threshold,
            "moved_records": len(retired_records),
            "new_size": survivor.size,
            "new_confidence": new_conf,
            "manual_override": reason_prefix.startswith("Manual"),
        }
        session.add(
            ClusterEvent(
                cluster_id=survivor.id,
                event_type="cluster_merged",
                reason=(
                    f"{reason_prefix} cluster {retired.id} into {survivor.id} "
                    f"(centroid_similarity={similarity:.4f})"
                ),
                evidence_json=json.dumps(evidence),
            )
        )
        session.add(
            ClusterEvent(
                cluster_id=retired.id,
                event_type="cluster_retired_merged",
                reason=f"Retired into survivor cluster {survivor.id} (centroid_similarity={similarity:.4f})",
                evidence_json=json.dumps(evidence),
            )
        )
        return survivor.id, retired.id, new_centroid, survivor.size, survivor.label

    def maybe_split_cluster(
        self,
        session: Session,
        cluster: Cluster,
        vectors_by_id: dict[str, np.ndarray],
    ) -> tuple[str, tuple[tuple[str, np.ndarray, int, str | None], tuple[str, np.ndarray, int, str | None]]] | None:
        """Split `cluster` via 2-means if internal dispersion exceeds threshold and hysteresis holds."""
        if cluster.status != "active" or cluster.size < self.config.min_split_size or not cluster.centroid_json:
            return None

        members = session.query(Record).filter(Record.cluster_id == cluster.id).all()
        if len(members) < self.config.min_split_size:
            return None

        if any(m.id not in vectors_by_id for m in members):
            return None

        mat = np.vstack([vectors_by_id[m.id] for m in members])
        centroid = l2_normalize(np.array(json.loads(cluster.centroid_json), dtype=np.float32))
        mean_dist, min_sim = compute_cluster_dispersion(mat, centroid)

        if mean_dist <= self.config.split_max_mean_distance and min_sim >= self.config.split_min_member_similarity:
            return None

        mask_left, mask_right, c_left, c_right = bisect_vectors_2means(mat)
        left_members = [m for m, keep in zip(members, mask_left, strict=True) if keep]
        right_members = [m for m, keep in zip(members, mask_right, strict=True) if keep]

        if not left_members or not right_members:
            return None

        # Hysteresis check: prevent split -> immediate re-merge oscillation
        child_centroid_sim = float(np.dot(c_left, c_right))
        max_allowed_child_sim = self.config.merge_similarity_threshold - self.config.hysteresis_margin
        if child_centroid_sim > max_allowed_child_sim:
            return None

        return self._execute_split(
            session=session,
            cluster=cluster,
            left_members=left_members,
            right_members=right_members,
            c_left=c_left,
            c_right=c_right,
            mean_dist=mean_dist,
            min_sim=min_sim,
            child_centroid_sim=child_centroid_sim,
            vectors_by_id=vectors_by_id,
            reason_prefix="Split",
        )

    def force_split(
        self,
        session: Session,
        cluster: Cluster,
        vectors_by_id: dict[str, np.ndarray],
    ) -> tuple[str, tuple[tuple[str, np.ndarray, int, str | None], tuple[str, np.ndarray, int, str | None]]] | None:
        """Human-in-the-loop manual split of an active cluster with >= 2 members via spherical 2-means."""
        members = session.query(Record).filter(Record.cluster_id == cluster.id).all()
        if cluster.status != "active" or len(members) < 2 or any(m.id not in vectors_by_id for m in members):
            return None

        mat = np.vstack([vectors_by_id[m.id] for m in members])
        centroid = l2_normalize(np.array(json.loads(cluster.centroid_json or "[]"), dtype=np.float32))
        mean_dist, min_sim = compute_cluster_dispersion(mat, centroid)
        mask_left, mask_right, c_left, c_right = bisect_vectors_2means(mat)
        left_members = [m for m, keep in zip(members, mask_left, strict=True) if keep]
        right_members = [m for m, keep in zip(members, mask_right, strict=True) if keep]
        if not left_members or not right_members:
            return None

        return self._execute_split(
            session=session,
            cluster=cluster,
            left_members=left_members,
            right_members=right_members,
            c_left=c_left,
            c_right=c_right,
            mean_dist=mean_dist,
            min_sim=min_sim,
            child_centroid_sim=float(np.dot(c_left, c_right)),
            vectors_by_id=vectors_by_id,
            reason_prefix="Manual admin split:",
        )

    def _execute_split(
        self,
        session: Session,
        cluster: Cluster,
        left_members: list[Record],
        right_members: list[Record],
        c_left: np.ndarray,
        c_right: np.ndarray,
        mean_dist: float,
        min_sim: float,
        child_centroid_sim: float,
        vectors_by_id: dict[str, np.ndarray],
        reason_prefix: str,
    ) -> tuple[str, tuple[tuple[str, np.ndarray, int, str | None], tuple[str, np.ndarray, int, str | None]]]:
        children_meta: list[tuple[str, np.ndarray, int, str | None]] = []
        created_ids: list[str] = []

        for sub_members, sub_centroid in ((left_members, c_left), (right_members, c_right)):
            child_id = f"cl_{uuid.uuid4().hex[:12]}"
            created_ids.append(child_id)
            sims = [float(np.dot(vectors_by_id[m.id], sub_centroid)) for m in sub_members]
            conf = compute_cluster_confidence(sims, [m.assignment_method or "" for m in sub_members])
            medoid_id, medoid_title = _pick_medoid(sub_members, vectors_by_id, sub_centroid)

            child_cluster = Cluster(
                id=child_id,
                label=medoid_title[:256],
                size=len(sub_members),
                confidence=conf,
                medoid_record_id=medoid_id,
                centroid_json=json.dumps(sub_centroid.tolist()),
                status="active",
            )
            session.add(child_cluster)
            session.flush()

            for rec, sim_val in zip(sub_members, sims, strict=True):
                rec.cluster_id = child_id
                rec.similarity_score = sim_val

            children_meta.append((child_id, sub_centroid, len(sub_members), child_cluster.label))

        assert sum(len(x) for x in (left_members, right_members)) == cluster.size

        origin_id = cluster.id
        cluster.status = "split"
        cluster.size = 0

        max_allowed_child_sim = self.config.merge_similarity_threshold - self.config.hysteresis_margin
        evidence = {
            "origin_cluster_id": origin_id,
            "child_cluster_ids": created_ids,
            "child_sizes": [len(left_members), len(right_members)],
            "mean_cosine_distance": round(mean_dist, 4),
            "min_member_similarity": round(min_sim, 4),
            "child_centroid_similarity": round(child_centroid_sim, 4),
            "hysteresis_ceiling": round(max_allowed_child_sim, 4),
            "manual_override": reason_prefix.startswith("Manual"),
        }
        session.add(
            ClusterEvent(
                cluster_id=origin_id,
                event_type="cluster_split",
                reason=(
                    f"{reason_prefix} cluster {origin_id} into {created_ids[0]} ({len(left_members)}) & "
                    f"{created_ids[1]} ({len(right_members)}) "
                    f"(mean_dist={mean_dist:.4f}, min_sim={min_sim:.4f}, child_sim={child_centroid_sim:.4f})"
                ),
                evidence_json=json.dumps(evidence),
            )
        )
        for child_id in created_ids:
            session.add(
                ClusterEvent(
                    cluster_id=child_id,
                    event_type="cluster_created_from_split",
                    reason=f"Created child cluster {child_id} from split of {origin_id}",
                    evidence_json=json.dumps(evidence),
                )
            )
        return origin_id, (children_meta[0], children_meta[1])

    def check_emerging_issue(self, session: Session, cluster: Cluster) -> bool:
        """Flag clusters experiencing rapid growth inside emerging_window_minutes."""
        if cluster.status != "active" or cluster.size < self.config.emerging_min_records:
            return False

        already_flagged = (
            session.query(ClusterEvent)
            .filter(
                ClusterEvent.cluster_id == cluster.id,
                ClusterEvent.event_type == "emerging_issue_flagged",
            )
            .first()
        )
        if already_flagged is not None:
            return False

        members = session.query(Record).filter(Record.cluster_id == cluster.id).all()
        timestamps: list[datetime] = []
        for m in members:
            ts = m.source_created_at or m.ingested_at
            if ts is not None:
                timestamps.append(ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc))

        if len(timestamps) < self.config.emerging_min_records:
            return False

        timestamps.sort()
        window = timedelta(minutes=self.config.emerging_window_minutes)
        # Sliding two-pointer count inside the time window
        left = 0
        max_in_window = 0
        for right in range(len(timestamps)):
            while timestamps[right] - timestamps[left] > window:
                left += 1
            max_in_window = max(max_in_window, right - left + 1)

        if max_in_window >= self.config.emerging_min_records:
            session.add(
                ClusterEvent(
                    cluster_id=cluster.id,
                    event_type="emerging_issue_flagged",
                    reason=(
                        f"Emerging rapid-growth cluster {cluster.id}: "
                        f"{max_in_window} records arrived within {self.config.emerging_window_minutes} minutes"
                    ),
                    evidence_json=json.dumps(
                        {
                            "records_in_window": max_in_window,
                            "window_minutes": self.config.emerging_window_minutes,
                            "total_cluster_size": cluster.size,
                        }
                    ),
                )
            )
            return True
        return False

    def _are_recent_split_siblings(self, session: Session, cluster_a: str, cluster_b: str) -> bool:
        """Prevent immediate re-merge of two sibling clusters generated from the same split."""
        events_a = (
            session.query(ClusterEvent)
            .filter(
                ClusterEvent.cluster_id == cluster_a,
                ClusterEvent.event_type == "cluster_created_from_split",
            )
            .all()
        )
        for ev in events_a:
            try:
                data = json.loads(ev.evidence_json or "{}")
            except json.JSONDecodeError:
                continue
            children = set(data.get("child_cluster_ids", []))
            if cluster_a in children and cluster_b in children:
                return True
        return False
