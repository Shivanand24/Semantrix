"""Phase 5 adversarial & synthetic tests: merge, mixed-topic split, zero orphans, anti-oscillation, emerging issue."""

import json
import numpy as np
from sqlalchemy import func, select

from semantrix_core.clustering import ClusteringConfig, InMemoryCentroidIndex, IncrementalClusteringEngine
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.embedder import l2_normalize
from semantrix_core.lifecycle import LifecycleConfig, compute_cluster_confidence
from semantrix_core.models import Cluster, ClusterEvent, Record


def _make_engine(tmp_path, name: str = "phase5.db"):
    db_path = tmp_path / name
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    return engine, create_session_factory(engine)


def test_synthetic_converging_merge_and_zero_orphans(tmp_path) -> None:
    engine, sf = _make_engine(tmp_path, "merge.db")
    idx = InMemoryCentroidIndex()
    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=idx,
        config=ClusteringConfig(high_threshold=0.92, low_threshold=0.90),
        lifecycle_config=LifecycleConfig(merge_similarity_threshold=0.80, min_split_size=10),
    )

    # Seed Cluster A and Cluster B initially below merge threshold (cos = 0.707 < 0.80)
    va0 = l2_normalize(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    vb0 = l2_normalize(np.array([0.707, 0.707, 0.0], dtype=np.float32))
    ra = clusterer.ingest_record("a0", "A0", "", "A0", va0)
    rb = clusterer.ingest_record("b0", "B0", "", "B0", vb0)
    assert ra.cluster_id != rb.cluster_id

    # Pull Cluster A toward B via a1 until A and B's centroids converge >= 0.80 -> localized merge triggers!
    va1 = l2_normalize(np.array([0.93, 0.36, 0.0], dtype=np.float32))  # sim to va0 = 0.93 >= 0.92
    res_a1 = clusterer.ingest_record("a1", "A1", "", "A1", va1)

    assert res_a1.lifecycle is not None
    assert res_a1.lifecycle.merged_into_cluster_id == ra.cluster_id
    assert res_a1.lifecycle.retired_merged_cluster_id == rb.cluster_id

    # Subsequent record b1 near the merged survivor assigns cleanly
    vb1 = l2_normalize(np.array([0.85, 0.52, 0.0], dtype=np.float32))
    res_b1 = clusterer.ingest_record("b1", "B1", "", "B1", vb1)
    assert res_b1.cluster_id == ra.cluster_id

    with sf() as session:
        active_clusters = session.scalars(select(Cluster).where(Cluster.status == "active")).all()
        assert len(active_clusters) == 1
        survivor = active_clusters[0]
        assert survivor.size == 4

        # Zero orphaned records: all 4 records point to the surviving active cluster
        recs = session.scalars(select(Record)).all()
        assert len(recs) == 4
        assert all(r.cluster_id == survivor.id for r in recs)

        merge_events = session.scalars(
            select(ClusterEvent).where(ClusterEvent.event_type == "cluster_merged")
        ).all()
        assert len(merge_events) == 1
        ev_data = json.loads(merge_events[0].evidence_json or "{}")
        assert ev_data["centroid_similarity"] >= 0.80
        assert ev_data["moved_records"] == 1

    engine.dispose()


def test_deliberate_mixed_topic_split_zero_orphans_and_anti_oscillation(tmp_path) -> None:
    engine, sf = _make_engine(tmp_path, "split.db")
    idx = InMemoryCentroidIndex()
    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=idx,
        config=ClusteringConfig(high_threshold=0.20, low_threshold=0.10),
        lifecycle_config=LifecycleConfig(
            merge_similarity_threshold=0.72,
            min_split_size=4,
            split_max_mean_distance=0.18,
            split_min_member_similarity=0.82,
            hysteresis_margin=0.10,
        ),
    )

    # Inject two clearly distinct sub-topics (sim between A and B ~ 0.22 <= hysteresis ceiling 0.62)
    v_a1 = l2_normalize(np.array([0.78, 0.625, 0.0, 0.0], dtype=np.float32))
    v_a2 = l2_normalize(np.array([0.79, 0.613, 0.0, 0.0], dtype=np.float32))
    v_b1 = l2_normalize(np.array([0.78, -0.625, 0.0, 0.0], dtype=np.float32))
    v_b2 = l2_normalize(np.array([0.79, -0.613, 0.0, 0.0], dtype=np.float32))

    r0 = clusterer.ingest_record("m0", "Topic A1", "", "Topic A1", v_a1)
    r1 = clusterer.ingest_record("m1", "Topic A2", "", "Topic A2", v_a2)
    r2 = clusterer.ingest_record("m2", "Topic B1", "", "Topic B1", v_b1)
    r3 = clusterer.ingest_record("m3", "Topic B2", "", "Topic B2", v_b2)

    assert r1.cluster_id == r0.cluster_id
    assert r2.cluster_id == r0.cluster_id
    assert r3.lifecycle is not None
    assert r3.lifecycle.split_origin_cluster_id == r0.cluster_id
    assert r3.lifecycle.split_child_ids is not None
    child_a, child_b = r3.lifecycle.split_child_ids

    # Repeatedly run lifecycle checks (adversarial anti-oscillation check): must NOT re-merge or re-split
    for _ in range(5):
        act_a = clusterer.run_lifecycle_checks(child_a)
        act_b = clusterer.run_lifecycle_checks(child_b)
        assert act_a.merged_into_cluster_id is None
        assert act_b.merged_into_cluster_id is None
        assert act_a.split_origin_cluster_id is None
        assert act_b.split_origin_cluster_id is None

    with sf() as session:
        origin = session.get(Cluster, r0.cluster_id)
        assert origin is not None and origin.status == "split" and origin.size == 0

        active = session.scalars(select(Cluster).where(Cluster.status == "active")).all()
        assert len(active) == 2
        assert sum(c.size for c in active) == 4

        # Zero orphaned records: all records point to an active child cluster
        active_ids = {c.id for c in active}
        recs = session.scalars(select(Record)).all()
        assert len(recs) == 4
        assert all(r.cluster_id in active_ids for r in recs)

        split_events = session.scalars(
            select(ClusterEvent).where(ClusterEvent.event_type == "cluster_split")
        ).all()
        assert len(split_events) == 1
        ev = json.loads(split_events[0].evidence_json or "{}")
        assert ev["child_centroid_similarity"] <= 0.62

    engine.dispose()


def test_adversarial_near_threshold_no_oscillation(tmp_path) -> None:
    """Two clusters deliberately parked near the merge threshold merge cleanly and never oscillate."""
    engine, sf = _make_engine(tmp_path, "osc.db")
    idx = InMemoryCentroidIndex()
    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=idx,
        config=ClusteringConfig(high_threshold=0.95, low_threshold=0.90),
        lifecycle_config=LifecycleConfig(
            merge_similarity_threshold=0.72,
            min_split_size=4,
            split_max_mean_distance=0.35,
            split_min_member_similarity=0.50,
            hysteresis_margin=0.10,
        ),
    )

    # Create two clusters with cosine similarity = 0.725 (just above merge_similarity_threshold)
    v1 = l2_normalize(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    v2 = l2_normalize(np.array([0.725, 0.6887, 0.0], dtype=np.float32))
    r1 = clusterer.ingest_record("o1", "Cluster 1", "", "Cluster 1", v1)
    r2 = clusterer.ingest_record("o2", "Cluster 2", "", "Cluster 2", v2)
    assert r1.cluster_id != r2.cluster_id

    merge_action = clusterer.run_lifecycle_checks(r2.cluster_id)
    survivor_id = merge_action.merged_into_cluster_id
    assert survivor_id in {r1.cluster_id, r2.cluster_id}

    # Run repeated lifecycle sweeps: merged cluster must remain stable and never split/oscillate
    with sf() as session:
        events_before = session.scalar(select(func.count()).select_from(ClusterEvent)) or 0

    for _ in range(5):
        action = clusterer.run_lifecycle_checks(survivor_id)
        assert action.split_origin_cluster_id is None
        assert action.merged_into_cluster_id is None

    with sf() as session:
        events_after = session.scalar(select(func.count()).select_from(ClusterEvent)) or 0
        assert events_after == events_before

    engine.dispose()


def test_emerging_issue_rapid_spike_vs_normal_spread(tmp_path) -> None:
    engine, sf = _make_engine(tmp_path, "emerging.db")
    idx = InMemoryCentroidIndex()
    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=idx,
        config=ClusteringConfig(high_threshold=0.80, low_threshold=0.50),
        lifecycle_config=LifecycleConfig(emerging_window_minutes=120, emerging_min_records=5, min_split_size=20),
    )

    v_spike = l2_normalize(np.array([1.0, 0.0, 0.0], dtype=np.float32))
    v_slow = l2_normalize(np.array([0.0, 1.0, 0.0], dtype=np.float32))

    # 6 arrivals within 50 minutes -> triggers emerging_issue_flagged exactly once
    spike_cid = ""
    for i in range(6):
        res = clusterer.ingest_record(
            f"sp_{i}",
            "Production outage 502 error",
            "",
            "Production outage 502 error",
            v_spike,
            source_created_at=f"2024-06-01T10:{i * 10:02d}:00Z",
        )
        spike_cid = res.cluster_id

    # 6 arrivals spaced 2 days apart -> must NOT flag emerging issue
    slow_cid = ""
    for i in range(6):
        res = clusterer.ingest_record(
            f"sl_{i}",
            "General design pattern question",
            "",
            "General design pattern question",
            v_slow,
            source_created_at=f"2024-06-{1 + i * 2:02d}T10:00:00Z",
        )
        slow_cid = res.cluster_id

    with sf() as session:
        spike_flags = session.scalars(
            select(ClusterEvent).where(
                ClusterEvent.cluster_id == spike_cid,
                ClusterEvent.event_type == "emerging_issue_flagged",
            )
        ).all()
        slow_flags = session.scalars(
            select(ClusterEvent).where(
                ClusterEvent.cluster_id == slow_cid,
                ClusterEvent.event_type == "emerging_issue_flagged",
            )
        ).all()
        assert len(spike_flags) == 1
        assert len(slow_flags) == 0

    assert compute_cluster_confidence([0.9, 0.8], ["centroid_direct", "llm_adjudicated"]) == 0.91
    engine.dispose()
