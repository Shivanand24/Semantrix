"""Phase 3 tests: centroid L2 re-normalization, idempotency, medoid selection, drift test, and eval protocol."""

import json
import numpy as np
from sqlalchemy import func, select

from semantrix_core.clustering import (
    ClusteringConfig,
    FastIncrementalClusterer,
    InMemoryCentroidIndex,
    IncrementalClusteringEngine,
    evaluate_chronological_pairs,
    update_centroid,
)
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.embedder import l2_normalize
from semantrix_core.models import Cluster, ClusterEvent, Record


def test_centroid_stays_unit_normalized_across_updates() -> None:
    rng = np.random.default_rng(42)
    for mode in ("running_mean", "decay_weighted"):
        c = l2_normalize(rng.normal(size=16).astype(np.float32))
        for step in range(1, 51):
            v = l2_normalize(rng.normal(size=16).astype(np.float32))
            c = update_centroid(c, v, current_size=step, mode=mode, decay_alpha=0.2)
            assert np.isclose(np.linalg.norm(c), 1.0, atol=1e-5)


def test_sqlite_engine_idempotency_and_medoid(tmp_path) -> None:
    db_path = tmp_path / "phase3.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)

    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=InMemoryCentroidIndex(),
        config=ClusteringConfig(high_threshold=0.80, low_threshold=0.50),
    )

    v1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.98, 0.20, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    r1 = clusterer.ingest_record("q1", "Dark mode toggle", "How to turn on?", "Dark mode toggle", v1, "2024-01-01T00:00:00Z")
    r2 = clusterer.ingest_record("q2", "Enable dark theme", "Enable dark UI?", "Enable dark theme", v2, "2024-01-02T00:00:00Z")
    r3 = clusterer.ingest_record("q3", "SQL index tuning", "Postgres B-tree", "SQL index tuning", v3, "2024-01-03T00:00:00Z")

    assert r1.decision == "new_cluster"
    assert r2.decision == "assigned"
    assert r2.cluster_id == r1.cluster_id
    assert r3.decision == "new_cluster"
    assert r3.cluster_id != r1.cluster_id

    # Re-ingest q2 (idempotency check)
    r2_dup = clusterer.ingest_record("q2", "Enable dark theme", "Enable dark UI?", "Enable dark theme", v2, "2024-01-02T00:00:00Z")
    assert r2_dup.skipped_idempotent is True
    assert r2_dup.cluster_id == r2.cluster_id

    with sf() as session:
        c1 = session.get(Cluster, r1.cluster_id)
        assert c1 is not None and c1.size == 2
        centroid_vec = np.array(json.loads(c1.centroid_json or "[]"), dtype=np.float32)
        assert np.isclose(np.linalg.norm(centroid_vec), 1.0, atol=1e-5)
        total_records = session.scalar(select(func.count()).select_from(Record))
        total_events = session.scalar(select(func.count()).select_from(ClusterEvent))
        assert total_records == 3
        assert total_events == 3

    reps = clusterer.get_cluster_representatives(r1.cluster_id, k=2)
    assert len(reps) == 2
    assert reps[0].similarity_to_centroid >= reps[1].similarity_to_centroid
    engine.dispose()


def test_deliberate_topic_drift_running_mean_vs_decay_weighted() -> None:
    """Deliberate drift test: cluster seeded with Topic A, then fed vectors drifting toward Topic B."""
    topic_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    topic_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    results = {}
    for mode in ("running_mean", "decay_weighted"):
        c = FastIncrementalClusterer(
            config=ClusteringConfig(high_threshold=0.70, low_threshold=0.50, update_mode=mode, decay_alpha=0.25)
        )
        # Seed 15 records firmly on Topic A
        for i in range(15):
            c.ingest(f"a_{i}", topic_a)
        cid = c.record_to_cluster["a_0"]

        # Gradually drift subsequent arrivals toward Topic B
        for step in range(1, 16):
            alpha = min(1.0, step * 0.06)
            drifting_vec = l2_normalize((1.0 - alpha) * topic_a + alpha * topic_b)
            c.ingest(f"drift_{step}", drifting_vec)

        final_centroid = c.centroids[cid]
        results[mode] = float(np.dot(final_centroid, topic_b))

    # Decay-weighted tracks recent drift noticeably further toward Topic B than plain running mean
    assert results["decay_weighted"] > results["running_mean"]


def test_chronological_pairwise_eval_protocol() -> None:
    records = [
        {"id": "1", "creation_date": "2024-01-01T00:00:00"},
        {"id": "2", "creation_date": "2024-01-02T00:00:00"},
        {"id": "3", "creation_date": "2024-01-03T00:00:00"},
    ]
    vecs = l2_normalize(
        np.array(
            [
                [1.0, 0.0, 0.0],
                [0.98, 0.15, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    )
    pairs = [
        {
            "post_a_id": "1",
            "post_b_id": "2",
            "label": 1,
            "pair_type": "duplicate",
            "flags": [],
            "post_a": {"creation_date": "2024-01-01T00:00:00"},
            "post_b": {"creation_date": "2024-01-02T00:00:00"},
        },
        {
            "post_a_id": "1",
            "post_b_id": "3",
            "label": 0,
            "pair_type": "random_negative",
            "flags": [],
            "post_a": {"creation_date": "2024-01-01T00:00:00"},
            "post_b": {"creation_date": "2024-01-03T00:00:00"},
        },
    ]

    metrics, _ = evaluate_chronological_pairs(
        records,
        vecs,
        pairs,
        ClusteringConfig(high_threshold=0.80, low_threshold=0.50),
    )
    assert metrics["f1"] == 1.0
    assert metrics["total_clusters"] == 2
