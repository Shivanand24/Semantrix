"""Phase 9 recovery tests: wipe CentroidIndex and restore deterministically from SQLite."""

import numpy as np

from semantrix_core.clustering import ClusteringConfig, InMemoryCentroidIndex, IncrementalClusteringEngine
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.embedder import l2_normalize
from semantrix_core.recovery import rebuild_centroid_index_from_sqlite


def test_rebuild_centroid_index_from_sqlite_restores_search(tmp_path) -> None:
    db_path = tmp_path / "recovery.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)

    idx = InMemoryCentroidIndex()
    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=idx,
        config=ClusteringConfig(high_threshold=0.80, low_threshold=0.50),
    )

    v1 = l2_normalize(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    v2 = l2_normalize(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
    r1 = clusterer.ingest_record("r1", "Dark mode", "", "Dark mode", v1)
    r2 = clusterer.ingest_record("r2", "SQL tuning", "", "SQL tuning", v2)

    # Simulate total vector index loss
    fresh_idx = InMemoryCentroidIndex()
    assert fresh_idx.search(v1, limit=2) == []

    restored = rebuild_centroid_index_from_sqlite(sf, fresh_idx)
    assert restored == 2

    hits = fresh_idx.search(v1, limit=2)
    assert hits[0].item_id == r1.cluster_id
    assert np.isclose(hits[0].score, 1.0, atol=1e-5)
    assert hits[1].item_id == r2.cluster_id

    engine.dispose()
