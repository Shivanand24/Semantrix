"""Phase 5 verification script: run 1,000-record chronological replay with lifecycle checks and verify zero orphans."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from sqlalchemy import func, select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.clustering import ClusteringConfig, InMemoryCentroidIndex, IncrementalClusteringEngine
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.lifecycle import LifecycleConfig
from semantrix_core.models import Cluster, ClusterEvent, Record


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    working_path = root / "data" / "processed" / "working_10k.jsonl"
    cache_path = root / "data" / "processed" / "embeddings_minilm_10k.npz"

    with working_path.open("r", encoding="utf-8") as fh:
        records = [json.loads(line) for _, line in zip(range(1000), fh)]

    vectors = np.load(cache_path, allow_pickle=False)["vectors"][:1000]

    db_path = root / "data" / "processed" / "semantrix_phase5_check.db"
    if db_path.exists():
        db_path.unlink()
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)

    clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=InMemoryCentroidIndex(),
        config=ClusteringConfig(high_threshold=0.46, low_threshold=0.32, enable_lifecycle=True),
        lifecycle_config=LifecycleConfig(),
    )

    t0 = time.perf_counter()
    for rec, vec in zip(records, vectors, strict=True):
        clusterer.ingest_record(
            record_id=str(rec["id"]),
            title=str(rec["title"]),
            body=str(rec.get("body", "")),
            clean_text=str(rec["clean_text"]),
            vector=vec,
            source_created_at=rec.get("creation_date"),
        )
    elapsed = round(time.perf_counter() - t0, 2)

    with sf() as session:
        total_records = session.scalar(select(func.count()).select_from(Record)) or 0
        active_clusters = session.scalars(select(Cluster).where(Cluster.status == "active")).all()
        active_ids = {c.id for c in active_clusters}
        all_recs = session.scalars(select(Record)).all()
        orphans = sum(1 for r in all_recs if r.cluster_id not in active_ids)

        event_counts = dict(
            session.execute(select(ClusterEvent.event_type, func.count()).group_by(ClusterEvent.event_type)).all()
        )
        sample_split = session.scalars(
            select(ClusterEvent).where(ClusterEvent.event_type == "cluster_split")
        ).first()
        sample_merge = session.scalars(
            select(ClusterEvent).where(ClusterEvent.event_type == "cluster_merged")
        ).first()

    engine.dispose()

    summary = {
        "records_replayed": total_records,
        "elapsed_sec": elapsed,
        "active_clusters": len(active_clusters),
        "orphaned_records": orphans,
        "event_counts": event_counts,
        "sample_split_reason": sample_split.reason if sample_split else None,
        "sample_merge_reason": sample_merge.reason if sample_merge else None,
    }
    out_path = root / "eval" / "phase5_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert orphans == 0, f"Found {orphans} orphaned records!"


if __name__ == "__main__":
    main()
