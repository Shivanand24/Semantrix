"""Deterministic SQLite -> Qdrant rebuild utilities for disaster recovery (ADR-003)."""

from __future__ import annotations

import json
import numpy as np
from sqlalchemy.orm import Session, sessionmaker

from semantrix_core.clustering import CentroidIndex
from semantrix_core.embedder import l2_normalize
from semantrix_core.models import Cluster, Record
from semantrix_core.vector_store import CENTROIDS_COLLECTION, QdrantVectorStore, RECORDS_COLLECTION


def rebuild_centroid_index_from_sqlite(
    session_factory: sessionmaker[Session],
    centroid_index: CentroidIndex,
) -> int:
    """Reconstruct all active cluster centroids from SQLite into the given CentroidIndex."""
    restored = 0
    with session_factory() as session:
        active_clusters = session.query(Cluster).filter(Cluster.status == "active").all()
        for cluster in active_clusters:
            if not cluster.centroid_json:
                continue
            vec = l2_normalize(np.array(json.loads(cluster.centroid_json), dtype=np.float32))
            centroid_index.upsert(cluster.id, vec, cluster.size, cluster.label)
            restored += 1
    return restored


def rebuild_qdrant_from_sqlite(
    session_factory: sessionmaker[Session],
    vector_store: QdrantVectorStore,
    vector_size: int = 384,
    include_records: bool = False,
    embedder=None,
) -> dict[str, int]:
    """Recreate Qdrant collections deterministically from authoritative SQLite tables."""
    vector_store.ensure_collection(CENTROIDS_COLLECTION, vector_size=vector_size, recreate=True)

    restored_centroids = 0
    restored_records = 0

    with session_factory() as session:
        active_clusters = session.query(Cluster).filter(Cluster.status == "active").all()
        for cluster in active_clusters:
            if not cluster.centroid_json:
                continue
            vec = l2_normalize(np.array(json.loads(cluster.centroid_json), dtype=np.float32))
            vector_store.upsert_centroid(
                cluster_id=cluster.id,
                centroid_vector=vec,
                size=cluster.size,
                label=cluster.label,
                collection_name=CENTROIDS_COLLECTION,
            )
            restored_centroids += 1

        if include_records:
            if embedder is None:
                raise ValueError("embedder is required when include_records=True")
            vector_store.ensure_collection(RECORDS_COLLECTION, vector_size=vector_size, recreate=True)
            rows = session.query(Record).all()
            if rows:
                texts = [r.clean_text for r in rows]
                vecs = embedder.embed_texts(texts, batch_size=64)
                payload_rows = [
                    {
                        "id": r.id,
                        "title": r.title,
                        "creation_date": r.source_created_at.isoformat() if r.source_created_at else "",
                    }
                    for r in rows
                ]
                restored_records = vector_store.upsert_records(
                    records=payload_rows,
                    vectors=vecs,
                    collection_name=RECORDS_COLLECTION,
                )

    return {"restored_centroids": restored_centroids, "restored_records": restored_records}
