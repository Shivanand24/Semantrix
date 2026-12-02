"""Qdrant vector store client wrapper for records and centroid collections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import uuid

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams


RECORDS_COLLECTION = "semantrix_records"
CENTROIDS_COLLECTION = "semantrix_centroids"


def deterministic_point_id(namespace: str, item_id: str) -> str:
    """Convert any string ID into a deterministic UUIDv5 accepted by Qdrant."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"semantrix:{namespace}:{item_id}"))


@dataclass(slots=True)
class NeighborHit:
    """Nearest-neighbor result from Qdrant."""

    item_id: str
    score: float
    payload: dict


class QdrantVectorStore:
    """Manages vector storage and ANN search in Qdrant (vectors + minimal payloads only)."""

    def __init__(self, url: str = "http://localhost:6333", check_compatibility: bool = False) -> None:
        self.client = QdrantClient(url=url, check_compatibility=check_compatibility)

    def ensure_collection(self, collection_name: str, vector_size: int, recreate: bool = False) -> None:
        """Ensure a cosine-similarity Qdrant collection exists with the expected vector dimension."""
        exists = self.client.collection_exists(collection_name)
        if exists and recreate:
            self.client.delete_collection(collection_name)
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def upsert_records(
        self,
        records: Sequence[dict],
        vectors: np.ndarray,
        collection_name: str = RECORDS_COLLECTION,
        batch_size: int = 256,
    ) -> int:
        """Batch-upsert record vectors with minimal payloads (record_id, title, creation_date)."""
        if len(records) != len(vectors):
            raise ValueError(f"Mismatched records ({len(records)}) and vectors ({len(vectors)})")

        total = len(records)
        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            points = [
                PointStruct(
                    id=deterministic_point_id("record", str(rec["id"])),
                    vector=vectors[idx].tolist(),
                    payload={
                        "record_id": str(rec["id"]),
                        "title": str(rec["title"])[:240],
                        "creation_date": str(rec.get("creation_date", "")),
                    },
                )
                for idx, rec in enumerate(records[start:end], start=start)
            ]
            self.client.upsert(collection_name=collection_name, points=points, wait=True)
        return total

    def search_records(
        self,
        query_vector: np.ndarray | list[float],
        limit: int = 5,
        exclude_record_id: str | None = None,
        collection_name: str = RECORDS_COLLECTION,
    ) -> list[NeighborHit]:
        """Query nearest neighbor records in Qdrant."""
        vec = query_vector.tolist() if isinstance(query_vector, np.ndarray) else list(query_vector)
        query_filter = None
        if exclude_record_id is not None:
            query_filter = Filter(
                must_not=[FieldCondition(key="record_id", match=MatchValue(value=str(exclude_record_id)))]
            )

        hits = self.client.query_points(
            collection_name=collection_name,
            query=vec,
            query_filter=query_filter,
            limit=limit,
        ).points

        return [
            NeighborHit(
                item_id=str((hit.payload or {}).get("record_id", hit.id)),
                score=float(hit.score),
                payload=dict(hit.payload or {}),
            )
            for hit in hits
        ]

    def count(self, collection_name: str = RECORDS_COLLECTION) -> int:
        """Return exact point count in collection."""
        return int(self.client.count(collection_name=collection_name, exact=True).count)

    def get_record_vectors(
        self,
        record_ids: Sequence[str],
        collection_name: str = RECORDS_COLLECTION,
    ) -> dict[str, np.ndarray]:
        """Retrieve stored vectors from Qdrant by record_id (rebuildable fallback cache)."""
        if not record_ids:
            return {}
        point_ids = [deterministic_point_id("record", str(rid)) for rid in record_ids]
        points = self.client.retrieve(collection_name=collection_name, ids=point_ids, with_vectors=True)
        out: dict[str, np.ndarray] = {}
        for pt in points:
            rid = str((pt.payload or {}).get("record_id", ""))
            if rid and pt.vector is not None:
                out[rid] = np.array(pt.vector, dtype=np.float32)
        return out

    def upsert_centroid(
        self,
        cluster_id: str,
        centroid_vector: np.ndarray | list[float],
        size: int,
        label: str | None = None,
        collection_name: str = CENTROIDS_COLLECTION,
    ) -> None:
        """Upsert a cluster's L2-normalized centroid vector into Qdrant."""
        vec = centroid_vector.tolist() if isinstance(centroid_vector, np.ndarray) else list(centroid_vector)
        self.client.upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=deterministic_point_id("centroid", cluster_id),
                    vector=vec,
                    payload={
                        "cluster_id": cluster_id,
                        "size": int(size),
                        "label": (label or "")[:240],
                    },
                )
            ],
            wait=True,
        )

    def delete_centroid(self, cluster_id: str, collection_name: str = CENTROIDS_COLLECTION) -> None:
        """Delete a retired/merged cluster centroid from Qdrant."""
        self.client.delete(
            collection_name=collection_name,
            points_selector=[deterministic_point_id("centroid", cluster_id)],
            wait=True,
        )

    def search_centroids(
        self,
        query_vector: np.ndarray | list[float],
        limit: int = 3,
        exclude_cluster_id: str | None = None,
        collection_name: str = CENTROIDS_COLLECTION,
    ) -> list[NeighborHit]:
        """Search nearest cluster centroids in Qdrant."""
        vec = query_vector.tolist() if isinstance(query_vector, np.ndarray) else list(query_vector)
        query_filter = None
        if exclude_cluster_id is not None:
            query_filter = Filter(
                must_not=[FieldCondition(key="cluster_id", match=MatchValue(value=str(exclude_cluster_id)))]
            )

        hits = self.client.query_points(
            collection_name=collection_name,
            query=vec,
            query_filter=query_filter,
            limit=limit,
        ).points

        return [
            NeighborHit(
                item_id=str((hit.payload or {}).get("cluster_id", hit.id)),
                score=float(hit.score),
                payload=dict(hit.payload or {}),
            )
            for hit in hits
        ]
