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
