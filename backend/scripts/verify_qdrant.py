"""Phase 0 verification script: create a Qdrant test collection, insert vectors, and run payload-filtered search."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from semantrix_core.config import get_settings


def main() -> None:
    settings = get_settings()
    client = QdrantClient(url=settings.qdrant_url)
    collection_name = "semantrix_phase0_smoke"

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )

    client.upsert(
        collection_name=collection_name,
        points=[
            PointStruct(id=1, vector=[1.0, 0.0, 0.0, 0.0], payload={"cluster_id": "c_alpha", "title": "Enable dark mode"}),
            PointStruct(id=2, vector=[0.95, 0.05, 0.0, 0.0], payload={"cluster_id": "c_beta", "title": "Disable dark mode"}),
            PointStruct(id=3, vector=[0.0, 1.0, 0.0, 0.0], payload={"cluster_id": "c_alpha", "title": "Python venv issue"}),
        ],
    )

    results = client.query_points(
        collection_name=collection_name,
        query=[1.0, 0.0, 0.0, 0.0],
        query_filter=Filter(
            must=[FieldCondition(key="cluster_id", match=MatchValue(value="c_alpha"))]
        ),
        limit=5,
    ).points

    print(f"Filtered query returned {len(results)} points:")
    for hit in results:
        print(f"  id={hit.id} score={hit.score:.4f} payload={hit.payload}")

    assert len(results) == 2
    assert results[0].id == 1

    client.delete_collection(collection_name)
    print("Qdrant Phase 0 smoke verification PASSED.")


if __name__ == "__main__":
    main()
