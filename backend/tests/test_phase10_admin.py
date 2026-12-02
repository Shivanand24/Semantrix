"""Phase 10 tests: human-in-the-loop merge suggestions, manual merge, and manual split overrides."""

import asyncio
import httpx
import numpy as np

from app.main import create_app
from semantrix_core.clustering import InMemoryCentroidIndex
from semantrix_core.config import Settings
from semantrix_core.embedder import l2_normalize
from semantrix_core.llm_adjudicator import MockLLMAdjudicator


class _AdminTestEmbedder:
    dimension = 4

    def embed_texts(self, texts, batch_size: int = 64) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            if "alpha" in low:
                vecs.append([1.0, 0.0, 0.0, 0.0])
            elif "beta" in low:
                vecs.append([0.0, 1.0, 0.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0, 0.0])
        return l2_normalize(np.array(vecs, dtype=np.float32))


def test_manual_merge_split_and_suggestions(tmp_path) -> None:
    db_path = tmp_path / "phase10_admin.db"
    app = create_app(
        settings_override=Settings(
            semantrix_env="test",
            database_url=f"sqlite:///{db_path.as_posix()}",
            centroid_backend="memory",
            llm_provider="mock",
        ),
        embedder_override=_AdminTestEmbedder(),
        centroid_index_override=InMemoryCentroidIndex(),
        adjudicator_override=MockLLMAdjudicator(),
    )

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r1 = (await client.post("/api/v1/records/ingest", json={"record_id": "a1", "title": "Alpha topic"})).json()
                r2 = (await client.post("/api/v1/records/ingest", json={"record_id": "b1", "title": "Beta topic"})).json()
                c1, c2 = r1["cluster_id"], r2["cluster_id"]
                assert c1 != c2

                # Detail includes system-suggested merge candidate
                detail = (await client.get(f"/api/v1/clusters/{c1}")).json()
                assert any(s["cluster_id"] == c2 for s in detail["suggested_merges"])

                # Self-merge returns 400
                bad_merge = await client.post(f"/api/v1/clusters/{c1}/merge", json={"target_cluster_id": c1})
                assert bad_merge.status_code == 400

                # Manual merge c2 into c1
                merged = await client.post(f"/api/v1/clusters/{c2}/merge", json={"target_cluster_id": c1})
                assert merged.status_code == 200
                assert merged.json()["merged_into_cluster_id"] == c1

                merged_detail = (await client.get(f"/api/v1/clusters/{c1}")).json()
                assert merged_detail["cluster"]["size"] == 2
                assert merged_detail["events"][0]["evidence"]["manual_override"] is True

                # Manual split c1 back into two child clusters
                split_resp = await client.post(f"/api/v1/clusters/{c1}/split")
                assert split_resp.status_code == 200
                children = split_resp.json()["split_child_ids"]
                assert len(children) == 2

                # Singleton child cannot be split further -> 400
                bad_split = await client.post(f"/api/v1/clusters/{children[0]}/split")
                assert bad_split.status_code == 400

                stats = (await client.get("/api/v1/stats")).json()
                assert stats["total_records"] == 2
                assert stats["active_clusters"] == 2

    asyncio.run(_run())
