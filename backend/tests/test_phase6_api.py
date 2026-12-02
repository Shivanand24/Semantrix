"""Phase 6 API tests: validation, 404 envelopes, pagination, SSE replay, and concurrency safety."""

import asyncio
import json
import httpx
import numpy as np
from sqlalchemy import select

from app.main import create_app
from semantrix_core.clustering import InMemoryCentroidIndex
from semantrix_core.config import Settings
from semantrix_core.embedder import l2_normalize
from semantrix_core.llm_adjudicator import MockLLMAdjudicator
from semantrix_core.models import Cluster, Record


class _DeterministicEmbedder:
    """Fast 4D deterministic embedder for API and concurrency tests."""

    dimension = 4

    def embed_texts(self, texts, batch_size: int = 64) -> np.ndarray:
        vecs = []
        for t in texts:
            low = t.lower()
            if "dark" in low or "theme" in low:
                vecs.append([1.0, 0.1, 0.0, 0.0])
            elif "sql" in low or "postgres" in low:
                vecs.append([0.0, 0.0, 1.0, 0.1])
            elif "docker" in low or "wsl" in low:
                vecs.append([0.0, 1.0, 0.0, 0.1])
            else:
                vecs.append([0.4, 0.0, 0.0, 0.9])
        return l2_normalize(np.array(vecs, dtype=np.float32))


def _build_test_app(tmp_path, replay_items=None):
    db_path = tmp_path / "phase6_api.db"
    settings = Settings(
        semantrix_env="test",
        database_url=f"sqlite:///{db_path.as_posix()}",
        centroid_backend="memory",
        llm_provider="mock",
    )
    return create_app(
        settings_override=settings,
        embedder_override=_DeterministicEmbedder(),
        centroid_index_override=InMemoryCentroidIndex(),
        adjudicator_override=MockLLMAdjudicator(duplicate_threshold=0.39),
        replay_items_override=replay_items,
    )


def test_api_crud_validation_404_and_summarization(tmp_path) -> None:
    app = _build_test_app(tmp_path)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                # 1. OpenAPI docs live
                openapi = await client.get("/openapi.json")
                assert openapi.status_code == 200
                assert "/api/v1/records/ingest" in openapi.json()["paths"]

                # 2. Invalid blank title -> 422 structured error envelope
                bad_req = await client.post("/api/v1/records/ingest", json={"title": "   ", "body": "x"})
                assert bad_req.status_code == 422
                assert bad_req.json()["error"]["code"] == "validation_error"

                # 3. Nonexistent cluster/record -> 404 structured error envelope
                missing_cl = await client.get("/api/v1/clusters/cl_does_not_exist")
                assert missing_cl.status_code == 404
                assert missing_cl.json()["error"]["code"] == "http_404"

                missing_rec = await client.get("/api/v1/records/rec_missing")
                assert missing_rec.status_code == 404

                # 4. Ingest two similar dark-mode records + one SQL record
                r1 = await client.post(
                    "/api/v1/records/ingest",
                    json={"record_id": "q1", "title": "How to enable dark mode?", "body": "IDE settings"},
                )
                assert r1.status_code == 200
                cid_dark = r1.json()["cluster_id"]

                r2 = await client.post(
                    "/api/v1/records/ingest",
                    json={"record_id": "q2", "title": "Turn on dark theme", "body": "Preferences"},
                )
                assert r2.status_code == 200
                assert r2.json()["cluster_id"] == cid_dark
                assert r2.json()["decision"] == "assigned"

                # Idempotency check on q2
                r2_dup = await client.post(
                    "/api/v1/records/ingest",
                    json={"record_id": "q2", "title": "Turn on dark theme", "body": "Preferences"},
                )
                assert r2_dup.status_code == 200
                assert r2_dup.json()["skipped_idempotent"] is True

                r3 = await client.post(
                    "/api/v1/records/ingest",
                    json={"record_id": "q3", "title": "Postgres SQL index tuning", "body": "B-tree"},
                )
                assert r3.status_code == 200
                assert r3.json()["cluster_id"] != cid_dark

                # 5. Pagination, filtering, and search on /clusters
                cl_list = await client.get("/api/v1/clusters?page=1&page_size=1&sort_by=size&sort_order=desc")
                assert cl_list.status_code == 200
                data = cl_list.json()
                assert data["total"] == 2
                assert data["has_next"] is True
                assert data["items"][0]["id"] == cid_dark
                assert data["items"][0]["size"] == 2

                search_res = await client.get("/api/v1/clusters?search=Postgres")
                assert search_res.status_code == 200
                assert search_res.json()["total"] == 1

                # 6. Cluster detail, summarize, record detail, events, stats
                detail = await client.get(f"/api/v1/clusters/{cid_dark}")
                assert detail.status_code == 200
                assert len(detail.json()["members"]) == 2
                assert len(detail.json()["events"]) >= 2

                summ = await client.post(f"/api/v1/clusters/{cid_dark}/summarize")
                assert summ.status_code == 200
                assert summ.json()["status"] == "success"

                rec_detail = await client.get("/api/v1/records/q2")
                assert rec_detail.status_code == 200
                assert rec_detail.json()["cluster"]["id"] == cid_dark

                events = await client.get("/api/v1/events?limit=10")
                assert events.status_code == 200
                assert events.json()["total"] >= 3

                stats = await client.get("/api/v1/stats")
                assert stats.status_code == 200
                assert stats.json()["total_records"] == 3
                assert stats.json()["active_clusters"] == 2

    asyncio.run(_run())


def test_sse_replay_stream_and_reset(tmp_path) -> None:
    embedder = _DeterministicEmbedder()
    sample_records = [
        {"id": "s1", "title": "Enable dark theme", "body": "", "clean_text": "Enable dark theme", "creation_date": "2024-01-01T00:00:00Z"},
        {"id": "s2", "title": "Dark theme settings", "body": "", "clean_text": "Dark theme settings", "creation_date": "2024-01-02T00:00:00Z"},
        {"id": "s3", "title": "SQL query optimization", "body": "", "clean_text": "SQL query optimization", "creation_date": "2024-01-03T00:00:00Z"},
    ]
    vecs = embedder.embed_texts([r["clean_text"] for r in sample_records])
    replay_items = [(rec, vecs[i]) for i, rec in enumerate(sample_records)]

    app = _build_test_app(tmp_path, replay_items=replay_items)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                sse_resp = await client.get("/api/v1/replay/stream?limit=3&delay_ms=0&reset=true")
                assert sse_resp.status_code == 200
                assert sse_resp.headers["content-type"].startswith("text/event-stream")

                body = sse_resp.text
                assert "event: record_ingested" in body
                assert "event: replay_complete" in body

                stats = await client.get("/api/v1/stats")
                assert stats.json()["total_records"] == 3
                assert stats.json()["active_clusters"] == 2

                reset_resp = await client.post("/api/v1/replay/reset")
                assert reset_resp.status_code == 200
                assert reset_resp.json()["cleared_records"] == 3

                stats_after = await client.get("/api/v1/stats")
                assert stats_after.json()["total_records"] == 0

    asyncio.run(_run())


def test_concurrent_ingest_and_reads_no_corrupted_state(tmp_path) -> None:
    app = _build_test_app(tmp_path)

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                tasks = [
                    client.post(
                        "/api/v1/records/ingest",
                        json={"record_id": f"c_{i}", "title": f"Dark mode variant {i}" if i % 2 == 0 else f"Postgres SQL tuning {i}"},
                    )
                    for i in range(6)
                ] + [
                    client.get("/api/v1/clusters"),
                    client.get("/api/v1/stats"),
                    client.get("/health"),
                ]
                responses = await asyncio.gather(*tasks)
                assert all(r.status_code == 200 for r in responses)

                stats = (await client.get("/api/v1/stats")).json()
                assert stats["total_records"] == 6
                assert stats["active_clusters"] == 2

            with app.state.session_factory() as session:
                active = session.scalars(select(Cluster).where(Cluster.status == "active")).all()
                active_ids = {c.id for c in active}
                recs = session.scalars(select(Record)).all()
                assert sum(c.size for c in active) == len(recs) == 6
                assert all(r.cluster_id in active_ids for r in recs)

    asyncio.run(_run())
