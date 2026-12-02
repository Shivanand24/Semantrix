"""Smoke tests for SQLite WAL configuration, CORS, and FastAPI health endpoint."""

import asyncio
import httpx
from sqlalchemy import text

from app.main import create_app
from semantrix_core.config import get_settings


def test_health_endpoint_cors_and_sqlite_wal(tmp_path, monkeypatch) -> None:
    db_path = tmp_path / "test_semantrix.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path.as_posix()}")
    get_settings.cache_clear()

    app = create_app()

    async def _run() -> None:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                response = await client.get(
                    "/health",
                    headers={"Origin": "http://localhost:3000"},
                )
                assert response.status_code == 200
                assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
                payload = response.json()
                assert payload["status"] == "ok"
                assert payload["sqlite_journal_mode"].lower() == "wal"

            with app.state.session_factory() as session:
                tables = {
                    row[0]
                    for row in session.execute(
                        text("SELECT name FROM sqlite_master WHERE type='table';")
                    ).all()
                }
                assert {"clusters", "records", "cluster_events", "llm_calls"}.issubset(tables)

    asyncio.run(_run())
    get_settings.cache_clear()
