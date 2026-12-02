"""FastAPI entrypoint for Semantrix backend."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from semantrix_core.config import get_settings
from semantrix_core.db import Base, create_db_engine, create_session_factory
import semantrix_core.models  # noqa: F401 - register ORM tables


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        Base.metadata.create_all(bind=engine)
        app_instance.state.engine = engine
        app_instance.state.session_factory = session_factory
        yield
        engine.dispose()

    app_instance = FastAPI(
        title="Semantrix API",
        version="0.1.0",
        description="Incremental semantic deduplication and clustering backend.",
        lifespan=lifespan,
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app_instance.get("/health")
    def health_check() -> dict[str, str]:
        """Verify API liveness and SQLite WAL connectivity."""
        with session_factory() as session:
            journal_mode = session.execute(text("PRAGMA journal_mode;")).scalar_one()
        return {
            "status": "ok",
            "service": "semantrix-backend",
            "environment": settings.semantrix_env,
            "sqlite_journal_mode": str(journal_mode),
        }

    return app_instance


app = create_app()
