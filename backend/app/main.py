"""FastAPI entrypoint for Semantrix backend."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import threading
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from sqlalchemy import text

from app.routes import router as api_router
from semantrix_core.clustering import (
    CentroidIndex,
    ClusteringConfig,
    InMemoryCentroidIndex,
    IncrementalClusteringEngine,
    QdrantCentroidIndex,
)
from semantrix_core.config import Settings, get_settings
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.embedder import FastEmbedder
from semantrix_core.lifecycle import LifecycleConfig
from semantrix_core.llm_adjudicator import LLMAdjudicator, build_adjudicator
from semantrix_core.models import Cluster
from semantrix_core.recovery import rebuild_centroid_index_from_sqlite
from semantrix_core.vector_store import CENTROIDS_COLLECTION, QdrantVectorStore
import semantrix_core.models  # noqa: F401 - register ORM tables


def _hydrate_in_memory_centroids(session_factory, index: InMemoryCentroidIndex) -> None:
    """Restore active cluster centroids from SQLite into InMemoryCentroidIndex on startup."""
    with session_factory() as session:
        active = session.query(Cluster).filter(Cluster.status == "active").all()
        for c in active:
            if c.centroid_json:
                vec = np.array(json.loads(c.centroid_json), dtype=np.float32)
                index.upsert(c.id, vec, c.size, c.label)


def create_app(
    settings_override: Settings | None = None,
    embedder_override: Any | None = None,
    centroid_index_override: CentroidIndex | None = None,
    adjudicator_override: LLMAdjudicator | None = None,
    replay_items_override: list[tuple[dict, np.ndarray | None]] | None = None,
) -> FastAPI:
    """Construct and configure the FastAPI application with dependency overrides for testing."""
    settings = settings_override or get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        Base.metadata.create_all(bind=engine)
        embedder = embedder_override or FastEmbedder()

        vector_store: QdrantVectorStore | None = None
        if centroid_index_override is not None:
            centroid_index: CentroidIndex = centroid_index_override
        elif settings.centroid_backend.lower() == "qdrant":
            try:
                vector_store = QdrantVectorStore(url=settings.qdrant_url)
                centroid_index = QdrantCentroidIndex(vector_store, vector_size=embedder.dimension)
                if vector_store.count(CENTROIDS_COLLECTION) == 0:
                    rebuild_centroid_index_from_sqlite(session_factory, centroid_index)
            except Exception:
                # Graceful local fallback if Qdrant container is offline during local dev
                centroid_index = InMemoryCentroidIndex()
                _hydrate_in_memory_centroids(session_factory, centroid_index)
        else:
            centroid_index = InMemoryCentroidIndex()
            _hydrate_in_memory_centroids(session_factory, centroid_index)

        if adjudicator_override is not None:
            adjudicator: LLMAdjudicator | None = adjudicator_override
        else:
            api_key = settings.resolved_llm_api_key()
            if settings.llm_provider.lower() == "mock" or not api_key:
                adjudicator = build_adjudicator("mock")
            else:
                adjudicator = build_adjudicator(
                    provider=settings.llm_provider,
                    api_key=api_key,
                    model_name=settings.llm_model or None,
                    base_url=settings.llm_base_url,
                    timeout_sec=settings.llm_timeout_sec,
                    max_retries=settings.llm_max_retries,
                )

        clusterer = IncrementalClusteringEngine(
            session_factory=session_factory,
            centroid_index=centroid_index,
            config=ClusteringConfig(high_threshold=0.46, low_threshold=0.32, update_mode="running_mean"),
            adjudicator=adjudicator,
            lifecycle_config=LifecycleConfig(),
            vector_store=vector_store,
        )

        def _reset_centroid_index() -> None:
            if isinstance(centroid_index, InMemoryCentroidIndex):
                centroid_index._id_to_row.clear()
                centroid_index._row_to_id.clear()
                centroid_index._meta.clear()
                centroid_index._size = 0
            elif isinstance(centroid_index, QdrantCentroidIndex):
                centroid_index.store.ensure_collection(
                    CENTROIDS_COLLECTION, vector_size=embedder.dimension, recreate=True
                )

        app_instance.state.settings = settings
        app_instance.state.engine = engine
        app_instance.state.session_factory = session_factory
        app_instance.state.embedder = embedder
        app_instance.state.centroid_index = centroid_index
        app_instance.state.clusterer = clusterer
        app_instance.state.ingest_lock = threading.Lock()
        app_instance.state.replay_items = replay_items_override
        app_instance.state.reset_centroid_index = _reset_centroid_index

        yield

        if hasattr(adjudicator, "close"):
            adjudicator.close()
        engine.dispose()

    app_instance = FastAPI(
        title="Semantrix API",
        version="0.2.0",
        description="Incremental semantic deduplication and explainable clustering API.",
        lifespan=lifespan,
    )

    app_instance.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app_instance.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": f"http_{exc.status_code}", "message": str(exc.detail)}},
        )

    @app_instance.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Invalid request payload or query parameters.",
                    "details": jsonable_encoder(exc.errors()),
                }
            },
        )

    @app_instance.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": {"code": "internal_error", "message": "An unexpected server error occurred."}},
        )

    app_instance.include_router(api_router)

    @app_instance.get("/health", tags=["system"])
    def health_check(request: Request) -> dict[str, str]:
        """Verify API liveness and SQLite WAL connectivity."""
        with request.app.state.session_factory() as session:
            journal_mode = session.execute(text("PRAGMA journal_mode;")).scalar_one()
        centroid_backend = type(request.app.state.centroid_index).__name__
        return {
            "status": "ok",
            "service": "semantrix-backend",
            "environment": settings.semantrix_env,
            "sqlite_journal_mode": str(journal_mode),
            "centroid_backend": centroid_backend,
        }

    return app_instance


app = create_app()
