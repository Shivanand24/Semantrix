"""Phase 9 recovery CLI: rebuild Qdrant centroid (and optionally record) collections from SQLite."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.config import get_settings
from semantrix_core.db import create_db_engine, create_session_factory
from semantrix_core.embedder import FastEmbedder
from semantrix_core.recovery import rebuild_qdrant_from_sqlite
from semantrix_core.vector_store import QdrantVectorStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild Qdrant collections from authoritative SQLite database.")
    parser.add_argument("--include-records", action="store_true", help="Also re-embed and restore semantrix_records")
    parser.add_argument("--vector-size", type=int, default=384)
    args = parser.parse_args()

    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    sf = create_session_factory(engine)
    store = QdrantVectorStore(url=settings.qdrant_url)
    embedder = FastEmbedder() if args.include_records else None

    result = rebuild_qdrant_from_sqlite(
        session_factory=sf,
        vector_store=store,
        vector_size=args.vector_size,
        include_records=args.include_records,
        embedder=embedder,
    )
    engine.dispose()
    print(f"Rebuild complete: {result}")


if __name__ == "__main__":
    main()
