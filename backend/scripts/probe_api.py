"""Live smoke probe for FastAPI uvicorn server, SQLite WAL, Qdrant centroid index, and OpenAPI docs."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import httpx


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    python_exe = root / "backend" / ".venv" / "Scripts" / "python.exe"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        env = dict(os.environ)
        env["DATABASE_URL"] = f"sqlite:///{(Path(tmp) / 'probe.db').as_posix()}"

        proc = subprocess.Popen(
            [str(python_exe), "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8001"],
            cwd=str(root),
            env=env,
        )
        try:
            resp = None
            for _ in range(40):
                try:
                    resp = httpx.get("http://127.0.0.1:8001/health", timeout=2.0)
                    if resp.status_code == 200:
                        break
                except Exception:
                    time.sleep(0.5)

            assert resp is not None and resp.status_code == 200, "Backend failed to start in time"
            stats = httpx.get("http://127.0.0.1:8001/api/v1/stats", timeout=5.0)
            docs = httpx.get("http://127.0.0.1:8001/docs", timeout=5.0)
            assert stats.status_code == 200
            assert docs.status_code == 200
            print("HEALTH:", resp.json())
            print("STATS:", stats.json())
            print("DOCS_STATUS:", docs.status_code)
        finally:
            proc.terminate()
            proc.wait(timeout=5)


if __name__ == "__main__":
    main()
