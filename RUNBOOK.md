# Operations & Deployment Runbook — Semantrix

## 1. Local & Docker Compose Startup
Start both Qdrant and the FastAPI backend with persistent named volumes (`qdrant_data`, `semantrix_db`, `fastembed_cache`):
```bash
docker compose up -d --build
```
Check container health and logs:
```bash
docker compose ps
docker compose logs -f backend
curl -s http://localhost:8000/health
```
Expected `/health` output:
`{"status":"ok","service":"semantrix-backend","environment":"production","sqlite_journal_mode":"wal","centroid_backend":"QdrantCentroidIndex"}`

Start the Next.js frontend separately:
```bash
cd frontend
npm run build
npm run start -- -H 127.0.0.1 -p 3000
```

---

## 2. Restart & Rollback
- **Graceful restart (preserves SQLite & Qdrant volumes):**
  ```bash
  docker compose restart backend
  ```
- **Recreate containers after config/env changes (without wiping volumes):**
  ```bash
  docker compose down
  docker compose up -d --build
  ```
  *Never run `docker compose down -v` in production—`-v` deletes named volumes (`qdrant_data`, `semantrix_db`).*
- **Rollback to previous git commit:**
  ```bash
  git log -n 5 --oneline
  git checkout <previous-good-commit>
  docker compose up -d --build
  ```

---

## 3. Recovering From Qdrant Data Loss
Per ADR-003, **SQLite (`semantrix_db`) is authoritative** and Qdrant is deterministically rebuildable:
1. Ensure Qdrant is running (`docker compose up -d qdrant`).
2. **Automatic centroid recovery:** Restarting `backend` (`docker compose restart backend`) checks `semantrix_centroids` point count on startup; if `0`, it automatically restores all active cluster centroids from SQLite (`rebuild_centroid_index_from_sqlite`).
3. **Manual full rebuild (centroids + optional record vectors):**
   ```bash
   docker compose exec backend python scripts/rebuild_qdrant.py
   # Or also re-embed and restore semantrix_records:
   docker compose exec backend python scripts/rebuild_qdrant.py --include-records
   ```
4. Verify `/health` reports `centroid_backend: "QdrantCentroidIndex"` and `/api/v1/stats` matches active clusters.

---

## 4. Rotating the LLM API Key
1. Generate a new project/workspace-scoped key from your provider console (OpenAI / Anthropic / Google AI Studio) and set a monthly spend cap.
2. Update `LLM_API_KEY` (or provider-specific key) in your deployment secret manager or `backend/.env`.
3. Recreate/restart the backend container so the new environment variable is picked up:
   ```bash
   docker compose up -d backend
   ```
4. Verify a call via `POST /api/v1/clusters/{id}/summarize` or `scripts/run_phase4_eval.py --provider <provider> --eval-targets-only`.
5. **Revoke the old key** in the provider console immediately after verifying the new key works.

---

## 5. Production Hosting & HTTPS Checklist (Vercel + Persistent VM)
- **Backend + Qdrant:** Host via `docker compose` on a persistent VM (`>= 1 GB` RAM recommended for FastAPI + `fastembed` ONNX + Qdrant; 512 MB free-tier containers with ephemeral disk are insufficient for persistent Qdrant + SQLite).
- **HTTPS / TLS Termination (Required for Vercel):** Vercel serves Next.js over `https://`. Terminate TLS in front of the backend VM (e.g., **Caddy** with automatic Let's Encrypt on a domain/`sslip.io` or **Cloudflare Tunnel**) so `EventSource` SSE connections to `NEXT_PUBLIC_API_URL` are not blocked as mixed content.
- **CORS:** Set `CORS_ORIGINS=https://<your-vercel-app>.vercel.app` in the backend production environment.
