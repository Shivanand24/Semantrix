# Semantrix

> An AI-powered system that detects semantic duplicates in large text datasets and incrementally organizes them into evolving, explainable clusters.

Semantrix ingests unstructured text records chronologically, embeds them on CPU via ONNX (`fastembed`), and maintains live semantic clusters across **Qdrant** (vector similarity search) and **SQLite WAL** (authoritative cluster state, memberships, lifecycle events, and LLM audit logs). Ambiguous similarity matches (`0.32 <= cos < 0.46`) are routed to a swappable `LLMAdjudicator` (`OpenAI`, `Anthropic`, `Gemini`, or `Mock`), while localized `O(log C)` merge/split/emerging-issue checks keep clusters coherent over time.

---

## Architecture

```
+-------------------+        REST / SSE         +------------------------+
|  Next.js Dashboard| <-----------------------> |     FastAPI Backend    |
| (App Router + RQ) |                           | (app + semantrix_core) |
+-------------------+                           +-----------+------------+
                                                            |
                       +------------------------------------+------------------------------------+
                       |                                    |                                    |
                       v                                    v                                    v
           +-----------------------+            +-----------------------+            +-----------------------+
           |   SQLite (WAL Mode)   |            |   Qdrant (Docker)     |            |  Hosted LLM API       |
           |  System of Record:    |            |  Vector Search Only:  |            |  (LLMAdjudicator)     |
           |  records, clusters,   |            |  records & centroids  |            |  OpenAI / Anthropic / |
           |  events, llm_calls    |            |  (rebuildable)        |            |  Gemini / Mock        |
           +-----------------------+            +-----------------------+            +-----------------------+
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for full component contracts and 10× scale evolution, and [DECISIONS.md](DECISIONS.md) for all 17 ADRs.

---

## Tech Stack

| Layer | Choice | Justification |
|---|---|---|
| Backend & ML Core | Python 3.12, FastAPI, `semantrix_core` | Python-native ML/vector ecosystem decoupled cleanly from HTTP transport |
| CPU Embeddings | `fastembed` (`all-MiniLM-L6-v2`, ONNX, 384d) | 4.66× faster than `bge-small` on CPU (`38.4 rec/s`) without multi-GB PyTorch bloat |
| Vector Search | Qdrant (Docker, Cosine HNSW) | Native payload filtering and separated `records` / `centroids` collections |
| System of Record | SQLite (WAL mode) + SQLAlchemy | ACID cluster mutations, pagination/sorting, append-only `cluster_events` & `llm_calls` |
| LLM Adjudication | Swappable `httpx` REST adapters | Zero-SDK-bloat switching across OpenAI, Anthropic, Gemini, and offline Mock |
| Frontend Dashboard | Next.js 15, React Query, Tailwind, Recharts | Responsive App Router UI with SSE live replay and isolated client charts |

---

## Measured Performance & Evaluation (`eval_set_v1.json`, 300 Held-Out Pairs)

All thresholds were tuned strictly on `eval/dev_set_v1.json` (0 overlapping posts with `eval_set_v1.json`) using `softwareengineering.stackexchange.com` (`63,423` questions, `2,469` valid `LinkTypeId=3` links).

| Stage | Precision | Recall | F1 | Hard-Neg FPR | Opp-Intent FPR | Notes |
|---|---:|---:|---:|---:|---:|---|
| TF-IDF Baseline (`ngram=(1,2)`, `t=0.02`) | `0.5459` | `0.8417` | `0.6623` | `0.8778` | `0.7931` | Lexical overlap fails on hard/opposite negatives |
| Flat `fastembed` (`bge-small-en-v1.5`, `t=0.70`) | `0.6095` | `0.8583` | `0.7128` | `0.7222` | `0.5172` | `8.2 rec/s` on CPU |
| Flat `fastembed` (`all-MiniLM-L6-v2`, `t=0.44`) | `0.7120` | `0.7417` | `0.7265` | `0.4000` | `0.2759` | `38.37 rec/s` on CPU (`260.6s` for 10k records) |
| Incremental Clustering (`high=0.46`, `low=0.32`) | `0.6768` | `0.5583` | `0.6119` | `0.3444` | `0.2759` | `13.84%` ambiguous escalation across `1,467` clusters |

- **Projected LLM cost for `13.86%` ambiguous escalation (`1,386 / 10,000` records):** `~$0.07` (`gpt-4o-mini` / `gemini-2.5-flash`) or `~$0.42` (`claude-3-5-haiku-latest`).
- **Frontend Lighthouse (`http://127.0.0.1:3000`):** Performance `96/100`, Accessibility `96/100`.
- **Known failure cases documented:** See [TESTING.md](TESTING.md) (e.g., high-overlap Liskov Substitution Principle false positive `436420` vs. `448060`, and multi-hop hub closure `445494` vs. `445980`).

---

## Quick Start (Clean Clone)

### Option A — Local Development (Backend + Qdrant + Next.js)

1. **Start Qdrant via Docker Compose:**
   ```bash
   docker compose up -d qdrant
   ```
2. **Configure & run the Python backend (`uv` + Python 3.12):**
   ```bash
   cd backend
   cp .env.example .env   # Optionally set LLM_PROVIDER and your API key
   uv sync --python 3.12
   uv run pytest -v
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
3. **Configure & run the Next.js dashboard:**
   ```bash
   cd frontend
   cp .env.example .env.local
   npm install
   npm run build
   npm run start -- -H 127.0.0.1 -p 3000
   ```
4. Open `http://localhost:3000` and navigate to **Live Replay** (`/replay`) to stream records or ingest custom questions. *(To populate the 10k replay dataset from scratch, run `scripts/prepare_stackexchange.py` and `scripts/index_qdrant.py` against a Stack Exchange XML dump.)*

### Option B — Full Docker Compose (Backend + Qdrant)
```bash
docker compose up -d --build
```
Exposes FastAPI at `http://localhost:8000` (`/docs` for interactive OpenAPI) and Qdrant at `http://localhost:6333`, with persistent volumes for both SQLite (`semantrix_db`) and Qdrant (`qdrant_data`).

---

## Documentation Index

- [ARCHITECTURE.md](ARCHITECTURE.md) — System data flow, algorithm contracts, and 10× scale plan
- [DECISIONS.md](DECISIONS.md) — Architecture Decision Records (ADR-001 to ADR-017)
- [TESTING.md](TESTING.md) — Test coverage, held-out benchmark table, and failure-case analysis
- [PERFORMANCE.md](PERFORMANCE.md) — Measured throughput, token truncation, accuracy, and Lighthouse metrics
- [SECURITY.md](SECURITY.md) — API key scoping, redaction, external data boundaries, and rotation steps
- [RUNBOOK.md](RUNBOOK.md) — Deployment, restarts, Qdrant rebuild from SQLite, and secret rotation
- [AI_BUILD_LOG.md](AI_BUILD_LOG.md) — Log of AI-assisted design and debugging decisions
- [CONTRIBUTING.md](CONTRIBUTING.md) — Local dev setup, conventions, and verification commands
- [CHANGELOG.md](CHANGELOG.md) — Phase-by-phase build log
