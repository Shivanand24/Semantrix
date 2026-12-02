# Architecture — Semantrix

> Living architecture document. Stubbed in Phase 0 and expanded per phase.

## 1. System Overview (Phase 0 Stub)

```
+-------------------+        REST / SSE         +------------------------+
|  Next.js Dashboard| <-----------------------> |     FastAPI Backend    |
| (App Router + RQ) |                           |  (backend/app + core)  |
+-------------------+                           +-----------+------------+
                                                            |
                       +------------------------------------+------------------------------------+
                       |                                    |                                    |
                       v                                    v                                    v
           +-----------------------+            +-----------------------+            +-----------------------+
           |   SQLite (WAL Mode)   |            |   Qdrant (Docker)     |            |  Hosted LLM API       |
           |  System of Record:    |            |  Vector Search Only:  |            |  (LLMAdjudicator)     |
           |  records, clusters,   |            |  records & centroids  |            |  Ambiguous cases &    |
           |  events, llm_calls    |            |  (rebuildable)        |            |  cluster summaries    |
           +-----------------------+            +-----------------------+            +-----------------------+
```

## 2. Data Model (Phase 1)

### Logical Record Schema (`records`)
Every Stack Exchange question (`PostTypeId="1"` only; answers `PostTypeId="2"` are discarded during streaming `iterparse`) maps to a normalized `QuestionRecord` / `Record` row:
- `id`: Stack Exchange question `Id` (string primary key, used as deterministic ID for idempotency)
- `title`: Normalized question title
- `body`: Cleaned question body (`BeautifulSoup` + `lxml` HTML stripping, `<pre>` code blocks truncated to 240 chars via `code_mode="truncate_blocks"` to avoid drowning out natural-language signal within small-model context limits)
- `clean_text`: Embedding input (`"{title}\n\n{body}"`)
- `tags`: Parsed list of question tags (`<tag1><tag2>`) used for hard-negative mining (not leaked into similarity)
- `source_created_at`: Original `CreationDate` timestamp (used for chronological replay ordering)

### Relational Tables in SQLite (WAL Mode)
- `records`: Authoritative record metadata, `clean_text`, current `cluster_id`, `assignment_method` (`centroid_direct` | `llm_adjudicated` | `new_cluster`), `similarity_score`, timestamps
- `clusters`: Live cluster state (`id`, `label`, `summary`, `size`, `confidence`, `medoid_record_id`, `centroid_json`, `status`, timestamps)
- `cluster_events`: Append-only lifecycle log (`cluster_id`, `event_type`, `reason`, `evidence_json`, `created_at`)
- `llm_calls`: Full LLM audit trail (`record_id`, `candidate_cluster_id`, `provider`, `model`, `purpose`, `decision`, `explanation`, token counts, latency, estimated USD cost)

### Ground-Truth Pair & Split Model (`eval/`)
- `PostLinks.xml` (`LinkTypeId="3"` only) is resolved via Union-Find into connected duplicate components.
- Disjoint splits (`eval_set_v1.json`, `dev_set_v1.json`, working stream) are partitioned at the **connected-component level** with per-component pair capping (`max_pairs_per_component=2`) so neither transitive chains nor mega-hub components leak across or skew splits.

## 3. Embedding & Vector Storage (Phase 2)

- **Embedding Pipeline (`backend/semantrix_core/embedder.py`):** `FastEmbedder` wraps `fastembed.TextEmbedding` (`sentence-transformers/all-MiniLM-L6-v2`, ONNX Runtime, 384d) and enforces explicit L2 unit normalization (`float32`) on every batch so cosine similarity equals dot product.
- **Token Budget:** `clean_text` (`Title + truncated Body`) has `p50=145` and `p95=434` tokens (`19.2%` exceed 256 tokens). Keeping titles and opening explanations first ensures core question intent survives within the 256-token window.
- **Qdrant Collections (`backend/semantrix_core/vector_store.py`):**
  - `semantrix_records`: 384d Cosine collection storing deterministic UUIDv5 point IDs (`uuid5(NAMESPACE_DNS, "semantrix:record:{id}")`) with minimal payloads (`record_id`, `title`, `creation_date`).
  - Local vector cache (`data/processed/embeddings_minilm_10k.npz`, gitignored) stores `(ids, vectors)` for fast Phase 3–5 chronological replay and deterministic Qdrant reconstruction.

## 4. Incremental Clustering Algorithm (Phase 3)

### Decision Path (Protocol: Strict Duplicate-Equivalence)
```
Incoming Record r (unit vector v)
  │
  ├─► Already in SQLite `records`? ──► YES ──► Return existing assignment (idempotent no-op)
  │
  ▼ NO
Query top-k (k=3) nearest centroids in Qdrant (`semantrix_centroids`)
  │
  ├─► top_sim >= 0.46 (high_threshold) ──► Assign to top-1 cluster C (`centroid_direct`)
  │                                         Update centroid: running_mean + l2_normalize
  │                                         Recompute medoid (`get_cluster_representatives`)
  │                                         Log `record_assigned` event in SQLite + upsert Qdrant
  │
  ├─► 0.32 <= top_sim < 0.46 (ambiguous) ─► Phase 3: spawn conservative cluster + log `ambiguous_flagged`
  │                                         Phase 4: route top-k medoid texts to `LLMAdjudicator`
  │
  └─► top_sim < 0.32 (low_threshold) ─────► Spawn new cluster (`new_cluster`), log `cluster_created`
```

- **Centroid-to-Text Resolution:** `IncrementalClusteringEngine.get_cluster_representatives(cluster_id, k=3)` ranks cluster members by cosine similarity to the current L2-normalized centroid (medoid first), giving Phase 4's LLM and Phase 7's UI human-readable representative texts.
- **Evaluation Protocol (Protocol a):** Chronological pairwise check on `working_10k.jsonl` — records arrive in `creation_date` order without duplicate labels exposed, and held-out pairs are evaluated by whether the later question lands in the earlier question's cluster upon arrival.

## 5. LLM Adjudication Contract (Phase 4)

- **Interface (`backend/semantrix_core/llm_adjudicator.py`):** `LLMAdjudicator` (`Protocol`) exposes:
  - `adjudicate(request: AdjudicationRequest) -> AdjudicationResult`
  - `summarize_cluster(cluster_id: str, member_texts: Sequence[str]) -> ClusterSummaryResult`
- **Adapters (`build_adjudicator`):** `OpenAIAdjudicator` (also supports custom OpenAI-compatible `LLM_BASE_URL`), `AnthropicAdjudicator`, `GeminiAdjudicator` (key passed via `x-goog-api-key` header), and `MockLLMAdjudicator`.
- **Reliability & Cost Controls:** Exponential backoff on `429`/`5xx`/timeouts (`max_retries=2`), per-process response cache keyed by `(record_id, tuple(candidate_cluster_ids))`, key redaction in sanitized errors, and graceful `fallback_on_error` degradation.
- **SQLite Audit Trail (`llm_calls`):** Every call (including fallbacks and summarizations) records `provider`, `model`, `purpose`, `decision`, `explanation`, `prompt_tokens`, `completion_tokens`, `latency_ms`, `estimated_cost_usd`, and `status`.
- **3-Way State Transitions (`IncrementalClusteringEngine`):**
  - `duplicate` → joins `target_cluster_id` (`assignment_method="llm_adjudicated"`)
  - `related-but-distinct` → spawns new cluster under strict duplicate-equivalence (`llm_related_distinct`, logging `related_to_cluster_id` in `cluster_events`)
  - `new-topic` / `fallback_on_error` → spawns new cluster (`llm_new_topic` / `llm_fallback_new`)

## 6. Cluster Lifecycle (Merge / Split / Confidence — Phase 5)

Implemented in `backend/semantrix_core/lifecycle.py` (`ClusterLifecycleManager`) and invoked locally on every touched cluster in `IncrementalClusteringEngine`:

1. **Emerging-Issue Detection:** Sliding two-pointer check flags `emerging_issue_flagged` once per cluster when `>= 5` members arrive within a `120`-minute window.
2. **Bisecting Split + Anti-Oscillation Hysteresis:** For clusters with `size >= 4` whose `mean_cosine_distance > 0.34` or `min_member_similarity < 0.50`, spherical 2-means (`bisect_vectors_2means`) proposes two child clusters. Split commits **only** if `cos(c_left, c_right) <= merge_threshold - 0.10` (`0.62`), retiring the origin (`status="split"`) and reassigning 100% of members atomically in SQLite (zero orphans).
3. **Localized `O(log C)` Merge:** Queries top-k nearest centroids in `CentroidIndex` excluding `C.id`; if `cos >= 0.72` and the pair are not split-siblings, merges the smaller into the survivor (`status="merged"`), recomputes weighted L2-normalized centroid + medoid + confidence, and updates `CentroidIndex`.
4. **Confidence Score & Audit Trail:** `confidence = 0.6 * mean_intra_sim + 0.4 * confident_assignment_rate`. Every merge, split, confidence shift (`>= 0.05`), and emerging-issue spike writes an evidence-backed row to `cluster_events`.

## 7. API Layer (Phase 6)

Implemented in `backend/app/main.py`, `backend/app/routes.py`, and `backend/app/schemas.py` with auto-generated OpenAPI docs at `/docs` and `/openapi.json`:

| Endpoint | Method / Mode | Contract Summary |
|---|---|---|
| `/health` | `GET` (sync) | Liveness, SQLite `journal_mode=wal`, active `CentroidIndex` backend |
| `/api/v1/records/ingest` | `POST` (`async` + `to_thread` + `ingest_lock`) | Validates `title`/`body`, embeds via `fastembed` off-loop, runs idempotent clustering + lifecycle checks |
| `/api/v1/clusters` | `GET` (sync) | Paginated/filterable/sortable SQLite cluster browser (`status`, `search`, `min_size`, `sort_by`) |
| `/api/v1/clusters/{cluster_id}` | `GET` (sync) | Cluster detail + member records + `cluster_events` + `llm_calls` (`404` envelope if missing) |
| `/api/v1/clusters/{cluster_id}/summarize` | `POST` (`async` + `to_thread`) | Generates & persists LLM summary/label via `LLMAdjudicator` |
| `/api/v1/records/{record_id}` | `GET` (sync) | Record assignment history, owning cluster, cluster events, and LLM audit rows |
| `/api/v1/events` | `GET` (sync) | Recent lifecycle events feed (`event_type` filter, bounded `limit`) |
| `/api/v1/stats` | `GET` (sync) | Total records, active/merged/split cluster counts, avg confidence, emerging count, LLM token/$ stats |
| `/api/v1/replay/stream` | `GET` (SSE `StreamingResponse`) | Chronological replay stream (`limit <= 500`, `delay_ms`, `reset`), emitting `record_ingested` and `replay_complete` |
| `/api/v1/replay/reset` | `POST` (sync + `ingest_lock`) | Clears SQLite tables and resets `CentroidIndex` for fresh demo replays |

## 8. Frontend & Live Replay (Phase 7)

Implemented in `frontend/src/` (Next.js 15 App Router, Tailwind CSS v4, TanStack React Query, Recharts):

- **Server State vs. Local UI State:**
  - Server state (cluster lists, cluster details, stats, lifecycle events) lives in **TanStack Query** caches (`src/lib/api.ts`) with `AbortController` timeouts (`15s`) and structured `ErrorBanner` / `LoadingCard` states on every view.
  - Local UI state (active search string, page number, status/size filters, selected member in the Evidence Viewer) stays in component `useState`.
- **Views & Transport (`pushed` vs. `polled`):**
  - `/` (`Cluster Browser`): KPI strip + paginated/searchable/sortable SQLite cluster list (fetched on demand via React Query).
  - `/clusters/[id]` (`Cluster Detail & Evidence Viewer`): Side-by-side comparison (`EvidenceViewer.tsx`) between the cluster medoid and any selected member, cosine similarity + assignment method badges, LLM adjudication explanation, lifecycle timeline, and on-demand `"Summarize with LLM"` mutation.
  - `/replay` (`Live Ingestion Demo`): Uses browser **`EventSource`** (`GET /api/v1/replay/stream`) so server events (`record_ingested`, `replay_complete`) are **pushed** over SSE in real time, plus a manual `"Test Custom Question"` form (`POST /api/v1/records/ingest`).
  - `/analytics` (`Recharts Analytics`): Isolated `"use client"` chart components (`AnalyticsCharts.tsx`) plotting held-out pipeline evaluation progression (`eval_set_v1.json`) alongside live assignment counts and lifecycle events.
  - Navbar `/health` pill polls every `30s` to reflect backend/SQLite/Qdrant status.


## 9. What Changes at 10× Scale (Phase 8)

At 10× the current dataset (~630,000+ records, ~100k+ active clusters, concurrent API writers):
1. **SQLite → PostgreSQL:** SQLite WAL handles single-node concurrency well, but multi-replica API workers require a networked relational store (`PostgreSQL`) with row-level locking and connection pooling (`asyncpg` / `psycopg3`).
2. **In-Process `threading.Lock` + Threadpool → Async Queue + Worker Pool:** Decouple `POST /records/ingest` from synchronous embedding/clustering using a job queue (Redis Streams / Celery / Dramatiq) and batch GPU/ONNX inference workers, pushing SSE updates over Redis Pub/Sub instead of a single process generator.
3. **Qdrant HNSW Tuning & Quantization:** Tune `m` (`16 → 32`) and `ef_construct` (`100 → 200`), enable scalar/binary quantization on `semantrix_records` to cut vector RAM ~4×, and maintain a separate `semantrix_centroids` collection with payload indexes on `status` and `size`.
4. **LLM Adjudication Batching & Caching:** Add a persistent Redis/DB semantic cache keyed by `(record_hash, candidate_medoid_hash)` and batch ambiguous prompts per worker tick to smooth provider `429` rate limits.
