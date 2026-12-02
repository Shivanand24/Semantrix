# Architecture Decision Records (ADRs)

---

## ADR-001: Python/FastAPI Backend + Next.js Frontend Split
- **Date:** 2026-12-02
- **Phase:** Phase 0
- **Context:** Semantrix needs an ML pipeline (CPU embeddings, incremental clustering, vector DB client, LLM adjudication) plus an interactive dashboard with live replay visualization.
- **Decision:** Separate Python/FastAPI (owning all ML, persistence, and API endpoints via `semantrix_core`) from Next.js App Router + React Query (owning UI state and presentation), communicating over REST/SSE with explicit CORS.
- **Reasons:** The embedding/clustering/vector ecosystem (`fastembed`, `qdrant-client`, `scikit-learn`, `sqlalchemy`) is Python-native; forcing ML into Node.js or building rich interactive UI in Python templates would degrade both halves.
- **Trade-offs Accepted:** Two separate dev servers, CORS configuration, and two runtime build/deploy pipelines.
- **Alternatives Rejected:** Next.js API routes calling Python scripts over subprocesses; Streamlit/Gradio single-language UI.

---

## ADR-002: Qdrant Over Chroma / pgvector for Vector Search
- **Date:** 2026-12-02
- **Phase:** Phase 0
- **Context:** Incremental clustering requires fast nearest-centroid lookups, separate record and centroid collections, and metadata filtering during similarity queries.
- **Decision:** Use self-hosted Qdrant via Docker (`qdrant/qdrant`).
- **Reasons:** Native payload filtering integrated into HNSW traversal, clean separation of named collections (`records` and `centroids`), tunable HNSW parameters (`m`, `ef_construct`), and lightweight standalone container footprint.
- **Trade-offs Accepted:** Running an additional service container alongside the backend (vs. embedded Chroma or single-DB pgvector).
- **Alternatives Rejected:** Chroma (less mature filtering/production story); pgvector (requires managing Postgres server + tuning HNSW inside Postgres when SQLite is sufficient for relational state at this scale).

---

## ADR-003: Qdrant (Vectors Only) + SQLite WAL (Authoritative System of Record)
- **Date:** 2026-12-02
- **Phase:** Phase 0
- **Context:** Semantrix tracks mutable cluster memberships (which change across many records on merge/split), sortable/paginated cluster queries, an append-only `cluster_events` log, and `llm_calls` audit logs.
- **Decision:** Keep Qdrant strictly for vector storage/ANN search (`records` and `centroids` collections with minimal ID payloads). Use SQLite via SQLAlchemy in WAL mode (`PRAGMA journal_mode=WAL;`, `busy_timeout`) as the authoritative source of truth; Qdrant collections are deterministically rebuildable from SQLite.
- **Reasons:** Updating `cluster_id` across hundreds of Qdrant payloads during merges/splits is non-atomic and awkward for pagination/joins/aggregations; relational ACID transactions prevent split-brain state and simplify disaster recovery.
- **Trade-offs Accepted:** Dual-write coordination between SQLite and Qdrant (mitigated by making SQLite authoritative and Qdrant reconstructable).
- **Alternatives Rejected:** Storing all cluster metadata, event logs, and memberships solely in Qdrant payloads.


---

## ADR-004: Primary Dataset (`softwareengineering.stackexchange.com`) + `ai.stackexchange.com` Smoke Fixture
- **Date:** 2026-12-02
- **Phase:** Phase 1
- **Context:** Running the Phase 1 pipeline on `ai.stackexchange.com` produced 12,380 questions but only 101 `LinkTypeId=3` duplicate links (74 components, 157 resolved pairs)—too sparse to carve out a held-out eval set, a separate dev tuning split, and remaining duplicates for Phase 3–5 testing.
- **Decision:** Promote `softwareengineering.stackexchange.com` (63,423 questions, 2,469 valid `LinkTypeId=3` links, 1,191 components) as the primary benchmark dataset, and keep `ai.stackexchange.com` as a fast local smoke-test fixture. Split `eval_set_v1.json` and `dev_set_v1.json` by **connected component** (disjoint components & disjoint negative pools) and cap sampled pairs per component (`max_pairs_per_component=2`) so mega-hubs (e.g. a 269-question FAQ component) do not dominate eval metrics.
- **Reasons:** Prevents transitive component leakage (`A=B=C` split across dev and held-out) and avoids evaluating 100+ pairs from a single catch-all hub topic.
- **Trade-offs Accepted:** Larger XML dump (`427 MB` uncompressed `Posts.xml`, requiring streaming `iterparse` + `elem.clear()`) and longer batch embedding time on CPU.
- **Alternatives Rejected:** Using `ai.stackexchange.com` alone (eval-starved); sampling individual pairs randomly without component isolation (transitive leakage).

---

## ADR-005: Cluster Granularity — Strict Duplicate-Equivalence (Option A)
- **Date:** 2026-12-02
- **Phase:** Phase 1
- **Context:** "Clustering" can mean strict duplicate-equivalence (literal duplicate questions) or broader topic/issue grouping. Leaving this implicit breaks threshold tuning and evaluation comparability.
- **Decision:** Lock cluster granularity to **strict duplicate-equivalence** (`same cluster == predicted duplicate`).
- **Reasons:** Keeps Phase 2 (flat embeddings), Phase 3 (incremental clustering), and Phase 4 (clustering + LLM adjudication) on one consistent, falsifiable Precision/Recall/F1 metric grounded directly in `PostLinks.xml` (`LinkTypeId=3`).
- **Trade-offs Accepted:** Most real-world Stack Exchange clusters will stay small (size 1–2), giving sparse organic merge/split/drift material. Mitigated explicitly in Phase 5 by treating **deliberate synthetic/adversarial test streams as the primary verification strategy** for merge, split, drift, and oscillation logic.
- **Alternatives Rejected:** Broad topic clustering (causes false positives against strict duplicate-pair ground truth and breaks Phase 2→3→4 comparability).

---

## ADR-006: Duplicate Chain Resolution & Code-Block Text Cleaning
- **Date:** 2026-12-02
- **Phase:** Phase 1
- **Context:** `PostLinks.xml` contains chained/star duplicate links (`A -> B -> C`) and 20 links referencing missing/deleted posts; `Posts.xml` bodies contain HTML and long code blocks that can trigger silent 256-token truncation in small CPU embedders.
- **Decision:** Resolve duplicate chains into undirected connected components via Union-Find (dropping links to non-`PostTypeId=1` / missing posts), and clean HTML with `BeautifulSoup` (`lxml`) using `code_mode="truncate_blocks"` (capping `<pre>` blocks at 240 chars) concatenated after the title.
- **Reasons:** Union-Find cleanly handles multi-hop redirect chains (`341` multi-node components in `softwareengineering.stackexchange.com`); truncating long code blocks preserves natural-language intent within tight embedding token budgets while keeping minimal code cues.
- **Trade-offs Accepted:** Transitive closure assumes `A~B` and `B~C` implies `A~C` (true for broad mega-hubs only approximately, hence capping pairs per component in eval/dev); truncating `<pre>` blocks drops long code snippets.
- **Alternatives Rejected:** Keeping raw directional links only (misses transitive equivalence); stripping all code blocks or leaving raw code untruncated.


---

## ADR-007: Embedding Library & Model (`fastembed` + `sentence-transformers/all-MiniLM-L6-v2`)
- **Date:** 2026-12-02
- **Phase:** Phase 2
- **Context:** Semantrix needs fast CPU-friendly 384d embeddings without PyTorch Docker bloat, and Stack Exchange posts exhibit `19.2%` >256 tokens and `2.9%` >512 tokens.
- **Decision:** Use `fastembed` (`0.9.1`, ONNX Runtime) with `sentence-transformers/all-MiniLM-L6-v2` (`dim=384`, `max_tokens=256`, L2-normalized), over `BAAI/bge-small-en-v1.5` (`max_tokens=512`) and PyTorch `sentence-transformers`.
- **Reasons:** Head-to-head benchmarking (`eval/phase2_results.json`) showed `all-MiniLM-L6-v2` runs **4.66x faster on CPU** (`38.2` vs `8.2` records/sec), scores higher held-out F1 (`0.7265` vs `0.7128`) and Precision (`0.7120` vs `0.6095`), and cuts hard-negative FPR nearly in half (`40.0%` vs `72.2%`). Title + opening body fits within 256 tokens for 80.8% of posts and avoids tail noise on the rest.
- **Trade-offs Accepted:** `19.2%` of long questions are truncated past 256 word-pieces (mitigated by Phase 1's 240-char code-block truncation keeping natural-language intent at the front).
- **Alternatives Rejected:** `BAAI/bge-small-en-v1.5` (4.66x slower on CPU and overly compressed cosine distribution leading to 72.2% hard-negative FPR); PyTorch `sentence-transformers` (1.5–3GB+ container overhead).

---

## ADR-008: Default Similarity Threshold (`0.44`) & Stratified `10,000`-Record Working Subset
- **Date:** 2026-12-02
- **Phase:** Phase 2
- **Context:** Full CPU embedding of 63,423 questions at `38.2 rec/s` takes ~28 minutes, and flat cosine duplicate detection needs a non-arbitrary working threshold.
- **Decision:** (1) Set the initial flat-detector default cosine threshold to `0.44` based strictly on the `eval/dev_set_v1.json` sweep (`F1=0.7970`); (2) index a stratified `10,000`-record chronological working subset (`data/processed/working_10k.jsonl`) into Qdrant that retains **100% of all duplicate-component, eval, and dev posts** plus uniformly sampled chronological background questions.
- **Reasons:** Keeps full CPU embedding + Qdrant indexing under 5 minutes and keeps vector storage lightweight for free-tier Phase 9 hosting while retaining every duplicate relationship in the dump.
- **Trade-offs Accepted:** Background density of non-duplicate distractor posts is ~1/6th of the raw 63k corpus (documented explicitly; full 63k indexing remains a simple config flag change).
- **Alternatives Rejected:** Tuning thresholds on `eval_set_v1.json` (data leakage); spending ~30 min embedding all 63,423 records synchronously on CPU before testing clustering logic.


---

## ADR-009: Centroid Update Strategy (`running_mean` + Explicit L2 Re-Normalization)
- **Date:** 2026-12-02
- **Phase:** Phase 3
- **Context:** Incremental clustering updates a cluster centroid whenever a new record is assigned. Without L2 re-normalization, the running mean of unit vectors shrinks in norm and distorts cosine comparisons; additionally, `running_mean` vs `decay_weighted` (EMA) trade off stability vs drift responsiveness.
- **Decision:** Use **`running_mean` (`(c * n + v) / (n + 1)`) followed by explicit L2 re-normalization (`l2_normalize`) after every update**.
- **Reasons:** Across the full `dev_set_v1.json` chronological sweep (`eval/phase3_results.json`), `running_mean` consistently outperformed `decay_weighted` (`alpha=0.20`) in dev F1 (`0.6820` vs `0.6476` at peak). Under strict duplicate-equivalence, a duplicate cluster represents a fixed question rather than a drifting stream, so weighting recent arrivals too heavily lets noisy phrasings pull the centroid away from earlier members.
- **Trade-offs Accepted:** Large clusters (`max=253` on broad FAQ hubs) accumulate inertia and resist drifting with new terminology; mitigated in Phase 5 via variance-based cluster splitting.
- **Alternatives Rejected:** Decay-weighted EMA (`alpha=0.20`, lower dev F1 across thresholds); unnormalized running mean (distorts cosine norms).

---

## ADR-010: Assign / Ambiguous / New-Cluster Thresholds (`high=0.46`, `low=0.32`)
- **Date:** 2026-12-02
- **Phase:** Phase 3
- **Context:** Incremental clustering routes incoming records into confident assignment (`sim >= high`), LLM adjudication (`low <= sim < high`), or new cluster (`sim < low`).
- **Decision:** Set `high_threshold = 0.46` and `low_threshold = 0.32` based strictly on `dev_set_v1.json` sweeps (`F1=0.6820`, `P=0.7629`, `R=0.6167`), conservatively spawning new clusters for ambiguous records in Phase 3 until Phase 4 wires up `LLMAdjudicator`.
- **Reasons:** `high=0.46` maximized dev F1 (`0.6820`) while keeping hard-negative FPR low (`0.2556` dev, `0.3444` held-out vs Phase 2's `0.4000`). Setting `low=0.32` keeps the ambiguous band at **`13.84%`** (`1,384` of `10,000` records), giving Phase 4 a cost-bounded escalation budget (under 15% of traffic) to recover the recall gap (`0.5583` → Phase 4 target) without blowing LLM spend.
- **Trade-offs Accepted:** Clustering-only held-out Recall (`0.5583`) is lower than Phase 2's flat detector (`0.7417`) because ambiguous records spawn conservatively prior to Phase 4 LLM adjudication and multi-record hubs shift centroids slightly.
- **Alternatives Rejected:** Assigning ambiguous records blindly without LLM review (spikes false positives on hard negatives); widening `low` below `0.30` (escalates too much of the stream to LLM).


---

## ADR-011: Multi-Provider `LLMAdjudicator` Interface & Explicit 3-Way Transitions
- **Date:** 2026-12-02
- **Phase:** Phase 4
- **Context:** Ambiguous records (`0.32 <= sim < 0.46`) need an LLM decision without locking Semantrix to a single LLM vendor or bloating the Docker image with multiple heavy SDKs, and `related-but-distinct` must have a deterministic state transition.
- **Decision:** Define a `LLMAdjudicator` `Protocol` in `backend/semantrix_core/llm_adjudicator.py` backed by lightweight `httpx` REST adapters for **OpenAI** (`gpt-4o-mini` / custom `LLM_BASE_URL`), **Anthropic** (`claude-3-5-haiku-latest`), **Google Gemini** (`gemini-2.5-flash` via `x-goog-api-key` header), and **MockLLMAdjudicator** for offline/CI runs. Map all three outputs explicitly in `IncrementalClusteringEngine`: `duplicate` → assign to `target_cluster_id`; `new-topic` → spawn new cluster; `related-but-distinct` → spawn new cluster under ADR-005 strict duplicate-equivalence (`related_distinct_policy="new_cluster"`) while recording `related_to_cluster_id` in `cluster_events.evidence_json`.
- **Reasons:** Using `httpx` avoids multi-SDK dependency bloat in Phase 9 containers while preserving uniform retry/backoff, in-process caching, key redaction, and USD cost tracking across all providers.
- **Trade-offs Accepted:** Maintaining thin REST payload adapters instead of vendor SDK helpers (mitigated by `httpx.MockTransport` unit tests verifying headers, JSON parsing, and usage extraction for all three providers).
- **Alternatives Rejected:** Hardcoding a single vendor SDK; leaving `related-but-distinct` as an implicit fallthrough.

---

## ADR-012: Ambiguous Band Boundaries (`[0.32, 0.46)`) & Failure Degradation Policy
- **Date:** 2026-12-02
- **Phase:** Phase 4
- **Context:** Calling an LLM on every record is slow and expensive; transient `429`/`5xx`/timeouts must not crash ingestion or silently drop records.
- **Decision:** Keep the Phase 3 dev-calibrated ambiguous band (`[0.32, 0.46)`), escalating **`13.86%`** (`1,386 / 10,000`) of records in the working stream (`22` held-out eval target arrivals), and handle exhausted retries or malformed JSON by returning `status="fallback_on_error"` and spawning a conservative singleton cluster (`llm_fallback_new`).
- **Reasons:** Keeps full 10,000-record LLM adjudication under ~\$0.07 (`gpt-4o-mini`/`gemini-2.5-flash`) or ~\$0.42 (`claude-3-5-haiku-latest`), and guarantees zero lost records or pipeline crashes during upstream outages.
- **Trade-offs Accepted:** Temporary singleton fragmentation during an upstream LLM outage (recoverable later via Phase 5 merge logic).
- **Alternatives Rejected:** Widening the band below `0.32` (high cost); raising unhandled exceptions on LLM failure.


---

## ADR-013: Localized Merge/Split Thresholds, Anti-Oscillation Hysteresis, and Confidence Formula
- **Date:** 2026-12-02
- **Phase:** Phase 5
- **Context:** Clusters need to merge when centroids converge, split when internal variance grows too wide, track an explainable confidence score, and avoid merge↔split oscillation without scanning `O(C²)` cluster pairs per arrival.
- **Decision:**
  - **Localized execution:** Trigger lifecycle checks only on the cluster `C` touched by an incoming assignment (`O(log C)` neighbor lookup via `centroid_index`, never `O(C²)`).
  - **Merge:** Merge `C` with its nearest neighbor if `centroid_similarity >= 0.72` (and they are not split-siblings).
  - **Split + Hysteresis:** Bisect via furthest-pair spherical 2-means when `size >= 4` and (`mean_cosine_distance > 0.34` or `min_member_similarity < 0.50`), **only committing** if the resulting child centroids have similarity `<= 0.62` (`merge_threshold - 0.10` hysteresis margin), plus a split-sibling anti-remerge guard.
  - **Confidence Formula:** `confidence = 0.6 * mean_intra_cluster_cosine_similarity + 0.4 * direct_or_llm_agreement_rate` (singletons start at `1.0`).
- **Reasons:** The `0.10` hysteresis band plus sibling check makes immediate split→merge oscillation mathematically impossible, while transactional SQLite record reassignment + explicit invariant check guarantees zero orphaned records.
- **Trade-offs Accepted:** Under strict duplicate-equivalence (ADR-005), organic splits are rare (`0` splits vs `1` merge in a 1,000-record replay), so adversarial synthetic tests (`tests/test_phase5_lifecycle.py`) serve as the primary lifecycle verification suite.
- **Alternatives Rejected:** All-pairs `O(C²)` periodic merge sweeps; opaque ML-based confidence models.

---

## ADR-014: Emerging-Issue Detection Heuristic (`>= 5` Records in `120` Minutes)
- **Date:** 2026-12-02
- **Phase:** Phase 5
- **Context:** Rapid bursts of near-duplicate issues (e.g., a new outage or breaking release) are high-value operational signals, but simple total cluster size conflates old evergreen FAQs with sudden spikes.
- **Decision:** Flag a cluster once (`emerging_issue_flagged` in `cluster_events`) when a sliding two-pointer window over member timestamps detects **`>= 5` arrivals within `120` minutes** (`source_created_at` during replay or `ingested_at` in real time).
- **Reasons:** Simple, deterministic, zero-state overhead beyond existing `records` timestamps, and avoids false alarms on large historical clusters whose arrivals span days or months.
- **Trade-offs Accepted:** Fixed count/window rather than adaptive seasonal traffic baselines (known v1 simplification; easy to swap for z-score burst detection later).
- **Alternatives Rejected:** Total-size-only alerting (triggers on evergreen FAQ hubs); rolling time-series store per cluster.


---

## ADR-015: API Layer Design — Pagination, Error Envelopes, Sync-vs-Async, and SSE Replay
- **Date:** 2026-12-02
- **Phase:** Phase 6
- **Context:** The FastAPI service must expose SQLite queries, CPU-bound ONNX embeddings, I/O-bound Qdrant/LLM calls, and a live dataset replay stream without blocking the asyncio event loop or corrupting state under concurrent requests.
- **Decision:**
  - **Pagination & Queries:** Use offset/page-size pagination (`page`, `page_size` capped at `100`, returning `total` + `has_next`) backed by SQLite so the dashboard can jump to pages and sort by `size`, `confidence`, `updated_at`, or `created_at`.
  - **Error Envelopes:** Return consistent JSON envelopes (`{"error": {"code", "message", "details?"}}`) across `404` (`HTTPException`), `422` (`RequestValidationError` serialized via `jsonable_encoder`), and `500` (sanitized, no tracebacks/secrets).
  - **Sync vs. Async + Locking:** Read endpoints (`/clusters`, `/clusters/{id}`, `/records/{id}`, `/events`, `/stats`, `/health`) are plain sync `def` routes (FastAPI runs them in AnyIO's threadpool automatically). Write/AI endpoints (`POST /records/ingest`, `POST /clusters/{id}/summarize`, `GET /replay/stream`) are `async def` and offload CPU embedding (`fastembed`) + SQLite/Qdrant ingestion via `asyncio.to_thread(...)` serialized by `threading.Lock` (`ingest_lock`).
  - **Replay Transport:** Server-Sent Events (`GET /api/v1/replay/stream`, capped at `500` items/request) with `request.is_disconnected()` abort handling.
- **Reasons:** Keeps event loop responsive for health/UI reads during heavy ingestion, prevents centroid race conditions under concurrent writes, and avoids WebSocket complexity for one-way server-to-client replay streaming.
- **Trade-offs Accepted:** Offset pagination slows down at very deep pages (`>100k` rows — fine at current cluster scale); rate-limiting middleware is deferred (capped `page_size`/`limit` bounds resource use for v1).
- **Alternatives Rejected:** Running `fastembed` directly inside `async def` (freezes event loop); WebSockets or client polling for replay; cursor-only pagination.


---

## ADR-016: Frontend State Management (`React Query`) & SSE Live Replay Architecture
- **Date:** 2026-12-02
- **Phase:** Phase 7
- **Context:** The Next.js App Router dashboard needs responsive server-data fetching, explicit loading/error states, Recharts visualizations, and a real-time replay view without over-engineering client state.
- **Decision:** Use **TanStack React Query** for all server state paired with local React `useState` for UI filters/selections, isolate **Recharts** inside `"use client"` components (`AnalyticsCharts.tsx`), and consume `/api/v1/replay/stream` via native **`EventSource`** (SSE).
- **Reasons:** React Query handles caching, retries, loading/error states, and invalidation after mutations (`summarize`, `ingest`, `reset`) cleanly without Redux/Zustand boilerplate; SSE pushes live replay updates cleanly without polling lag or WebSocket state overhead.
- **Trade-offs Accepted:** Client-side rendering for interactive views (mitigated by fast Next.js static shell prerendering and explicit loading skeletons).
- **Alternatives Rejected:** Redux Toolkit / Zustand for server data; polling `/clusters` every 200ms during replay; SSR-only pages that fail completely if the backend is cold/unreachable.


---

## ADR-017: Container Packaging & Persistent Hosting Strategy
- **Date:** 2026-12-02
- **Phase:** Phase 9
- **Context:** Semantrix needs reproducible container packaging (`backend/Dockerfile` + `docker-compose.yml`), data persistence across redeploys for both SQLite and Qdrant, and a clear public hosting architecture compatible with Vercel.
- **Decision:** Package `backend` on `python:3.12-slim` with `uv` and ONNX `fastembed` (no PyTorch), mount persistent Docker named volumes for `semantrix_db`, `qdrant_data`, and `fastembed_cache`, auto-hydrate empty `semantrix_centroids` from SQLite on startup, and document a persistent VM + Caddy/Cloudflare TLS + Vercel frontend topology in `RUNBOOK.md`.
- **Reasons:** Keeps the backend image lean while ensuring both authoritative SQLite state and Qdrant vectors survive `docker compose down && docker compose up -d`; auto-hydration + `scripts/rebuild_qdrant.py` provide zero-data-loss Qdrant recovery; TLS termination avoids Vercel HTTPS mixed-content blocks on SSE streams.
- **Trade-offs Accepted:** Manual deploy/compose workflow in v1 instead of automated GitHub Actions CD (listed in Phase 10 extensions); hosting requires a persistent volume (`>= 1 GB` RAM VM or Qdrant Cloud) rather than 512 MB ephemeral free tiers.
- **Alternatives Rejected:** Ephemeral-disk PaaS free tiers (wipe SQLite/Qdrant on sleep); baking `.env` secrets or PyTorch into the Docker image.
