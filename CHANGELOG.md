# Changelog

## Phase 0 — Environment & Scaffold (2026-12-02)
- Initialized Git repository, `.gitignore`, and persistent `docker-compose.yml` for Qdrant (`qdrant/qdrant:v1.12.5`).
- Scaffolded `backend/` (`semantrix_core` package + FastAPI app with explicit CORS + SQLite WAL-mode ORM models) and verified with `pytest`.
- Scaffolded `frontend/` (Next.js App Router + Tailwind + React Query) with a `/health` connectivity view and verified `npm run build`.
- Verified live Qdrant container connectivity and payload-filtered vector search.
- Created initial `README.md`, `ARCHITECTURE.md`, `DECISIONS.md` (3 ADRs), `AI_BUILD_LOG.md`, and `TESTING.md`.

## Phase 1 — Data Acquisition & Ground Truth Construction (2026-12-02)
- Built streaming Stack Exchange XML ingestion (`PostTypeId="1"`, `LinkTypeId="3"`), HTML/code-block cleaning (`truncate_blocks`), Union-Find duplicate chain resolution, and component-disjoint eval/dev splitting in `semantrix_core/ingestion.py` and `scripts/prepare_stackexchange.py`.
- Validated on `ai.stackexchange.com` (`37.1 MB`, 12,380 questions, 101 duplicate links) and demoted it to a fast smoke-test fixture after observing label sparsity.
- Downloaded and processed `softwareengineering.stackexchange.com` (`363 MB` `.7z`, 63,423 questions, 2,469 valid duplicate links across 1,191 components) into `data/processed/questions.jsonl`, frozen `eval/eval_set_v1.json` (300 pairs), and `eval/dev_set_v1.json` (300 pairs) with 0 overlapping posts across splits.
- Locked Phase 1 ADRs in `DECISIONS.md` (ADR-004 dataset selection, ADR-005 strict duplicate-equivalence granularity + Phase 5 synthetic/adversarial primary test strategy, ADR-006 duplicate chain resolution & text cleaning) and documented data model + Phase 1 stats in `ARCHITECTURE.md`, `TESTING.md`, and `AI_BUILD_LOG.md`.


## Phase 2 — Embedding Pipeline, Qdrant Indexing & Baselines (2026-12-02)
- Implemented `FastEmbedder` (`semantrix_core/embedder.py` with L2 normalization and unpadded tokenizer truncation checks), `TfidfDuplicateScorer` + metrics/sweeps (`semantrix_core/baselines.py`), and `QdrantVectorStore` (`semantrix_core/vector_store.py`).
- Benchmarked `BAAI/bge-small-en-v1.5` (`8.2 rec/s`, held-out F1 `0.7128`) vs `sentence-transformers/all-MiniLM-L6-v2` (`38.2 rec/s`, held-out F1 `0.7265`, hard-negative FPR `40.0%` vs TF-IDF's `87.8%` at F1 `0.6623`).
- Embedded and indexed the stratified 10,000-record chronological working set (`working_10k.jsonl`) into Qdrant (`semantrix_records`: `10,000` points in `4.73s`) with local `.npz` vector caching.
- Added `PERFORMANCE.md`, ADR-007 & ADR-008 in `DECISIONS.md`, Section 3 in `ARCHITECTURE.md`, Entries 005–006 in `AI_BUILD_LOG.md`, and Phase 2 results in `TESTING.md`.


## Phase 3 — Incremental Clustering Engine (2026-12-02)
- Implemented `IncrementalClusteringEngine`, `FastIncrementalClusterer`, `QdrantCentroidIndex`, contiguous `InMemoryCentroidIndex`, `update_centroid` (with mandatory L2 re-normalization), medoid/top-k `get_cluster_representatives`, and Protocol (a) chronological evaluator in `semantrix_core/clustering.py` + centroid methods in `semantrix_core/vector_store.py`.
- Added Phase 3 unit tests (`tests/test_phase3_clustering.py`) covering 50-step unit-norm invariance, SQLite idempotency, medoid ranking, deliberate topic-drift comparison (`running_mean` vs `decay_weighted`), and chronological evaluation (`11/11` tests passing).
- Tuned thresholds on `dev_set_v1.json` (`mode=running_mean`, `high=0.46`, `low=0.32`) and evaluated `eval_set_v1.json` (`P=0.6768`, `R=0.5583`, `F1=0.6119`, `hard_neg_fpr=0.3444`, `13.84%` ambiguous escalation across `1,467` clusters).
- Verified live SQLite WAL + Qdrant `semantrix_centroids` 500-record replay (`20.18s`, `max_centroid_norm_error=1.19e-07`, idempotency confirmed).
- Updated `DECISIONS.md` (ADR-009, ADR-010), `ARCHITECTURE.md` (Section 4), `PERFORMANCE.md`, `TESTING.md`, and `AI_BUILD_LOG.md` (Entries 007–008).


## Phase 4 — Swappable Multi-Provider LLM Adjudication (2026-12-02)
- Implemented swappable `LLMAdjudicator` protocol with `OpenAIAdjudicator`, `AnthropicAdjudicator`, `GeminiAdjudicator` (`x-goog-api-key` header), and `MockLLMAdjudicator` in `semantrix_core/llm_adjudicator.py` (retry/backoff, in-process cache, error key redaction, token/USD cost estimation, and cluster summarization).
- Integrated `LLMAdjudicator`, SQLite `llm_calls` audit logging, and explicit 3-way state transitions (`duplicate`, `related-but-distinct`, `new-topic` / `fallback_on_error`) into `IncrementalClusteringEngine`.
- Added multi-provider `httpx.MockTransport` and failure-degradation tests (`tests/test_phase4_llm.py`, `17/17` tests passing) and Phase 4 eval/cost estimator (`scripts/run_phase4_eval.py`, `eval/phase4_results.json`).
- Created `SECURITY.md` and updated `DECISIONS.md` (ADR-011, ADR-012), `ARCHITECTURE.md` (Section 5), `PERFORMANCE.md`, `TESTING.md`, and `AI_BUILD_LOG.md` (Entries 009–010).


## Phase 5 — Cluster Lifecycle Management (2026-12-02)
- Implemented `ClusterLifecycleManager` in `semantrix_core/lifecycle.py` with localized `O(log C)` neighbor merge (`>= 0.72`), spherical 2-means split with `0.10` anti-oscillation hysteresis + split-sibling guard, explainable confidence formula (`0.6 * mean_intra_sim + 0.4 * agreement_rate`), and sliding-window emerging-issue detection (`>= 5` records in `120` min).
- Wired lifecycle checks and Qdrant vector hydration fallback (`get_record_vectors`) into `IncrementalClusteringEngine`.
- Added adversarial & synthetic tests (`tests/test_phase5_lifecycle.py`, `21/21` tests passing) and ran a 1,000-record chronological lifecycle check (`scripts/run_phase5_lifecycle_check.py`: `2.76s`, `340` active clusters, `0` orphaned records, `1` merge, `125` confidence updates).
- Added ADR-013 & ADR-014 in `DECISIONS.md`, Section 6 in `ARCHITECTURE.md`, Entry 011 in `AI_BUILD_LOG.md`, and updated `TESTING.md`.


## Phase 6 — Backend API Layer (FastAPI) (2026-12-02)
- Added typed Pydantic schemas (`backend/app/schemas.py`), REST + SSE endpoints (`backend/app/routes.py`), and structured JSON error handlers + startup hydration (`backend/app/main.py`).
- Offloaded CPU-bound `fastembed` inference and SQLite/Qdrant ingestion via `asyncio.to_thread(...)` serialized by `threading.Lock`, keeping sync SQLite `GET` queries non-blocking and concurrent-safe.
- Implemented SSE chronological replay (`GET /api/v1/replay/stream`) with `request.is_disconnected()` handling and `POST /api/v1/replay/reset`.
- Added API, SSE, error-envelope, and concurrent ingest/read tests (`tests/test_phase6_api.py`, `24/24` tests passing) plus live `uvicorn` + Qdrant probe (`scripts/probe_api.py`).
- Added ADR-015 in `DECISIONS.md`, Section 7 in `ARCHITECTURE.md`, Entry 012 in `AI_BUILD_LOG.md`, and updated `TESTING.md`.


## Phase 7 — Next.js Dashboard (2026-12-02)
- Implemented typed API client (`frontend/src/lib/api.ts`) with `AbortController` timeouts and structured error parsing, shared `AppShell`, and `LoadingCard` / `ErrorBanner` resilience components (`QueryState.tsx`).
- Built Cluster Browser (`/`), Cluster Detail + Side-by-Side Evidence Viewer (`/clusters/[id]`, `EvidenceViewer.tsx`), Live SSE Ingestion Replay + Custom Record Ingest (`/replay`), and isolated `"use client"` Recharts Analytics (`/analytics`, `AnalyticsCharts.tsx`).
- Verified Next.js production build across all routes, live HTTP/SSE round-trip against FastAPI + Qdrant, and headless Chrome Lighthouse (`Performance: 96/100`, `Accessibility: 96/100`).
- Added ADR-016 in `DECISIONS.md`, Section 8 in `ARCHITECTURE.md`, Lighthouse metrics in `PERFORMANCE.md`, Entry 013 in `AI_BUILD_LOG.md`, and updated `TESTING.md`.


## Phase 8 — Full Evaluation & Core Documentation (2026-12-02)
- Extracted concrete held-out failure cases (`scripts/inspect_failure_cases.py`) and added root-cause Failure-Case Analysis to `TESTING.md`.
- Finalized `README.md` (architecture, stack table, measured results, clean-clone quickstart), `ARCHITECTURE.md` (Section 9: 10× scale evolution), and created `CONTRIBUTING.md`.

## Phase 9 — Container Packaging, Persistence & Runbook (2026-12-02)
- Added `backend/Dockerfile` (`809 MB` ONNX-only image), `backend/.dockerignore`, and updated `docker-compose.yml` with persistent volumes (`qdrant_data`, `semantrix_db`, `fastembed_cache`).
- Implemented `semantrix_core/recovery.py`, `scripts/rebuild_qdrant.py`, automatic empty-Qdrant centroid hydration in `app/main.py`, and `tests/test_phase9_recovery.py` (`25/25` tests passing).
- Verified `docker compose down && docker compose up -d` persistence and `scripts/rebuild_qdrant.py` execution inside the running stack, and wrote `RUNBOOK.md` + ADR-017 in `DECISIONS.md`.

## Phase 10 — CI/CD, Human-in-the-Loop Controls & Interview Prep (2026-12-02)
- Added GitHub Actions CI pipeline (`.github/workflows/ci.yml`) running `pytest -v`, automated held-out ML regression gating (`backend/scripts/check_eval_regression.py` verifying baseline `F1=0.7265 >= 0.70`, `P=0.7120 >= 0.68`, `R=0.7417 >= 0.70` and `0` eval/dev overlap), and `frontend` `npm ci && npm run build`.
- Implemented Human-in-the-Loop cluster admin controls across `semantrix_core/lifecycle.py` (`force_merge`, `force_split`), `semantrix_core/clustering.py` (`suggest_merge_candidates`, `manual_merge`, `manual_split`), FastAPI (`GET /api/v1/clusters/{id}` `suggested_merges`, `POST /api/v1/clusters/{id}/merge`, `POST /api/v1/clusters/{id}/split`), and the `/clusters/[id]` Next.js detail page.
- Verified with `tests/test_phase10_admin.py` (`26/26` backend tests passing) and `frontend` `npm run build`.
- Created `INTERVIEW_PREP.md` with finalized resume bullets and metric-grounded system-design talking points.
