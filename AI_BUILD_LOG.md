# AI Build Log

---

## Entry 001 — Project Plan & Architecture Review
- **Date:** 2026-12-02 (Phase 0)
- **Asked / Explored:** Reviewed initial Semantrix project plan for architectural gaps, hardware fit (Windows, 16GB RAM, no GPU), evaluation methodology, and Phase 9 deployability.
- **Suggested & Modified:** Added SQLite (WAL mode) alongside Qdrant as the authoritative system of record; chose `fastembed` (ONNX) over `sentence-transformers` (PyTorch) to avoid Docker image/RAM bloat on free/low-memory tiers; required an explicit Phase 1 cluster granularity ADR; specified L2 centroid re-normalization, medoid/top-k text lookup for LLM calls, localized `O(log C)` merge/split checks, `asyncio.to_thread` offloading for CPU embeddings, SSE for live replay, and HTTPS/TLS termination before Vercel integration.
- **Learned / Why:** Vector databases alone handle ANN search well but make transactional multi-record cluster mutations and append-only audit logs brittle; catching deployment RAM and evaluation-metric mismatches before writing code prevents expensive Phase 6–9 rewrites.

## Entry 002 — Phase 0 Environment & Repo Scaffold
- **Date:** 2026-12-02 (Phase 0)
- **Asked / Explored:** Bootstrapped the workspace structure (`/backend`, `/frontend`, `/data`, `/eval`), `docker-compose.yml`, `.gitignore`, and checked local Windows tooling (`uv`, Python 3.12, Node v22, Docker).
- **Suggested & Modified:** Used `uv` with Python 3.12.15 (bypassing broken WindowsApps `python.exe` store stubs) and separated `semantrix_core` as an importable package inside `backend/` from day one.
- **Learned / Why:** Isolating `semantrix_core` early avoids refactoring CLI evaluation scripts when wrapping the pipeline in FastAPI routes in Phase 6.


## Entry 003 — Switching Primary Dataset After Inspecting `ai.stackexchange.com` Sparsity
- **Date:** 2026-12-02 (Phase 1)
- **Asked / Explored:** Tested the streaming XML parser on `ai.stackexchange.com` (`37.1 MB` `.7z`) first to validate memory and duplicate counts before committing to a larger site.
- **Suggested & Modified:** `ai.stackexchange.com` yielded 12,380 questions but only 101 `LinkTypeId=3` duplicate links (74 components, 157 resolved pairs)—insufficient for separate held-out eval, dev validation, and working splits. Promoted `softwareengineering.stackexchange.com` (63,423 questions, 2,469 valid duplicate links, 1,191 components) as primary and kept `ai.stackexchange.com` as a fast smoke-test fixture.
- **Learned / Why:** Always inspect ground-truth label density on the real dump before building eval sets; relying on a small site would have starved Phase 2 threshold sweeps and Phase 3–4 clustering evaluation.

## Entry 004 — Fixing Mega-Hub Skew & Transitive Leakage in Component Splitting
- **Date:** 2026-12-02 (Phase 1)
- **Asked / Explored:** Diagnosed why `resolved_duplicate_pairs` hit 42,434 from only 2,469 links and why an initial pair-target split overshot 120 eval positives to 232.
- **Suggested & Modified:** Found a 269-question catch-all hub component (`"Comments are a code smell"`, 36,046 pairs alone) plus multiple 17–33-question hubs. Implemented `split_components_disjoint` with `max_pairs_per_component=2` and verified `0` overlapping post IDs between `eval/eval_set_v1.json` and `eval/dev_set_v1.json`.
- **Learned / Why:** Union-Find transitive closure turns star-shaped Stack Exchange duplicate hubs into quadratic pair counts; capping pairs per component while isolating components across splits prevents both mega-hub skew and transitive data leakage.


## Entry 005 — Fixing `fastembed` Tokenizer Padding Skew & Fair TF-IDF Baseline Tuning
- **Date:** 2026-12-02 (Phase 2)
- **Asked / Explored:** First benchmark run reported `p50=512 / >256=100%` for `bge-small` and `TF-IDF dev best thresh=0.10 (F1=0.4923)`.
- **Suggested & Modified:** Discovered `fastembed`'s internal tokenizer had truncation & padding pre-enabled, inflating all sequence lengths to max length; cloned the tokenizer via `Tokenizer.from_str()` with `no_truncation()` + `no_padding()` to get true token lengths (`p50=145`, `p95=434`, `19.2% > 256`). Also extended the threshold sweep grid down to `0.02` so TF-IDF wasn't penalized as a strawman (raising TF-IDF held-out F1 from `0.3820` to `0.6623`, while exposing its `87.8%` hard-negative FPR).
- **Learned / Why:** Always sanity-check baseline tuning ranges and tokenizer instrumentation—unfair grids and padded tokenizer lengths distort comparisons in opposite directions.

## Entry 006 — Model Selection & Stratified 10k Working Set
- **Date:** 2026-12-02 (Phase 2)
- **Asked / Explored:** Compared `BAAI/bge-small-en-v1.5` vs `sentence-transformers/all-MiniLM-L6-v2` on CPU speed and `dev_set_v1.json`, and extrapolated full 63k embedding cost (~28–128 minutes depending on model).
- **Suggested & Modified:** Selected `all-MiniLM-L6-v2` (`38.2 rec/s`, `0.7265` held-out F1, `40.0%` hard-neg FPR vs `bge-small`'s `8.2 rec/s`, `0.7128` F1, `72.2%` hard-neg FPR) and indexed a stratified 10,000-record chronological subset retaining 100% of duplicate-component and eval/dev questions.
- **Learned / Why:** Longer context (`512` vs `256`) didn't beat `MiniLM` here because `bge-small`'s compressed cosine space inflated hard-negative false positives, while `MiniLM` gave 4.66x higher throughput and cleaner separation.


## Entry 007 — Optimizing `InMemoryCentroidIndex` (~50× Speedup for Threshold Sweeps)
- **Date:** 2026-12-02 (Phase 3)
- **Asked / Explored:** First `run_phase3_eval.py` sweep took >180s across 10 configs because `InMemoryCentroidIndex.search()` called `np.vstack()` on every incoming record.
- **Suggested & Modified:** Replaced per-query `np.vstack` with a dynamically growing contiguous float32 numpy matrix and `np.argpartition` top-k selection, cutting a full 10,000-record chronological sweep from ~18s down to `0.76s` while keeping exact cosine equivalence to Qdrant.
- **Learned / Why:** Even at 10k records, per-request tensor allocation inside tight loops dominates compute; keeping fast in-memory exact indexes behind the `CentroidIndex` protocol allows rapid grid search without altering production Qdrant behavior.

## Entry 008 — Analyzing Phase 3 Recall vs. Hard-Negative Trade-off Before Phase 4
- **Date:** 2026-12-02 (Phase 3)
- **Asked / Explored:** Evaluated `running_mean` vs `decay_weighted` (`alpha=0.20`) across thresholds `[0.40..0.60]` on `dev_set_v1.json` and measured `eval_set_v1.json` under Protocol (a).
- **Suggested & Modified:** Rejected `decay_weighted` (`dev F1=0.6476`) in favor of `running_mean` (`dev F1=0.6820`). Observed held-out clustering-only `hard_neg_fpr` improve from `0.4000` (Phase 2) to `0.3444`, while Recall dipped from `0.7417` to `0.5583` because `13.84%` of records fell into `[0.32, 0.46)` and spawned conservatively without LLM adjudication.
- **Learned / Why:** Centroid averaging naturally dampens false positives on hard negatives, and the conservative ambiguous band creates a clean, bounded `13.84%` escalation lane for Phase 4's `LLMAdjudicator` to recover recall.


## Entry 009 — AI-Assisted Engineering: Multi-Provider `LLMAdjudicator` & Failure Tests
- **Date:** 2026-12-02 (Phase 4 — AI assisting the build)
- **Asked / Explored:** Designed a swappable `LLMAdjudicator` interface supporting OpenAI, Anthropic, and Google Gemini without pulling three heavy vendor SDKs into the Docker image.
- **Suggested & Modified:** Built thin `httpx` REST adapters sharing retry/backoff, secret redaction, response caching, and USD cost tracking in `BaseHTTPAdjudicator`. Caught a subtle test bug in `test_engine_three_way_transitions_failure_degradation_and_summary` where `v_fail` (`[0.62, 0, 0, 0.78]`) had `0.9996` cosine similarity to the earlier `v_new` (`[0.60, 0, 0, 0.80]`), bypassing the ambiguous band until rotated to `[0.62, 0, 0, -0.78]`.
- **Learned / Why:** Keeping `httpx` as the single transport layer keeps `httpx.MockTransport` tests uniform across all three providers and keeps Phase 9 container sizes minimal.

## Entry 010 — AI as a Runtime Component: Bounded Escalation & Cost Projections
- **Date:** 2026-12-02 (Phase 4 — AI inside the running system)
- **Asked / Explored:** Measured the operational cost and degradation behavior of routing only `[0.32, 0.46)` ambiguous cases to `LLMAdjudicator` on the 10,000-record chronological stream.
- **Suggested & Modified:** Verified via `scripts/run_phase4_eval.py` that `13.86%` (`1,386 / 10,000`) of records hit the ambiguous band (`22` held-out eval target arrivals), projecting **\$0.0011** (`gpt-4o-mini` / `gemini-2.5-flash`) to **\$0.0067** (`claude-3-5-haiku-latest`) for an eval-target run and **\$0.0707–\$0.4213** for the entire 10k stream; verified 100-record SQLite failure degradation logged `44` `fallback_on_error` events with zero crashes.
- **Learned / Why:** Separating "AI assisting code authoring" from "AI as an unreliable, metered runtime dependency" forces explicit retry, fallback, cost-budgeting, and evaluation discipline.


## Entry 011 — Preventing Lifecycle Oscillation & Testing New-Cluster Merge Guard
- **Date:** 2026-12-02 (Phase 5)
- **Asked / Explored:** Built and adversarially tested localized merge, spherical 2-means split, confidence scoring, and emerging-issue detection against synthetic edge cases and a 1,000-record chronological replay.
- **Suggested & Modified:** Added two layers of oscillation protection (`child_centroid_similarity <= merge_threshold - 0.10` hysteresis plus `_are_recent_split_siblings` check). Also deliberately kept `new_cluster` spawns (especially LLM `related-but-distinct` rejections) from immediately triggering `maybe_merge_with_neighbors` on arrival so an LLM rejection isn't undone on the same request—relying on `run_lifecycle_checks` and subsequent cluster updates for convergence merges.
- **Learned / Why:** The 1,000-record real replay (`2.76s`, `0` orphaned records, `1` merge, `0` splits) confirmed ADR-005's prediction that organic splits are sparse under strict duplicate-equivalence, validating why synthetic adversarial tests are essential here.


## Entry 012 — Fixing `RequestValidationError` Serialization & Concurrency Locking in FastAPI
- **Date:** 2026-12-02 (Phase 6)
- **Asked / Explored:** Built the full FastAPI API layer (`schemas.py`, `routes.py`, `main.py`) with `asyncio.to_thread` embedding offload, `ingest_lock`, and SSE replay streaming.
- **Suggested & Modified:** Testing invalid blank titles (`title: "   "`) surfaced a `TypeError: Object of type ValueError is not JSON serializable` inside our custom `RequestValidationError` handler because Pydantic v2 puts raw `ValueError` instances inside `exc.errors()[i]["ctx"]["error"]`. Fixed by wrapping `exc.errors()` with FastAPI's `jsonable_encoder(...)`. Also verified live `uvicorn` startup against Qdrant (`QdrantCentroidIndex`) + SQLite WAL via `scripts/probe_api.py`.
- **Learned / Why:** Always test custom exception handlers on real custom-validator `422` cases—FastAPI's default handler calls `jsonable_encoder` automatically, so custom `JSONResponse` handlers must do the same.


## Entry 013 — Building the Next.js Dashboard, SSE Live Replay, and Recharts Isolation
- **Date:** 2026-12-02 (Phase 7)
- **Asked / Explored:** Built the full 4-route Next.js 15 App Router dashboard (`/`, `/clusters/[id]`, `/replay`, `/analytics`) with TanStack React Query, Tailwind CSS, and Recharts.
- **Suggested & Modified:** Isolated all Recharts components in `"use client"` (`AnalyticsCharts.tsx`) to avoid Next.js App Router SSR boundary issues, added `AbortController` timeouts + `ErrorBanner` retry UI on every query view, and wired `/replay` directly to FastAPI's SSE `/api/v1/replay/stream` via native `EventSource`. Verified production `next build` and measured headless Chrome Lighthouse (`Performance: 96`, `Accessibility: 96`).
- **Learned / Why:** Keeping benchmarks in a static typed module (`src/lib/benchmarks.ts`) alongside live SQLite `/api/v1/stats` ensures the analytics view still renders cleanly when frontend and backend are hosted separately in Phase 9.


## Entry 014 — Concrete Held-Out Failure Analysis (Phase 8)
- **Date:** 2026-12-02 (Phase 8)
- **Asked / Explored:** Inspected actual Phase 3 false positives and false negatives on `eval/eval_set_v1.json` via `scripts/inspect_failure_cases.py`.
- **Suggested & Modified:** Found two instructive failure modes: (1) high-overlap Liskov Substitution Principle questions (`436420` vs `448060`, `cos=0.7132`) bypassed the LLM directly into the same cluster because `high_threshold=0.46`; (2) Union-Find transitive closure over moderator-closed hubs (`445494` vs `445980`, `cos=0.0390`) created distant "duplicate" pairs that greedy clustering couldn't match. Documented both in `TESTING.md` and `README.md`.
- **Learned / Why:** Honest failure analysis directly explains both the limits of bi-encoder thresholds and the trade-offs of transitive closure on crowd-labeled Stack Exchange dumps.

## Entry 015 — Lean ONNX Docker Packaging & SQLite-to-Qdrant Recovery (Phase 9)
- **Date:** 2026-12-02 (Phase 9)
- **Asked / Explored:** Packaged `backend` into `backend/Dockerfile` + `docker-compose.yml` and tested persistence + Qdrant disaster recovery.
- **Suggested & Modified:** Exporting `pyproject.toml`/`uv.lock` without PyTorch produced an `809 MB` backend image (`fastembed` ONNX), added automatic startup Qdrant centroid hydration (`rebuild_centroid_index_from_sqlite`) when `semantrix_centroids` is empty, and verified `docker compose down && docker compose up -d` preserved SQLite + Qdrant state alongside `scripts/rebuild_qdrant.py`.
- **Learned / Why:** Validating persistence across container removal and running the rebuild script inside the live container turns ADR-003 from a theory into a tested operational guarantee.
