# Semantrix — Final Resume Bullet & Interview Talking Points

*(Generated strictly from observed measurements in `PERFORMANCE.md`, `TESTING.md`, `DECISIONS.md`, and `AI_BUILD_LOG.md`.)*

---

## Final Resume Bullet

> Built **Semantrix**, an incremental semantic deduplication and clustering engine (**Python, FastAPI, ONNX `fastembed`, Qdrant, SQLite WAL, Next.js**) that embeds and organizes streaming text into evolving clusters with localized `O(log C)` merge/split lifecycle management and swappable multi-provider LLM adjudication (`OpenAI`, `Anthropic`, `Gemini`); evaluated on a component-disjoint, human-labeled Stack Exchange dataset (`63,423` questions; `300` held-out pairs), achieving **`71.2%` precision / `74.2%` recall (`0.727` F1)** on flat embeddings vs. **`54.6%` precision (`0.662` F1)** for a tuned TF-IDF baseline while cutting hard-negative false positives from **`87.8%` to `34.4%`** via incremental clustering and escalating only **`13.8%`** of records to LLM review.

*(Compact single-sentence ATS variant:)*
> Engineered **Semantrix**, a real-time semantic duplicate clustering platform (**FastAPI, `fastembed` ONNX, Qdrant, SQLite WAL, Next.js**) with localized `O(log C)` merge/split lifecycle management and swappable LLM adjudication; benchmarked on `63.4k` Stack Exchange questions (`300` held-out pairs), beating TF-IDF (`0.727` vs. `0.662` F1), cutting hard-negative false positives from `87.8%` to `34.4%`, and routing only `13.8%` of records to LLMs (`~$0.07` per 10k records).

---

## Interview Talking Points (Backed by Real Decisions & Numbers)

### 1. Data & Ground Truth (`ADR-004`, `ADR-005`, `ADR-006`)
- **Why switch from `ai.stackexchange.com` to `softwareengineering.stackexchange.com`?**
  `ai.stackexchange.com` only had `101` `LinkTypeId=3` duplicate links (`74` components) across `12,380` questions—too sparse for separate held-out eval and dev tuning splits. `softwareengineering.stackexchange.com` gave `63,423` questions and `2,469` valid duplicate links across `1,191` components.
- **Why split by connected component with a 2-pair cap?**
  Union-Find transitive closure turned a single catch-all FAQ hub (`"Comments are a code smell"`) into `36,046` pairs out of `42,434` total. Splitting by connected component prevented transitive `A=B=C` leakage (`0` overlapping post IDs between `dev_set_v1.json` and `eval_set_v1.json`), and capping at `2` pairs per component prevented mega-hubs from skewing eval.
- **Why lock `all-MiniLM-L6-v2` (256 tokens) over `bge-small-en-v1.5` (512 tokens)?**
  Even though `19.2%` of posts exceed `256` tokens, head-to-head benchmarking on `dev_set_v1.json` showed `all-MiniLM-L6-v2` ran **4.66× faster on CPU** (`38.2` vs. `8.2` records/sec), achieved higher held-out F1 (`0.7265` vs. `0.7128`), cut hard-negative FPR nearly in half (`40.0%` vs. `72.2%`), and avoided multi-GB PyTorch container bloat (`809 MB` Docker image).

### 2. Incremental Clustering & Lifecycle (`ADR-009`, `ADR-010`, `ADR-013`, `ADR-014`)
- **Why `running_mean` over `decay_weighted` + why L2 re-normalize?**
  Under strict duplicate-equivalence (`ADR-005`), a cluster represents a fixed question rather than a drifting news topic, so `running_mean` beat `decay_weighted` (`0.6820` vs. `0.6476` dev F1). Because averaging unit vectors shrinks vector norm, every centroid update explicitly calls `l2_normalize` (`max_centroid_norm_error = 1.19e-07` verified across 500 live SQLite+Qdrant updates).
- **How do you prevent merge↔split oscillation and `O(C²)` scans?**
  Lifecycle checks run **locally on the touched cluster** (`O(log C)` neighbor lookup in Qdrant, `2.76s` for 1,000 records with `0` orphans). Splits only commit when child centroids satisfy `cos <= merge_threshold - 0.10` (`0.62`), backed by a split-sibling anti-remerge guard.

### 3. LLM Adjudication, Cost & Security (`ADR-011`, `ADR-012`, `SECURITY.md`)
- **Why `LLMAdjudicator` via thin `httpx` adapters and only on `[0.32, 0.46)`?**
  Only `13.86%` (`1,386 / 10,000`) of records hit the ambiguous band (`~$0.07` for 10k records on `gpt-4o-mini`/`gemini-2.5-flash`). Swappable `httpx` adapters support OpenAI, Anthropic, Gemini (`x-goog-api-key` header, never URL query params), and Mock with retry/backoff, secret redaction, and `fallback_on_error` degradation so upstream outages never drop records.

### 4. Architecture, API & Operations (`ADR-003`, `ADR-015`, `ADR-017`)
- **Why SQLite WAL + Qdrant instead of Qdrant alone?**
  Cluster merges/splits mutate `cluster_id` across many records and require sorted/paginated queries and append-only audit trails (`cluster_events`, `llm_calls`). SQLite (WAL mode + `busy_timeout=30000`) is the ACID system of record; Qdrant stays vector-only and deterministically rebuildable (`scripts/rebuild_qdrant.py`, tested across `docker compose down && docker compose up -d`).
- **Sync vs. Async in FastAPI?**
  CPU-bound `fastembed` inference runs inside `asyncio.to_thread(...)` serialized under a write lock (`ingest_lock`) so the event loop never blocks health checks, SQLite `GET` queries, or SSE `/api/v1/replay/stream` during concurrent load.

### 5. Honest Failure Case (`TESTING.md`)
- High-overlap technical phrasing (`436420` vs. `448060`, both mentioning *"Liskov Substitution Principle"*, `cos=0.7132`) bypassed the `0.46` ceiling directly into the same cluster despite asking different questions—motivating a future cross-encoder/NLI gate before direct assignment.
