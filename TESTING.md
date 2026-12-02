# Testing & Evaluation Log

## Automated Test Suites
Run backend unit & API tests:
```powershell
uv run --directory backend pytest -v
```

Run frontend production build check:
```powershell
cd frontend
npm run build
```

### Currently Tested (Phase 0 & Phase 1)
- `backend/tests/test_health_and_db.py`: FastAPI `/health` endpoint, explicit CORS header validation (`http://localhost:3000`), SQLite WAL mode (`PRAGMA journal_mode=WAL`), and ORM table creation (`clusters`, `records`, `cluster_events`, `llm_calls`).
- `backend/tests/test_ingestion.py`: HTML/code-block cleaning (`truncate_blocks` and `strip_blocks`), `PostTypeId="1"` filtering via streaming `iterparse`, `LinkTypeId="3"` Union-Find chain resolution, component-disjoint splitting, and `opposite_intent` / `short_post` flagging.

- `backend/tests/test_phase3_clustering.py`: Centroid unit-norm invariance, SQLite idempotency, medoid ranking, deliberate topic-drift comparison, and chronological eval protocol.
- `backend/tests/test_phase4_llm.py`: OpenAI, Anthropic, and Gemini `httpx.MockTransport` adapter parsing, retry/backoff recovery, API key redaction, timeout/bad-JSON graceful fallback degradation, explicit 3-way transitions, and cluster summarization.
- `backend/tests/test_phase5_lifecycle.py`: Synthetic converging merge (zero orphans), deliberate mixed-topic split (zero orphans + hysteresis), adversarial near-threshold anti-oscillation stability, confidence formula, and emerging-issue rapid-spike vs. multi-day spread tests.
- `backend/tests/test_phase6_api.py` & `backend/scripts/probe_api.py`: All FastAPI endpoints, `422` validation & `404` error envelopes, pagination/search/sorting, idempotency, SSE replay + reset, 8-request concurrent ingest/read stress test (zero lock errors/orphans), and live `uvicorn` + Qdrant probe (`/health`, `/api/v1/stats`, `/docs`).
- `backend/tests/test_phase9_recovery.py` & Docker Compose stack: SQLite-to-CentroidIndex deterministic recovery test, `809 MB` backend Docker build, `docker compose down && docker compose up -d` persistence verification across both `semantrix_db` and `qdrant_data` volumes, and live `scripts/rebuild_qdrant.py` execution inside the container.
- `backend/tests/test_phase10_admin.py` & `backend/scripts/check_eval_regression.py`: Human-in-the-loop `suggested_merges`, manual merge (with self-merge `400` validation), manual 2-means split (with singleton-split `400` validation), zero-orphan persistence (`26/26` backend tests passing), and CI eval regression gate (`P=0.712`, `R=0.7417`, `F1=0.7265`, zero cross-split leakage).
- `frontend/` (`npm run build`, live HTTP/SSE integration + headless Chrome Lighthouse): Verified TypeScript/App Router production build across `/`, `/clusters/[id]`, `/replay`, `/analytics`; verified live Next.js (`:3000`) + FastAPI (`:8000`) HTTP 200s, 15-event SSE stream, and custom ingest; Lighthouse scored `Performance: 96`, `Accessibility: 96`.

### Not Yet Tested
- Live hosted LLM API run against `eval_set_v1.json` (awaiting a live provider key in `backend/.env`; offline mock/degradation run verified).
- Public cloud VM / Vercel deployment URL check (Docker Compose packaging, persistence, and `RUNBOOK.md` verified locally; public hosting requires user cloud/Vercel credentials).
- Formal rate-limiting middleware (deferred for v1; bounded `limit`/`page_size` caps enforced instead).
- Interactive browser click-through & mobile-viewport visual inspection (browser subagent could not attach because Chrome remote debugging `DevToolsActivePort` was not enabled on host; API error/timeout UI states and responsive Tailwind classes are implemented and build-verified).

---

## Phase 1 Dataset & Ground Truth Summary (`softwareengineering.stackexchange.com`)
- **Total questions (`PostTypeId=1`):** 63,423 (stored chronologically in `data/processed/questions.jsonl`, gitignored)
- **Duplicate links (`LinkTypeId=3`):** 2,489 raw → 2,469 valid (20 dropped referencing missing/non-question posts)
- **Connected duplicate components:** 1,191 total (341 multi-node chain/hub components; largest hub: 269 questions)
- **Held-out Eval Set (`eval/eval_set_v1.json`, frozen):** 300 pairs — 120 duplicates, 90 hard negatives (`same_tag` + lexical overlap / `opposite_intent`), 90 random negatives (`30` `opposite_intent` flagged, `3` `short_post` flagged)
- **Dev Validation Set (`eval/dev_set_v1.json`, for Phase 2/3 threshold tuning):** 300 pairs — 120 duplicates, 90 hard negatives, 90 random negatives (`20` `opposite_intent` flagged, `3` `short_post` flagged)
- **Cross-split leakage check:** 0 overlapping post IDs between `eval_set_v1.json` and `dev_set_v1.json`; 5,770 duplicate pairs remain in the working pool.
- **Hand-inspected examples (`eval_set_v1.json`):**
  - Positive: `"Single statement if block - braces or no?"` ↔ `"Single statement non-braced ifs and code merges"`
  - Hard negative (`opposite_intent`, `same_tag`): `"Can I say Interface is a set of general behavior?"` ↔ `"Sequence diagram for Abstract and Derived class"`
  - Short post (`104` chars): `"Best free UML authoring tool"` ↔ `"Gem is GNU GENERAL PUBLIC LICENSE but gems that depend on it are MIT"`

---

## Held-Out Evaluation Set Results (Append-Only)

| Date | Phase / Pipeline Version | Eval Set | Precision | Recall | F1 | % LLM Escalated | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-02 | Phase 2 — TF-IDF Baseline (`ngram=(1,2)`, `thresh=0.02`) | `eval/eval_set_v1.json` | `0.5459` | `0.8417` | `0.6623` | `0%` | Tuned on `dev_set_v1.json`; `hard_neg_fpr=0.8778`, `opp_fpr=0.7931` |
| 2026-12-02 | Phase 2 — Flat `fastembed` (`bge-small-en-v1.5`, `thresh=0.70`) | `eval/eval_set_v1.json` | `0.6095` | `0.8583` | `0.7128` | `0%` | Tuned on `dev_set_v1.json`; `hard_neg_fpr=0.7222`, `opp_fpr=0.5172` |
| 2026-12-02 | Phase 2 — Flat `fastembed` (`all-MiniLM-L6-v2`, `thresh=0.44`) | `eval/eval_set_v1.json` | `0.7120` | `0.7417` | `0.7265` | `0%` | **Selected baseline**; `hard_neg_fpr=0.4000`, `opp_fpr=0.2759`, `38.2 rec/s` |
| 2026-12-02 | Phase 3 — Incremental Clustering Only (`running_mean`, `high=0.46`, `low=0.32`) | `eval/eval_set_v1.json` | `0.6768` | `0.5583` | `0.6119` | `13.84%` (pending Phase 4) | Protocol (a) chronological; `hard_neg_fpr=0.3444`, `1,467` clusters |
| 2026-12-02 | Phase 4 — Pipeline + `MockLLMAdjudicator` (`thresh=0.39` wiring check) | `eval/eval_set_v1.json` | `0.6733` | `0.5667` | `0.6154` | `13.86%` (`22` eval targets) | Offline pipeline/cost/degradation check; live hosted LLM run pending API key in `.env` |


---

## Phase 8 — Failure-Case Analysis (`backend/scripts/inspect_failure_cases.py`)

Running the Phase 3 incremental clustering configuration (`high=0.46`, `low=0.32`, `running_mean`) over `eval/eval_set_v1.json` produced **31** hard-negative false positives and **53** duplicate false negatives. Inspecting the worst actual failures reveals two concrete failure modes:

### 1. High-Confidence Hard-Negative False Positive (`436420` vs. `448060`)
- **Post A (`436420`):** *"What are the examples of breaking Liskov Substitution Principle?"*
- **Post B (`448060`):** *"In 'Liskov Substitution Principle', are 'Preconditions can't be strengthened in a subtype' & 'Postconditions can't be weakened in a subtype' the same?"*
- **Measured scores:** Pairwise cosine = `0.7132`, incoming centroid similarity = `0.7683` (`>= 0.46` `high_threshold`).
- **Why it broke:** Both posts share a rare technical phrase (*"Liskov Substitution Principle"*), saturating bi-encoder cosine similarity well above `0.46`, even though Post A asks for concrete violations and Post B asks a formal design-by-contract equivalence question. Because `0.7683 >= 0.46`, it bypassed `LLMAdjudicator` completely.
- **What to change next:** Add a lightweight cross-encoder reranker (or raise `high_threshold` to `~0.68` while adding a cheaper binary NLI gate) before direct assignment so high-overlap pairs still get intent-level verification.

### 2. Transitive Hub & Greedy Assignment False Negative (`445494` vs. `445980`)
- **Post A (`445494`):** *"Using Final table and triggers to generate a appointment schedule or generate it on the fly?"*
- **Post B (`445980`):** *"Options for C# machine to machine communication"*
- **Measured scores:** Pairwise cosine = `0.0390`, yet `445980` was assigned (`0.6561`) to another size-13 cluster at arrival.
- **Why it broke:** Two interacting issues: (1) Union-Find transitive closure over `PostLinks.xml` links distant questions that were closed into a shared Stack Exchange mega-hub (`multi_node_chain_components=341`), creating positive ground-truth pairs whose titles share zero semantic overlap (`cos=0.0390`); and (2) broad clusters (`size=13..126`) act as gravity wells in greedy single-pass clustering.
- **What to change next:** Restrict ground-truth duplicate chains to direct 1-hop `LinkTypeId=3` pairs (excluding multi-hop hub closures) and run periodic dispersion checks / stricter `split_max_mean_distance` on clusters exceeding size `15`.
