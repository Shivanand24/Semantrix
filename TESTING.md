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
- `frontend/` (`npm run build`, live HTTP/SSE integration + headless Chrome Lighthouse): Verified TypeScript/App Router production build across `/`, `/clusters/[id]`, `/replay`, `/analytics`; verified live Next.js (`:3000`) + FastAPI (`:8000`) HTTP 200s, 15-event SSE stream, and custom ingest; Lighthouse scored `Performance: 96`, `Accessibility: 96`.

### Not Yet Tested
- Live hosted LLM API run against `eval_set_v1.json` (awaiting a live provider key in `backend/.env`; offline mock/degradation run verified).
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
