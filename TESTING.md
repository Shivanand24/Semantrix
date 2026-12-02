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

### Not Yet Tested
- Embedding throughput, clustering assignment, LLM adjudication, and API concurrency stress tests (Phases 2–6).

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
| *Pending Phase 2* | — | `eval/eval_set_v1.json` | — | — | — | — | Baseline & embedding sweeps run in Phase 2 |
