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
