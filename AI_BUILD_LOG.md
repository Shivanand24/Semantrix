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
