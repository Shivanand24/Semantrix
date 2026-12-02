# Contributing to Semantrix

## Local Setup
1. Ensure **Python 3.12**, **`uv`**, **Node.js 20+**, and **Docker** are installed.
2. Start Qdrant: `docker compose up -d qdrant`.
3. Install backend dependencies: `uv sync --directory backend --python 3.12`.
4. Install frontend dependencies: `cd frontend && npm install`.
5. Copy `backend/.env.example` to `backend/.env` and `frontend/.env.example` to `frontend/.env.local`. Never commit `.env` files.

## Branch & Commit Conventions
- Work off `main` using short-lived feature branches (`feat/<topic>`, `fix/<topic>`, `docs/<topic>`).
- Record non-trivial architectural trade-offs in `DECISIONS.md` and AI-assisted iterations in `AI_BUILD_LOG.md`.
- Never tune thresholds or models directly on `eval/eval_set_v1.json` — use `eval/dev_set_v1.json`.

## Running Verification Checks
- **Backend tests:**
  ```bash
  uv run --directory backend pytest -v
  ```
- **Frontend typecheck & production build:**
  ```bash
  cd frontend && npm run build
  ```
- **Secret check before pushing:**
  ```bash
  git diff --cached
  ```
  Verify no `.env` files, API keys, or raw `data/` dumps are staged.
