# Security Policy & Secrets Handling — Semantrix

## 1. Secret Storage & Loading
- **Local Development:** All hosted LLM API keys live exclusively in `backend/.env` (loaded at runtime by `pydantic-settings` in `backend/semantrix_core/config.py`).
  - `.gitignore` explicitly excludes `.env` and `.env.*` (while keeping `!.env.example` as a template with blank values).
  - Never hardcode keys in source code, `docker-compose.yml`, SQLite records, or committed test fixtures.
- **Production Deployment (Phase 9):** Keys must be injected via the hosting platform's secret manager / environment variable store, never baked into Docker images or committed config files.
- **In-Process Redaction:**
  - `Settings` marks `llm_api_key`, `openai_api_key`, `anthropic_api_key`, and `gemini_api_key` with `repr=False` so exception tracebacks or settings dumps do not print keys.
  - `BaseHTTPAdjudicator._sanitize_error()` explicitly scrubs the active API key (`***REDACTED***`) before storing `error_message` or logging failures.
  - `GeminiAdjudicator` passes the API key via the `x-goog-api-key` HTTP header rather than URL query parameters (`?key=...`), preventing accidental key leakage in HTTP access logs or proxy traces.

## 2. Minimum-Privilege Key Scoping
Create dedicated, project-scoped API keys rather than organization/account-admin keys:
- **OpenAI:** Create a **Project-scoped** API key restricted to `Model capabilities -> Write` (`chat.completions` only) with a hard monthly spend limit.
- **Anthropic:** Create a **Workspace-scoped** API key for Semantrix only, with a monthly spend cap configured in the Anthropic Console.
- **Google Gemini (AI Studio / Google Cloud):** Create a key restricted solely to the **Generative Language API** (`generativelanguage.googleapis.com`).

## 3. Data Leaving the Machine
When `LLM_PROVIDER` is set to a hosted provider (`openai`, `anthropic`, or `gemini`):
- **Sent externally:** Only records falling in the ambiguous similarity band (`0.32 <= top_sim < 0.46`, ~`13.86%` of incoming records) plus the top-k candidate clusters' representative question excerpts (or explicit cluster summarization requests) are sent to the configured provider.
- **Never sent externally:** Confident non-ambiguous records (`sim >= 0.46` or `sim < 0.32`), raw SQLite database files, or API credentials.
- When `LLM_PROVIDER=mock`, **zero** data leaves the machine.

## 4. Incident Response: Revoke & Rotate Steps
If an API key is ever exposed (e.g., via logs, screenshots, or an accidental commit):
1. **Revoke immediately** in the corresponding provider console:
   - **OpenAI:** Platform Dashboard → *API Keys* → *Revoke* key.
   - **Anthropic:** Console → *API Keys* → *Delete/Revoke* key.
   - **Google Gemini:** Google AI Studio / Cloud Console → *APIs & Services → Credentials* → *Delete* or *Regenerate* key.
2. **Generate a new scoped key** with spend limits enabled.
3. **Update local `.env` and production secret manager**, then restart the FastAPI backend.
4. **Purge git history** (`git filter-repo` or BFG) if a key ever reached a commit, and re-run a secret scan before pushing.
