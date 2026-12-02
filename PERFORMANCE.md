# Performance & Benchmark Measurements

> Every number recorded here was measured directly on the target hardware (Windows, 16GB RAM, CPU-only, no GPU) via `backend/scripts/run_phase2_eval.py`.

## Phase 2 — Embedding Throughput, Token Lengths & Baseline Accuracy

### 1. Token Length & Silent Truncation Exposure (`2,000`-question sample from `questions.jsonl`)
Measured with unpadded/untruncated cloned `fastembed` tokenizers:
- **p50 tokens:** `145`
- **p95 tokens:** `434`
- **Max observed tokens:** `1,495`
- **Exceeding 256 tokens (`all-MiniLM-L6-v2` limit):** `19.2%`
- **Exceeding 512 tokens (`bge-small-en-v1.5` limit):** `2.9%`

### 2. CPU Embedding & Qdrant Indexing Throughput
- **`sentence-transformers/all-MiniLM-L6-v2` (ONNX via `fastembed`, 384d):**
  - 500-record benchmark: `38.2 records/sec` (`13.07s`)
  - Full 10,000-record stratified working subset (`working_10k.jsonl`): `38.37 records/sec` (`260.64s`), cached to `embeddings_minilm_10k.npz`
  - Qdrant batch upsert (`10,000` points, `batch_size=256`): `4.73s` (`~2,114 points/sec`)
- **`BAAI/bge-small-en-v1.5` (ONNX via `fastembed`, 384d):** `8.2 records/sec` (`60.66s` for 500 records)
- **TF-IDF (`ngram=(1,2)`, `min_df=2`, `max_df=0.95`):** fit on 63,423 questions in `24.59s`

### 3. Held-Out Evaluation Set (`eval/eval_set_v1.json`, 300 pairs — thresholds tuned ONLY on `eval/dev_set_v1.json`)

| Model / Method | Dev Best Threshold | Dev F1 | Held-Out Precision | Held-Out Recall | Held-Out F1 | Hard-Neg FPR | Opposite-Intent FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF Baseline (1-2gram cosine) | `0.02` | `0.6795` | `0.5459` | `0.8417` | `0.6623` | `0.8778` | `0.7931` |
| `BAAI/bge-small-en-v1.5` (fastembed ONNX) | `0.70` | `0.7533` | `0.6095` | `0.8583` | `0.7128` | `0.7222` | `0.5172` |
| `sentence-transformers/all-MiniLM-L6-v2` (fastembed ONNX) | `0.44` | `0.7970` | `0.7120` | `0.7417` | `0.7265` | `0.4000` | `0.2759` |

### Key Takeaways
1. `all-MiniLM-L6-v2` (ONNX) outperforms `bge-small-en-v1.5` on held-out F1 (`0.7265` vs `0.7128`), held-out Precision (`0.7120` vs `0.6095`), hard-negative FPR (`40.0%` vs `72.2%`), opposite-intent FPR (`27.6%` vs `51.7%`), and CPU speed (`4.66x` faster). Even though `19.2%` of posts exceed 256 tokens, titles + opening paragraphs carry the duplicate intent cleanly without the tail noise.
2. Lexical TF-IDF (`0.6623` F1) gets `87.8%` false positives on hard negatives and `79.3%` on opposite-intent pairs because same-tag/same-topic questions share keywords regardless of meaning.
3. The remaining `40.0%` hard-negative FPR and `27.6%` opposite-intent FPR for flat embeddings directly motivate Phase 3's ambiguous band and Phase 4's LLM adjudication.


---

## Phase 3 — Incremental Clustering Engine (`eval/phase3_results.json`)

Evaluated via **Protocol (a) — Chronological Pairwise Check** on the 10,000-record stratified stream (`mode=running_mean`, `high_threshold=0.46`, `low_threshold=0.32`, tuned strictly on `dev_set_v1.json`).

### 1. Held-Out Comparison (`eval/eval_set_v1.json`, 300 pairs)

| Pipeline Stage | Precision | Recall | F1 | Hard-Neg FPR | Opposite-Intent FPR | Ambiguous Escalation |
|---|---:|---:|---:|---:|---:|---:|
| Phase 2 — TF-IDF Baseline (`thresh=0.02`) | `0.5459` | `0.8417` | `0.6623` | `0.8778` | `0.7931` | `0%` |
| Phase 2 — Flat `all-MiniLM-L6-v2` (`thresh=0.44`) | `0.7120` | `0.7417` | `0.7265` | `0.4000` | `0.2759` | `0%` |
| **Phase 3 — Incremental Clustering Only (`high=0.46`, `low=0.32`)** | `0.6768` | `0.5583` | `0.6119` | **`0.3444`** | `0.2759` | **`13.84%`** (`1,384/10,000`) |

### 2. Cluster Distribution & Runtime Measurements
- **10,000-record chronological cluster distribution:** `1,467` total clusters (`822` singletons, `645` multi-member clusters, max size `253`).
- **Incremental processing speed (`InMemoryCentroidIndex`, 10k stream):** `0.759s` total (`~0.076 ms/record`). By comparison, vectorized full matrix multiplication across 10k records takes `~0.18s` in BLAS for a single static snapshot, whereas incremental assignment handles each new incoming record in sub-millisecond time without recomputing `O(N²)` batch clustering.
- **End-to-end SQLite WAL + Qdrant `semantrix_centroids` replay (500 records):** `20.18s` (`211` clusters created; `max_centroid_norm_error = 1.19e-07`; idempotency check `PASSED`).


---

## Phase 4 — LLM Adjudication (`eval/phase4_results.json`, Offline Pipeline + Cost Projection)
*Note: Offline tests (`MockLLMAdjudicator` + `httpx.MockTransport` across OpenAI/Anthropic/Gemini schemas) are verified below. Re-run `uv run --directory backend python scripts/run_phase4_eval.py --provider <openai|anthropic|gemini>` after adding a live key to `backend/.env` to record live hosted LLM accuracy and latency.*

- **Ambiguous band escalation rate (`[0.32, 0.46)` on 10k stream):** `13.86%` (`1,386 / 10,000` records; `22` held-out eval target arrivals).
- **Projected cost per full 10,000-record stream (at `~180` input / `~40` output tokens per call):**
  - OpenAI (`gpt-4o-mini`): `~$0.0707` (`~$0.0011` for eval targets only)
  - Google Gemini (`gemini-2.5-flash`): `~$0.0707` (`~$0.0011` for eval targets only)
  - Anthropic (`claude-3-5-haiku-latest`): `~$0.4213` (`~$0.0067` for eval targets only)
- **Failure degradation verification (100-record SQLite replay with `simulate_failure=True`):** `44` ambiguous records hit simulated timeout, all `44` logged `status="fallback_on_error"` in SQLite `llm_calls` and spawned conservative clusters (`llm_fallback_new`) with zero crashes or dropped records.


---

## Phase 7 — Next.js Frontend Lighthouse & Build Metrics
Measured against production `next start` (`http://127.0.0.1:3000`) with headless Chrome Lighthouse (`--only-categories=performance,accessibility`):
- **Performance:** `96 / 100` (`FCP: 0.8s`, `LCP: 0.8s`, `TBT: 60ms`, `CLS: 0.119`, `Speed Index: 0.8s`)
- **Accessibility:** `96 / 100`
- **Production Bundle Sizes (`npm run build`):**
  - `/` (`Cluster Browser`): `4.54 kB` (`120 kB` First Load JS)
  - `/replay` (`Live SSE Replay`): `4.97 kB` (`118 kB` First Load JS)
  - `/clusters/[id]` (`Detail + Evidence Viewer`): `4.06 kB` (`122 kB` First Load JS)
  - `/analytics` (`Recharts Analytics`): `136 kB` (`252 kB` First Load JS)


---

## Phase 9 — Container Footprint & Persistence Verification
- **Backend Docker Image (`seantic-clusterrproject-backend:latest`):** `809 MB` (Python 3.12-slim + `fastembed` ONNX Runtime; avoids ~1.5–3+ GB PyTorch bloat).
- **Restart & Persistence Verification (`docker compose down && docker compose up -d`):** Confirmed SQLite WAL (`semantrix_db`) and Qdrant (`qdrant_data`) survived full container removal and recreation, and `scripts/rebuild_qdrant.py` restored centroids cleanly from SQLite.
