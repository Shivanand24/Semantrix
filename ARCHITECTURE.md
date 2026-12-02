# Architecture — Semantrix

> Living architecture document. Stubbed in Phase 0 and expanded per phase.

## 1. System Overview (Phase 0 Stub)

```
+-------------------+        REST / SSE         +------------------------+
|  Next.js Dashboard| <-----------------------> |     FastAPI Backend    |
| (App Router + RQ) |                           |  (backend/app + core)  |
+-------------------+                           +-----------+------------+
                                                            |
                       +------------------------------------+------------------------------------+
                       |                                    |                                    |
                       v                                    v                                    v
           +-----------------------+            +-----------------------+            +-----------------------+
           |   SQLite (WAL Mode)   |            |   Qdrant (Docker)     |            |  Hosted LLM API       |
           |  System of Record:    |            |  Vector Search Only:  |            |  (LLMAdjudicator)     |
           |  records, clusters,   |            |  records & centroids  |            |  Ambiguous cases &    |
           |  events, llm_calls    |            |  (rebuildable)        |            |  cluster summaries    |
           +-----------------------+            +-----------------------+            +-----------------------+
```

## 2. Data Model (Phase 1)

### Logical Record Schema (`records`)
Every Stack Exchange question (`PostTypeId="1"` only; answers `PostTypeId="2"` are discarded during streaming `iterparse`) maps to a normalized `QuestionRecord` / `Record` row:
- `id`: Stack Exchange question `Id` (string primary key, used as deterministic ID for idempotency)
- `title`: Normalized question title
- `body`: Cleaned question body (`BeautifulSoup` + `lxml` HTML stripping, `<pre>` code blocks truncated to 240 chars via `code_mode="truncate_blocks"` to avoid drowning out natural-language signal within small-model context limits)
- `clean_text`: Embedding input (`"{title}\n\n{body}"`)
- `tags`: Parsed list of question tags (`<tag1><tag2>`) used for hard-negative mining (not leaked into similarity)
- `source_created_at`: Original `CreationDate` timestamp (used for chronological replay ordering)

### Relational Tables in SQLite (WAL Mode)
- `records`: Authoritative record metadata, `clean_text`, current `cluster_id`, `assignment_method` (`centroid_direct` | `llm_adjudicated` | `new_cluster`), `similarity_score`, timestamps
- `clusters`: Live cluster state (`id`, `label`, `summary`, `size`, `confidence`, `medoid_record_id`, `centroid_json`, `status`, timestamps)
- `cluster_events`: Append-only lifecycle log (`cluster_id`, `event_type`, `reason`, `evidence_json`, `created_at`)
- `llm_calls`: Full LLM audit trail (`record_id`, `candidate_cluster_id`, `provider`, `model`, `purpose`, `decision`, `explanation`, token counts, latency, estimated USD cost)

### Ground-Truth Pair & Split Model (`eval/`)
- `PostLinks.xml` (`LinkTypeId="3"` only) is resolved via Union-Find into connected duplicate components.
- Disjoint splits (`eval_set_v1.json`, `dev_set_v1.json`, working stream) are partitioned at the **connected-component level** with per-component pair capping (`max_pairs_per_component=2`) so neither transitive chains nor mega-hub components leak across or skew splits.

## 3. Embedding & Vector Storage (Phase 2)

- **Embedding Pipeline (`backend/semantrix_core/embedder.py`):** `FastEmbedder` wraps `fastembed.TextEmbedding` (`sentence-transformers/all-MiniLM-L6-v2`, ONNX Runtime, 384d) and enforces explicit L2 unit normalization (`float32`) on every batch so cosine similarity equals dot product.
- **Token Budget:** `clean_text` (`Title + truncated Body`) has `p50=145` and `p95=434` tokens (`19.2%` exceed 256 tokens). Keeping titles and opening explanations first ensures core question intent survives within the 256-token window.
- **Qdrant Collections (`backend/semantrix_core/vector_store.py`):**
  - `semantrix_records`: 384d Cosine collection storing deterministic UUIDv5 point IDs (`uuid5(NAMESPACE_DNS, "semantrix:record:{id}")`) with minimal payloads (`record_id`, `title`, `creation_date`).
  - Local vector cache (`data/processed/embeddings_minilm_10k.npz`, gitignored) stores `(ids, vectors)` for fast Phase 3–5 chronological replay and deterministic Qdrant reconstruction.

## 4. Incremental Clustering Algorithm (Phase 3)

### Decision Path (Protocol: Strict Duplicate-Equivalence)
```
Incoming Record r (unit vector v)
  │
  ├─► Already in SQLite `records`? ──► YES ──► Return existing assignment (idempotent no-op)
  │
  ▼ NO
Query top-k (k=3) nearest centroids in Qdrant (`semantrix_centroids`)
  │
  ├─► top_sim >= 0.46 (high_threshold) ──► Assign to top-1 cluster C (`centroid_direct`)
  │                                         Update centroid: running_mean + l2_normalize
  │                                         Recompute medoid (`get_cluster_representatives`)
  │                                         Log `record_assigned` event in SQLite + upsert Qdrant
  │
  ├─► 0.32 <= top_sim < 0.46 (ambiguous) ─► Phase 3: spawn conservative cluster + log `ambiguous_flagged`
  │                                         Phase 4: route top-k medoid texts to `LLMAdjudicator`
  │
  └─► top_sim < 0.32 (low_threshold) ─────► Spawn new cluster (`new_cluster`), log `cluster_created`
```

- **Centroid-to-Text Resolution:** `IncrementalClusteringEngine.get_cluster_representatives(cluster_id, k=3)` ranks cluster members by cosine similarity to the current L2-normalized centroid (medoid first), giving Phase 4's LLM and Phase 7's UI human-readable representative texts.
- **Evaluation Protocol (Protocol a):** Chronological pairwise check on `working_10k.jsonl` — records arrive in `creation_date` order without duplicate labels exposed, and held-out pairs are evaluated by whether the later question lands in the earlier question's cluster upon arrival.

## 5. LLM Adjudication Contract
*To be filled in Phase 4.*

## 6. Cluster Lifecycle (Merge / Split / Confidence)
*To be filled in Phase 5.*

## 7. API Layer
*To be filled in Phase 6.*

## 8. Frontend & Live Replay
*To be filled in Phase 7.*
