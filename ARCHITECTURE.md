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

## 3. Embedding & Vector Storage
*To be filled in Phase 2.*

## 4. Incremental Clustering Algorithm
*To be filled in Phase 3.*

## 5. LLM Adjudication Contract
*To be filled in Phase 4.*

## 6. Cluster Lifecycle (Merge / Split / Confidence)
*To be filled in Phase 5.*

## 7. API Layer
*To be filled in Phase 6.*

## 8. Frontend & Live Replay
*To be filled in Phase 7.*
