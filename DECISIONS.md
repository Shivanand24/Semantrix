# Architecture Decision Records (ADRs)

---

## ADR-001: Python/FastAPI Backend + Next.js Frontend Split
- **Date:** 2026-12-02
- **Phase:** Phase 0
- **Context:** Semantrix needs an ML pipeline (CPU embeddings, incremental clustering, vector DB client, LLM adjudication) plus an interactive dashboard with live replay visualization.
- **Decision:** Separate Python/FastAPI (owning all ML, persistence, and API endpoints via `semantrix_core`) from Next.js App Router + React Query (owning UI state and presentation), communicating over REST/SSE with explicit CORS.
- **Reasons:** The embedding/clustering/vector ecosystem (`fastembed`, `qdrant-client`, `scikit-learn`, `sqlalchemy`) is Python-native; forcing ML into Node.js or building rich interactive UI in Python templates would degrade both halves.
- **Trade-offs Accepted:** Two separate dev servers, CORS configuration, and two runtime build/deploy pipelines.
- **Alternatives Rejected:** Next.js API routes calling Python scripts over subprocesses; Streamlit/Gradio single-language UI.

---

## ADR-002: Qdrant Over Chroma / pgvector for Vector Search
- **Date:** 2026-12-02
- **Phase:** Phase 0
- **Context:** Incremental clustering requires fast nearest-centroid lookups, separate record and centroid collections, and metadata filtering during similarity queries.
- **Decision:** Use self-hosted Qdrant via Docker (`qdrant/qdrant`).
- **Reasons:** Native payload filtering integrated into HNSW traversal, clean separation of named collections (`records` and `centroids`), tunable HNSW parameters (`m`, `ef_construct`), and lightweight standalone container footprint.
- **Trade-offs Accepted:** Running an additional service container alongside the backend (vs. embedded Chroma or single-DB pgvector).
- **Alternatives Rejected:** Chroma (less mature filtering/production story); pgvector (requires managing Postgres server + tuning HNSW inside Postgres when SQLite is sufficient for relational state at this scale).

---

## ADR-003: Qdrant (Vectors Only) + SQLite WAL (Authoritative System of Record)
- **Date:** 2026-12-02
- **Phase:** Phase 0
- **Context:** Semantrix tracks mutable cluster memberships (which change across many records on merge/split), sortable/paginated cluster queries, an append-only `cluster_events` log, and `llm_calls` audit logs.
- **Decision:** Keep Qdrant strictly for vector storage/ANN search (`records` and `centroids` collections with minimal ID payloads). Use SQLite via SQLAlchemy in WAL mode (`PRAGMA journal_mode=WAL;`, `busy_timeout`) as the authoritative source of truth; Qdrant collections are deterministically rebuildable from SQLite.
- **Reasons:** Updating `cluster_id` across hundreds of Qdrant payloads during merges/splits is non-atomic and awkward for pagination/joins/aggregations; relational ACID transactions prevent split-brain state and simplify disaster recovery.
- **Trade-offs Accepted:** Dual-write coordination between SQLite and Qdrant (mitigated by making SQLite authoritative and Qdrant reconstructable).
- **Alternatives Rejected:** Storing all cluster metadata, event logs, and memberships solely in Qdrant payloads.


---

## ADR-004: Primary Dataset (`softwareengineering.stackexchange.com`) + `ai.stackexchange.com` Smoke Fixture
- **Date:** 2026-12-02
- **Phase:** Phase 1
- **Context:** Running the Phase 1 pipeline on `ai.stackexchange.com` produced 12,380 questions but only 101 `LinkTypeId=3` duplicate links (74 components, 157 resolved pairs)—too sparse to carve out a held-out eval set, a separate dev tuning split, and remaining duplicates for Phase 3–5 testing.
- **Decision:** Promote `softwareengineering.stackexchange.com` (63,423 questions, 2,469 valid `LinkTypeId=3` links, 1,191 components) as the primary benchmark dataset, and keep `ai.stackexchange.com` as a fast local smoke-test fixture. Split `eval_set_v1.json` and `dev_set_v1.json` by **connected component** (disjoint components & disjoint negative pools) and cap sampled pairs per component (`max_pairs_per_component=2`) so mega-hubs (e.g. a 269-question FAQ component) do not dominate eval metrics.
- **Reasons:** Prevents transitive component leakage (`A=B=C` split across dev and held-out) and avoids evaluating 100+ pairs from a single catch-all hub topic.
- **Trade-offs Accepted:** Larger XML dump (`427 MB` uncompressed `Posts.xml`, requiring streaming `iterparse` + `elem.clear()`) and longer batch embedding time on CPU.
- **Alternatives Rejected:** Using `ai.stackexchange.com` alone (eval-starved); sampling individual pairs randomly without component isolation (transitive leakage).

---

## ADR-005: Cluster Granularity — Strict Duplicate-Equivalence (Option A)
- **Date:** 2026-12-02
- **Phase:** Phase 1
- **Context:** "Clustering" can mean strict duplicate-equivalence (literal duplicate questions) or broader topic/issue grouping. Leaving this implicit breaks threshold tuning and evaluation comparability.
- **Decision:** Lock cluster granularity to **strict duplicate-equivalence** (`same cluster == predicted duplicate`).
- **Reasons:** Keeps Phase 2 (flat embeddings), Phase 3 (incremental clustering), and Phase 4 (clustering + LLM adjudication) on one consistent, falsifiable Precision/Recall/F1 metric grounded directly in `PostLinks.xml` (`LinkTypeId=3`).
- **Trade-offs Accepted:** Most real-world Stack Exchange clusters will stay small (size 1–2), giving sparse organic merge/split/drift material. Mitigated explicitly in Phase 5 by treating **deliberate synthetic/adversarial test streams as the primary verification strategy** for merge, split, drift, and oscillation logic.
- **Alternatives Rejected:** Broad topic clustering (causes false positives against strict duplicate-pair ground truth and breaks Phase 2→3→4 comparability).

---

## ADR-006: Duplicate Chain Resolution & Code-Block Text Cleaning
- **Date:** 2026-12-02
- **Phase:** Phase 1
- **Context:** `PostLinks.xml` contains chained/star duplicate links (`A -> B -> C`) and 20 links referencing missing/deleted posts; `Posts.xml` bodies contain HTML and long code blocks that can trigger silent 256-token truncation in small CPU embedders.
- **Decision:** Resolve duplicate chains into undirected connected components via Union-Find (dropping links to non-`PostTypeId=1` / missing posts), and clean HTML with `BeautifulSoup` (`lxml`) using `code_mode="truncate_blocks"` (capping `<pre>` blocks at 240 chars) concatenated after the title.
- **Reasons:** Union-Find cleanly handles multi-hop redirect chains (`341` multi-node components in `softwareengineering.stackexchange.com`); truncating long code blocks preserves natural-language intent within tight embedding token budgets while keeping minimal code cues.
- **Trade-offs Accepted:** Transitive closure assumes `A~B` and `B~C` implies `A~C` (true for broad mega-hubs only approximately, hence capping pairs per component in eval/dev); truncating `<pre>` blocks drops long code snippets.
- **Alternatives Rejected:** Keeping raw directional links only (misses transitive equivalence); stripping all code blocks or leaving raw code untruncated.
