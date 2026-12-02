# Semantrix — Project Plan
> An AI-powered system that detects semantic duplicates in large text datasets and incrementally organizes them into evolving, explainable clusters.

## Overview
Semantrix ingests unstructured text records (in this plan: Stack Exchange questions, which come with human-labeled duplicate links so you get real ground truth for free), embeds them, and instead of a one-shot batch clustering run, maintains a live set of clusters that updates as new records arrive — assigning to an existing cluster, spawning a new one, or routing ambiguous cases to an LLM for adjudication. Clusters track their own confidence, merge, split, and log evidence for every decision, all exposed through a FastAPI backend and a Next.js dashboard.

**Purpose:** Resume/portfolio — job hunting broadly across software engineering and AI/ML roles, no specific company target
**Target:** None specific — general SWE / AI-ML roles
**Timeline:** No deadline, solo, high work capacity — plan is deep, not lean
**Platform & hardware:** Windows, 16GB RAM, no GPU — not a constraint, since embeddings are small-model/CPU-friendly and the LLM is hosted, not local
**Stack:** Python, FastAPI, fastembed (ONNX CPU embeddings — see note below), Qdrant (vector DB, via Docker — vectors only), SQLite via SQLAlchemy (metadata, cluster state, event logs, LLM audit logs — source of truth for everything that isn't a vector), a hosted LLM API behind a swappable interface (OpenAI/Anthropic/etc.), Next.js + React (dashboard), Docker, pytest

**Decisions made on your behalf (flagged, overrule any of them):**
- **Backend split:** Python/FastAPI owns the ML pipeline (embeddings, clustering, LLM adjudication, lifecycle) since that ecosystem (fastembed/sentence-transformers, scikit-learn, Qdrant client) is Python-native. Next.js is the dashboard, talking to FastAPI over REST. This is the standard pattern for ML-backed products with a JS frontend, and it's a stronger resume signal than forcing everything into one language.
- **Vector DB, narrowly scoped:** Qdrant, as you requested — self-hosted via Docker, used strictly for vector storage and nearest-neighbor search (records and centroids collections, minimal payload). Qdrant is not a relational store: cluster assignments mutate across many records on every merge/split, cluster queries need sorting/pagination by size/confidence/last-updated, and the lifecycle event log is append-only — none of that fits Qdrant's model well, and forcing it there would be non-atomic and awkward. **SQLite (via SQLAlchemy) is added as the system of record for records metadata, cluster state, the lifecycle event log, and LLM call logs.** This split (vectors in Qdrant, everything else relational) is itself a strong "why this DB" ADR to write.
- **SQLite is authoritative; Qdrant is rebuildable.** Because cluster state now lives in two places (centroid vectors in Qdrant, cluster metadata/assignments in SQLite), a partial failure mid-merge/split could desync them. Rule: SQLite plus the stored/re-computable embeddings are the source of truth, and Qdrant's vector collections must be deterministically reconstructable from SQLite if they're ever lost or corrupted. This also directly answers the Qdrant-recovery question Phase 9's runbook needs to cover. **SQLite must run in WAL mode (`PRAGMA journal_mode=WAL;`) with a generous `busy_timeout`** — the default journal mode will throw `database is locked` under the concurrent reads/writes a live replay generates; set this up in Phase 0, not when it first fails.
- **Embedding library — fastembed over sentence-transformers:** `sentence-transformers` pulls in full PyTorch, which bloats the Docker image (1.5–3GB+) and runtime RAM (500–800MB+) — a real problem for free-tier deployment in Phase 9 and worth deciding now, not discovering later. `fastembed` (Qdrant's own ONNX-based CPU embedding library) gives comparable small-model quality with a much smaller footprint and faster CPU inference. Evaluate both briefly in Phase 0/2, but default to `fastembed` unless you find a concrete reason not to.
- **LLM integration:** built behind a small interface (`LLMAdjudicator` or similar) so the hosted provider is swappable and a local model could be bolted on later as an extension — not required now, since you don't want local-model constraints.
- **Dataset:** Stack Exchange data dump (a mid-sized site like `softwareengineering.stackexchange.com` or `ai.stackexchange.com` — a few hundred MB, manageable on your hardware). `PostLinks.xml` contains `LinkTypeId=3` entries, which are human-marked duplicate question pairs. This is the single most important decision in this plan: it gives you real ground truth, so your precision/recall numbers are real, not self-graded.
- **Cluster granularity — decide this explicitly, don't let it default:** "clustering" could mean strict duplicate-equivalence (clusters = sets of literal duplicate questions, mostly size 1-2 on Stack Exchange since ~85-90%+ of questions have no duplicate) or broader topic/issue clustering (where merge/split/drift mechanics actually have material to work with, but risks false positives against your strict duplicate-pair eval set). This plan treats it as a required decision task in Phase 1, written down before any clustering code exists, because it changes what "correct" means for every eval run after it.
- **Dashboard stack:** Next.js (App Router) + Tailwind for styling + Recharts for analytics charts. No heavier state library (Redux/Zustand) needed at this scale — React Query (TanStack Query) for server state is enough and is itself a good resume line.

---

## Project File Structure

By the end of the project, the repo should contain:

- `README.md` — front door: what it is, architecture diagram, stack table, setup, screenshots, performance numbers
- `ARCHITECTURE.md` — data flow narrative, why each technology, trade-offs, what changes at 10x scale
- `DECISIONS.md` — Architecture Decision Records (ADRs)
- `AI_BUILD_LOG.md` — log of AI-assisted decisions during the build
- `CHANGELOG.md` — per-phase changes
- `RUNBOOK.md` — how to run, restart, roll back, recover, rotate secrets
- `TESTING.md` — what's tested, what isn't and why, how to run tests, the Evaluation Set and its results over time
- `PERFORMANCE.md` — every measurement you take, with method and numbers
- `SECURITY.md` — how the LLM API key is stored, scoped, and rotated (this project handles a secret, so this file is mandatory)
- `CONTRIBUTING.md` — local setup, branch naming, test running, code style

**What `DECISIONS.md` (ADRs) is:** a dated log of every significant technical decision — context, decision, reasons, trade-offs accepted, alternatives rejected. This is what answers "why did you choose X over Y" in an interview without you having to remember it six months later.

**What `AI_BUILD_LOG.md` is:** a dated log of every meaningful AI-assisted decision — what you asked, what was suggested, what you accepted/modified/rejected, what you learned. This is evidence of intellectual ownership over an AI-assisted build, and it doubles as your own memory of why you made a call. Short, honest entries are fine — three lines beats a paragraph nobody writes.

| File | Created | Actively maintained |
|---|---|---|
| README.md | Phase 0 (stub) | Finalized Phase 8 |
| ARCHITECTURE.md | Phase 0 (stub) | Every phase |
| DECISIONS.md | Phase 0 (header only) | Every phase, 2+ entries |
| AI_BUILD_LOG.md | Phase 0 | Every phase, 2+ entries |
| CHANGELOG.md | Phase 1 | End of every phase |
| TESTING.md | Phase 1 | Every phase with testable output |
| PERFORMANCE.md | Phase 2 | Every phase with a measurement |
| SECURITY.md | Phase 4 | Updated when a new secret is added |
| RUNBOOK.md | Phase 9 | Updated on deploy changes |
| CONTRIBUTING.md | Phase 8 | Updated as needed |

**Code organization note:** build the ML pipeline (embeddings, clustering, lifecycle logic) as an importable Python package (e.g. `backend/semantrix_core/`) with clean interfaces from Phase 2 onward, so Phase 6 wires FastAPI routes to it instead of refactoring scripts under deadline pressure. There's no deadline here, but the habit is worth building anyway.

**Doc-fatigue note:** 10 doc files across 10 phases is real overhead. Keep `DECISIONS.md` and `AI_BUILD_LOG.md` entries to 3-5 lines each — these two are non-negotiable, but they're meant to be fast, not polished. If momentum is suffering, it's fine to defer `CONTRIBUTING.md` and keep `CHANGELOG.md` entries to one line per phase; don't let documentation overhead stall actual building.

---

## Phase 0 — Foundations & Learning (1 week)

You've already worked with embeddings, vector search, clustering, vector DBs, and LLM APIs, so this phase is scoped lean and deliberately skips what you already know — it exists to close the *specific* gaps this project has that your medical QA agent didn't: incremental/online clustering (vs. one-shot), evaluation methodology for duplicate detection, and the FastAPI↔Next.js integration shape.

### Part A — Learning Map

| Technology/Concept | Why this project needs it | Learn this much | Skip this for now | Time |
|---|---|---|---|---|
| Incremental / online clustering | Core of the whole project — records arrive one at a time, clusters must update without reprocessing everything | Nearest-centroid assignment, threshold-based new-cluster creation, centroid update rules (running mean vs. weighted), why naive online clustering drifts | Full streaming-systems theory (e.g. CluStream internals), distributed clustering | 1.5 days |
| Evaluation methodology for duplicate detection | Without this, you cannot prove the system works — this is the single most interview-defensible part of the project | Precision/recall/F1 for pairwise duplicate detection, what a held-out labeled set is, how to build one from `PostLinks.xml`, baseline comparison (TF-IDF/fuzzy match) | Full IR evaluation theory (MAP, NDCG) — not needed for this shape of problem | 1 day |
| Qdrant specifics | You know vector DBs generally, but Qdrant has its own payload/filtering model | Collections, payload storage alongside vectors, filtering on payload during search, HNSW params that matter (ef_construct, m) | Qdrant Cloud, sharding, replication | 0.5 day |
| FastAPI ↔ Next.js integration shape | You know backend well, but likely not this specific pairing | CORS setup, async endpoints, how Next.js Server Components vs. client components fetch from an external API, environment config for two separate dev servers | Next.js API routes as a backend substitute (explicitly not using this — Python owns the backend) | 1 day |
| LLM-API cost/latency control | You've called LLM APIs before, but not necessarily with a cost-discipline angle | Batching ambiguous cases, caching repeated calls, tracking $ and token spend per run | Fine-tuning, prompt-caching internals | 0.5 day |
| SQLite + SQLAlchemy as system of record | Qdrant holds vectors only; cluster state, assignments, and event logs need a relational/append-only store that supports mutation, sorting, and pagination | Table design for records/clusters/events/llm_logs, basic SQLAlchemy ORM or Core usage, **WAL mode + `busy_timeout` configuration (needed before Phase 6's concurrent replay testing, not after it fails)**, why this sits alongside Qdrant rather than replacing it | Alembic migrations, async SQLAlchemy drivers (plain sync SQLite is fine at this scale as long as WAL mode is on) | 0.5 day |
| fastembed vs. sentence-transformers | `sentence-transformers` pulls in full PyTorch — fine locally, a real liability for Docker image size and RAM on free-tier hosting later | Run both on a small sample, compare latency/RAM/quality, pick one before Phase 2 starts | Exporting your own ONNX models — use what fastembed ships | 0.5 day |

**Windows/Docker note:** set a `.wslconfig` memory cap (e.g. 6-8GB) for WSL2 so Docker, Python, Next.js, and your browser all fit comfortably inside 16GB RAM without Docker silently starving the rest of your machine.

**You're ready when:** you can explain, out loud, why online clustering can drift and name one mitigation; you can compute precision/recall by hand on 10 made-up pairs; you've made one Qdrant collection with payload filtering working locally; you've made one FastAPI endpoint callable from a Next.js page.

### Part B — Environment & Scaffold
- Repo structure: `/backend` (FastAPI, Python, with `semantrix_core/` as the importable pipeline package), `/frontend` (Next.js), `/data` (raw dumps, gitignored), `/eval` (evaluation set + scripts), root `docker-compose.yml` for Qdrant
- Python env (venv or poetry), Node env, Docker + Docker Desktop on Windows confirmed working, `.wslconfig` memory cap set
- Qdrant running locally via `docker-compose up` with a test collection created from the client
- SQLite file + SQLAlchemy models stubbed for `records`, `clusters`, `cluster_events`, `llm_calls` tables (schemas can be rough now, refined in Phase 1-3 as the actual fields become clear)
- Stub doc files created: `README.md`, `ARCHITECTURE.md` (headers only), `DECISIONS.md` (header only)
- First `AI_BUILD_LOG.md` entry written (this very planning conversation counts — log what you asked Claude, what shape you chose, and why)

### Learning Checkpoints (Phase 0)
- Can I explain why a cluster centroid computed as a pure running mean can get "pulled" by outliers, and what a decay-weighted alternative would do differently?
- Can I state, in one sentence, what precision and recall mean specifically for "is this pair a duplicate" rather than abstractly?
- Do I understand why Qdrant payload filtering matters here (e.g., filtering candidate neighbors by cluster_id before a similarity check)?
- Can I explain the request path: browser → Next.js → FastAPI → Qdrant/LLM → back, and where CORS sits in that path?

### Risks (Phase 0)
- Docker Desktop on Windows has WSL2 backend issues on some setups — verify early, not on the day you need it
- Underestimating how long real Stack Exchange XML parsing takes (multi-GB files even for a "mid-sized" site) — test on a small site first
- Treating this phase as "I know this already" and skipping it — the incremental clustering and eval pieces are genuinely new even to someone experienced with static clustering
- Scope creep into reading unrelated clustering papers instead of the specific online-clustering shape this project needs

### Documentation Tasks (Phase 0)
- [ ] `DECISIONS.md` — ADR: Python/FastAPI backend + Next.js frontend split (why, not just "I prefer it")
- [ ] `DECISIONS.md` — ADR: Qdrant over Chroma/pgvector, with the specific feature(s) that tipped it
- [ ] `DECISIONS.md` — ADR: Qdrant (vectors only) + SQLite (everything relational) split, with SQLite as the authoritative source and WAL mode enabled from the start
- [ ] `AI_BUILD_LOG.md` — log: the planning conversation itself — what you asked, what phases you chose, what you overrode (hosted vs. local LLM, Qdrant choice)
- [ ] `ARCHITECTURE.md` — fill in: system diagram stub (boxes only, no detail yet)

### ✅ Eval: Phase 0 is Done When
- Docker Compose brings up Qdrant and you can create a collection, insert a test vector, and query it from a Python script
- A minimal FastAPI endpoint returns data that a minimal Next.js page successfully fetches and renders, with CORS configured (not disabled wholesale)
- You can state, unprompted, the difference between precision and recall for this project's duplicate-detection task
- `AI_BUILD_LOG.md` has at least 2 entries, `DECISIONS.md` has at least 2 ADRs

### ✂️ Cut Line (Phase 0)
- **Must keep:** Qdrant running locally and reachable, one working FastAPI→Next.js round trip, clear understanding of precision/recall for this task
- **Can drop without breaking the phase:** deep-diving HNSW parameter tuning theory (default params are fine to start), exploring more than one LLM provider at this stage

---

## Phase 1 — Data Acquisition & Ground Truth Construction

**Goal:** Get a real, labeled dataset in hand before writing any ML code. This phase is what makes every later number in this project defensible.

### Tasks
- Download a Stack Exchange data dump for a mid-sized site (recommend `ai.stackexchange.com` or `softwareengineering.stackexchange.com` — large enough to be real, small enough to iterate on your hardware)
- Parse `Posts.xml` into records, filtering strictly to `PostTypeId="1"` (questions only — the dump also contains answers as `PostTypeId="2"`, which are not part of this task), using streaming `iterparse` with `elem.clear()` after each element so memory stays bounded regardless of file size
- Clean title + body text (strip HTML, decide explicitly how to handle embedded code blocks — see the token-truncation note in Phase 2, since this choice affects it)
- Parse `PostLinks.xml` for `LinkTypeId=3` (duplicate) relationships
- **Required decision before Phase 3 starts — cluster granularity:** write down, as an ADR, whether a "cluster" in this system means strict duplicate-equivalence (expect most clusters to be size 1-2, since the large majority of Stack Exchange questions have no duplicate) or broader topic/issue grouping (expect richer merge/split/drift behavior, but topically-similar-not-duplicate questions will land together). This determines what "correct" means for every evaluation run from Phase 3 onward — do not leave it implicit
- Build a labeled pair set: positive pairs (marked duplicates) and negative pairs (sampled non-duplicates, including some "hard negatives" — topically similar but not duplicate)
- Split into a held-out evaluation set (never touched during development tuning) and a working set
- Document dataset stats: record count, duplicate pair count, class balance, a few example pairs read by hand

### Evaluation Set (required — this project's core output is AI/ML-generated)
- Fixed set: at least 150–300 labeled pairs held out from the start (mix of clear duplicates, clear non-duplicates, and hard negatives), never used to tune thresholds
- Scoring method: precision, recall, F1 computed by script against this fixed set
- Rule: every embedding model change, threshold change, or clustering-logic change gets re-run against this exact set, with results appended (not overwritten) in `TESTING.md`
- At least one deliberately hard case type included: near-duplicate wording with opposite meaning ("how do I enable X" vs. "how do I disable X"), and at least one very short/low-content post

### Learning Checkpoints (Phase 1)
- Why must the held-out set be fixed before any tuning happens, rather than resampled each time?
- What's the risk of only using "easy" negative pairs (randomly sampled, topically unrelated) when evaluating a duplicate detector?

### Risks (Phase 1)
- XML dumps are inconsistently documented between Stack Exchange sites — budget time for format surprises
- Loading all of `Posts.xml` into memory at once instead of streaming it (`iterparse` + `elem.clear()`) — on a multi-GB dump this can exhaust memory on a 16GB Windows machine, especially with Docker/WSL2 also running
- Forgetting to filter `PostTypeId="1"` and accidentally including answers as if they were questions, corrupting the whole dataset silently
- Duplicate links in the dump can be one-directional or have redirects chained (A duplicate of B duplicate of C) — decide and document how you handle chains
- Class imbalance (duplicates are a small fraction of all pairs) can make a dumb baseline look artificially good — needs a sane baseline comparison, not just raw accuracy
- Body text contains code blocks and markup that naive HTML stripping can mangle — verify the embedding input is actually clean text
- Leaving cluster granularity (duplicate-equivalence vs. topic clustering) undecided and implicit, which will quietly misalign your Phase 3+ eval numbers against the ground truth

### Documentation Tasks (Phase 1)
- [ ] `DECISIONS.md` — ADR: which Stack Exchange site/dataset size chosen, and why
- [ ] `DECISIONS.md` — ADR: cluster granularity — strict duplicate-equivalence vs. topic/issue clustering — and what it implies for every later eval run
- [ ] `DECISIONS.md` — ADR: how duplicate chains and ambiguous links in the dump were resolved
- [ ] `AI_BUILD_LOG.md` — log: any AI help with XML parsing edge cases, what broke and why
- [ ] `ARCHITECTURE.md` — fill in: data model section (what a "record" is, what fields matter)
- [ ] `TESTING.md` — created: structure to log Evaluation Set runs over time
- [ ] `CHANGELOG.md` — Phase 1 complete entry

### ✅ Eval: Phase 1 is Done When
- A held-out evaluation set of 150+ labeled pairs exists as a versioned file, untouched by any tuning step
- Dataset statistics (record count, duplicate pair count, class balance) are written down with actual numbers
- A hard-negative subset exists and is explicitly flagged as such
- The cluster granularity ADR (strict duplicate-equivalence vs. topic clustering) is written and decided — specifically, not just folded into the generic "2+ ADRs" count
- `AI_BUILD_LOG.md` has 2+ new entries, `DECISIONS.md` has 2+ new ADRs (one of which is the granularity decision above)

### ✂️ Cut Line (Phase 1)
- **Must keep:** held-out labeled eval set, basic dataset stats, clean text extraction
- **Can drop without breaking the phase:** handling every edge case in duplicate chains perfectly (document the simplification instead of solving it exhaustively)

---

## Phase 2 — Embedding Pipeline & Vector Store + Baseline

**Goal:** Turn records into vectors, store them in Qdrant, and establish a real, numeric baseline before any clustering logic exists.

### Tasks
- Choose and justify an embedding library and model: default to `fastembed` (ONNX, CPU-efficient) over `sentence-transformers` (full PyTorch) per the Phase 0 evaluation, unless you found a concrete reason to prefer the latter; document the latency/RAM/quality trade-off actually measured, not assumed
- **Check your model's max sequence length before committing** — small CPU-friendly models (e.g. `all-MiniLM-L6-v2`-class models) commonly truncate silently around 256 word-pieces, and Stack Exchange questions with code blocks routinely exceed that. Either pick a model with a longer effective context (e.g. a `bge-small`-class model), or explicitly strip/summarize long code blocks before embedding, and document which you chose
- Batch-embed the working dataset, store vectors + payload (record id, text, timestamp) in Qdrant
- Build a flat nearest-neighbor duplicate detector: for a pair, cosine similarity above threshold = duplicate
- Build a TF-IDF/fuzzy-match baseline for the same task
- Run both against the Phase 1 evaluation set, log precision/recall/F1 for each
- Sweep the similarity threshold and plot/record precision vs. recall trade-off to pick a working default

### Learning Checkpoints (Phase 2)
- Why does the embedding-based approach beat (or not beat, in some cases — check your actual numbers) TF-IDF on the hard-negative subset specifically?
- What does moving the similarity threshold up do to precision vs. recall, and which one matters more for this product's use case (would you rather miss a duplicate or wrongly merge two different questions)?

### Risks (Phase 2)
- Batch embedding a few hundred thousand records can be slow on CPU — measure early, consider a smaller working subset if it's impractical
- Silent token truncation on long questions with code blocks, producing embeddings based on only the first ~256 word-pieces without you noticing — spot-check a few long records' actual truncated input
- Picking a threshold that "looks good" on a few examples instead of the actual eval set numbers
- Qdrant collection config (distance metric, vector size) mismatched with the chosen embedding model's output — this fails loudly, but catch it early anyway
- Treating the TF-IDF baseline as a strawman instead of actually tuning it fairly — a weak baseline makes your numbers meaningless

### Documentation Tasks (Phase 2)
- [ ] `DECISIONS.md` — ADR: embedding model chosen and why, with the alternatives considered
- [ ] `DECISIONS.md` — ADR: similarity threshold chosen, backed by the precision/recall sweep
- [ ] `AI_BUILD_LOG.md` — log: any AI help choosing/debugging the embedding pipeline
- [ ] `ARCHITECTURE.md` — fill in: embedding + storage section
- [ ] `PERFORMANCE.md` — created: first entries for embedding throughput and baseline accuracy numbers

### ✅ Eval: Phase 2 is Done When
- Flat embedding-based detector has a measured precision/recall/F1 on the held-out set, compared side-by-side with the TF-IDF baseline numbers
- A chosen default threshold is backed by an actual sweep, not a guess
- Qdrant holds the full working set with correct payload, and a query returns correct nearest neighbors for a spot-checked record
- `PERFORMANCE.md` has real numbers: embedding throughput (records/sec) and both models' eval metrics

### Results to Record (Phase 2)
- [ ] Embedding throughput (records/sec on your hardware) — `PERFORMANCE.md`
- [ ] Precision/recall/F1 for embedding-based flat detector vs. TF-IDF baseline — `PERFORMANCE.md` and `TESTING.md`

### ✂️ Cut Line (Phase 2)
- **Must keep:** working embedding pipeline into Qdrant, a real baseline comparison with real numbers
- **Can drop without breaking the phase:** trying more than 2 embedding models (pick one, justify it, move on)

---

## Phase 3 — Incremental Clustering Engine (Core ML Phase)

**Goal:** Replace the flat pairwise detector with a real incremental clustering system — this is the heart of the project and where "semantic deduplication" becomes "intelligent clustering."

### Tasks
- Before writing assignment logic, confirm the Phase 1 granularity ADR is actually implemented as written — the thresholds and expected cluster sizes below depend entirely on whether you're building strict duplicate-equivalence or topic clustering
- Design the assignment algorithm: for an incoming record, search nearest existing cluster centroid(s) in Qdrant; if similarity ≥ high threshold, assign; if below a low threshold, spawn a new cluster; if in between, flag as ambiguous (handled in Phase 4)
- Implement centroid update strategy (document the choice: simple running mean vs. decay-weighted mean, and why) — **and explicitly re-normalize (L2-normalize) the centroid after every update**, since a running mean of unit-normalized vectors is not itself unit-normalized, and unnormalized centroids will silently distort every subsequent cosine-similarity comparison
- Define a **centroid-to-text strategy**: a centroid is just a vector with no text, but Phase 4's LLM adjudication and Phase 7's dashboard both need representative text for a cluster. Decide and document whether you use the medoid (the actual member closest to the centroid) or the top-k nearest members, and implement it as a queryable function on a cluster
- Implement cluster metadata (size, centroid, confidence score, creation time, last-updated time) in SQLite, keyed to the corresponding Qdrant vector IDs — Qdrant stays vector-only
- Build a replay harness: feed the working dataset in timestamp order (simulating a stream) rather than embedding everything at once, to actually exercise the incremental logic, with idempotency in mind (re-feeding the same record id should not double-count or corrupt a cluster)
- **Define the eval protocol explicitly before running it:** a pairwise duplicate eval set doesn't map cleanly onto a stateful, timestamp-ordered clusterer. Pick one approach and document why — **and be aware the two are not interchangeable: they measure different things on different units, so whichever you pick becomes the metric you carry through to the Phase 8 side-by-side comparison. You cannot mix them later and call the numbers comparable.**
  - **(a) Chronological pairwise check** — keeps the same precision/recall/F1 units as Phase 2, so it stays directly comparable to the flat-detector baseline. Build cluster state chronologically through the working stream (both members of every held-out pair, positive and negative, ingested at their real original timestamps, with no duplicate labels ever exposed to the clusterer itself), then for each held-out pair check whether the later-posted question lands in the earlier one's cluster at the moment it arrives. Any threshold tuning must happen on a *separate* validation split carved out of the working set — never on the held-out set itself, or the "held-out" claim stops being true.
  - **(b) Cluster-level metrics** (B-Cubed F1, Adjusted Rand Index against held-out connected components) — a legitimate and arguably more honest way to evaluate a clustering system, but **not directly comparable to Phase 2's pairwise precision/recall/F1 numbers.** If you choose this, say so explicitly in `TESTING.md` and present it as a separate metric alongside the pairwise baseline, not a replacement for it in the same comparison table.
  - Recommended default: (a), specifically because it keeps the whole Phase 2→3→4 comparison in Phase 8 on one consistent metric, which makes for a cleaner story. Use (b) only if you have a specific reason to want cluster-level rigor and are willing to present it as an additional, separately-labeled metric.
- Re-run the Phase 1 evaluation set through the clustering pipeline using the chosen protocol and compare against Phase 2's flat-detector numbers

### Learning Checkpoints (Phase 3)
- What specifically can go wrong if centroids are updated with a plain running mean over a very large, slowly-drifting cluster versus a decay-weighted mean?
- Why does an unnormalized centroid distort cosine similarity, and why does re-normalizing after every update fix it?
- Why does feeding data in timestamp order (replay) actually matter for testing this, versus just batch-processing everything?
- Given your chosen granularity (strict duplicate vs. topic clustering), what cluster-size distribution do you actually expect, and does what you observe match that expectation or reveal the decision was wrong?
- In your own words: what does it mean for a cluster to be "unstable," and how would you detect that from the data you're already tracking?

### Risks (Phase 3)
- Threshold tuning done by eyeballing a handful of clusters instead of the eval set — repeat the Phase 2 discipline here
- Forgetting to re-normalize centroids after updates, causing a slow, hard-to-diagnose drift in similarity scores over time
- Cluster drift: a cluster's centroid wandering far from its original topic as it grows — decide a mitigation and document whether you actually observed it
- Performance: naive "search all cluster centroids" doesn't scale — decide whether that's fine at this project's data size or needs Qdrant-side optimization (payload filtering, a dedicated "centroids" collection)
- Picking strict duplicate-equivalence and discovering most clusters are size 1-2, starving Phase 5's merge/split logic of real material to work with — if this happens, it's a signal to revisit the Phase 1 granularity ADR, not a bug to code around
- Over-engineering the first version — get a working naive version before optimizing

### Documentation Tasks (Phase 3)
- [ ] `DECISIONS.md` — ADR: centroid update strategy chosen (running mean vs. decay-weighted), with reasoning
- [ ] `DECISIONS.md` — ADR: high/low threshold values for assign/ambiguous/new-cluster, backed by the eval set
- [ ] `AI_BUILD_LOG.md` — log: at least one case where the AI suggested an approach to incremental clustering you modified or rejected, and why
- [ ] `ARCHITECTURE.md` — fill in: clustering algorithm section, with a small diagram of the assign/new/ambiguous decision path
- [ ] `CHANGELOG.md` — Phase 3 complete entry

### ✅ Eval: Phase 3 is Done When
- The replay harness runs the full working dataset through incremental assignment without reprocessing from scratch each time, and re-feeding an already-ingested record does not corrupt cluster state
- The chosen eval protocol (chronological pairwise check, or cluster-level B-Cubed/ARI against connected components) is written down and consistently applied — clustering-based metrics are measured and compared explicitly against the Phase 2 flat-detector baseline using that protocol
- Centroids are confirmed to remain unit-normalized after repeated updates (spot-check this, don't assume it)
- At least one deliberate "drift" test exists — e.g., feed a cluster records that gradually shift topic and observe/document what happens
- `DECISIONS.md` has 2+ new ADRs, `AI_BUILD_LOG.md` has 2+ new entries

### Results to Record (Phase 3)
- [ ] Clustering-based precision/recall/F1 vs. Phase 2 flat-detector baseline — `PERFORMANCE.md`
- [ ] Time to process N new records incrementally vs. hypothetical full reprocessing time — `PERFORMANCE.md`

### ✂️ Cut Line (Phase 3)
- **Must keep:** working incremental assign/new-cluster logic, replay harness, eval-set comparison against Phase 2
- **Can drop without breaking the phase:** a sophisticated drift-detection algorithm (a documented, simple heuristic is enough for v1 — note it as a known limitation)

---

## Phase 4 — LLM Adjudication for Ambiguous Cases

**Goal:** Handle the middle band of similarity scores — not confidently a duplicate, not confidently new — with an LLM call that returns a decision and a reason, and track how much this actually costs.

### Tasks
- Design the `LLMAdjudicator` interface: input (the incoming record's text, plus the representative text for the candidate cluster — using the medoid/top-k strategy defined in Phase 3, since a centroid is a vector with no text of its own — and the similarity score), output (duplicate / related-but-distinct / new-topic + a short evidence-based explanation), with the hosted provider swappable behind this interface
- **Explicitly map all three LLM output classes to a cluster state transition before writing the surrounding logic — this was left implicit in earlier phases and must not stay that way:**
  - `duplicate` → assign the record to the candidate cluster
  - `new-topic` → spawn a new cluster for the record
  - `related-but-distinct` → the ambiguous one: under strict duplicate-equivalence granularity, this must spawn a new cluster (it is explicitly not a duplicate); under topic-clustering granularity, document whether it still joins the candidate cluster or spawns new — either is defensible, but it must be a written decision, not a fallthrough default
- **Check top-k nearest candidate clusters, not just the single nearest one, before calling the LLM.** If only the top-1 candidate is checked and the LLM returns `related-but-distinct`, you may be missing an actual duplicate sitting in the 2nd or 3rd nearest cluster. Pass the top-k candidates to the adjudicator (or query them sequentially) so a true match isn't missed because the nearest centroid wasn't the right one
- Pick a hosted LLM API provider, implement the call, handle rate limits and failures gracefully (retry/backoff, don't let one failed call crash the pipeline)
- Add cluster summarization: given a cluster's member texts, have the LLM produce a short label/summary (useful for the dashboard later)
- Log every LLM call: input, output, latency, token count, and estimated cost
- Re-run the Phase 1 evaluation set end-to-end (embedding → clustering → LLM adjudication where applicable) and compare precision/recall/F1 against Phase 3's numbers
- Measure and record what fraction of records actually needed an LLM call (this is a real efficiency metric worth having)

### Security Notes (required — this project now handles an API key)
- Store the LLM API key in an environment variable, loaded via `.env` locally (never committed) and via your deployment platform's secret manager in production — never hardcoded, never in a config file that gets committed
- Scope: use the minimum-privilege key type your provider offers if there's a choice (e.g., a key restricted to the specific API, not a full account key)
- What leaves your machine: only the candidate text snippets sent for adjudication/summarization — document this plainly in the dashboard/README so it's not a silent surprise
- If the key leaks: document the revoke-and-rotate steps for your specific provider in `SECURITY.md`
- `.gitignore` must exclude `.env` before the first commit that touches this phase; run a quick secret-scan (e.g. `git diff` review, or a tool like `gitleaks`) before the first public push

### Learning Checkpoints (Phase 4)
- Why route only ambiguous cases to the LLM instead of every record — what would the cost and latency look like if you didn't?
- What's a concrete failure mode of trusting the LLM's adjudication blindly, and how would you catch it (hint: compare LLM decisions against the eval set the same way you compare the clustering logic)?

### Risks (Phase 4)
- Rate limits or transient API failures mid-pipeline — must not silently drop records or crash the run
- LLM cost scaling faster than expected if the ambiguous band is too wide — tune the assign/ambiguous/new thresholds from Phase 3 if this happens, and document the trade-off
- LLM giving confident-sounding but wrong adjudications — this is exactly why the eval set re-run in this phase matters, not optional
- Leaving `related-but-distinct` as an unhandled fallthrough state instead of an explicit, granularity-dependent transition — this will silently corrupt cluster assignments in a way that's hard to trace back later
- API key exposure via logs (don't log full request/response if it contains the key in headers — it shouldn't, but double check)

### Documentation Tasks (Phase 4)
- [ ] `DECISIONS.md` — ADR: which hosted LLM provider chosen and why, with the swappable-interface design explained
- [ ] `DECISIONS.md` — ADR: how the ambiguous band's boundaries were set and whether they were retuned after seeing real LLM cost/accuracy
- [ ] `AI_BUILD_LOG.md` — log: distinguish clearly here between "AI assisted me in writing this code" vs. "AI is a component of the running system" — log both, separately
- [ ] `ARCHITECTURE.md` — fill in: LLM adjudication section, with the interface contract
- [ ] `SECURITY.md` — created: key storage, scope, leak/rotation plan
- [ ] `CHANGELOG.md` — Phase 4 complete entry

### ✅ Eval: Phase 4 is Done When
- End-to-end pipeline (embedding → clustering → LLM adjudication) measured against the held-out eval set, with numbers compared explicitly to Phase 3
- A deliberate API-failure test exists (e.g., simulate a timeout or bad response) and the pipeline degrades gracefully rather than crashing
- The fraction of records that triggered an LLM call is measured and recorded
- `SECURITY.md` exists and accurately describes the real setup (not a generic template)

### Results to Record (Phase 4)
- [ ] End-to-end precision/recall/F1 vs. Phase 3's clustering-only numbers — `PERFORMANCE.md`
- [ ] % of records requiring LLM adjudication, average latency per LLM call, estimated $ cost for a full eval-set run — `PERFORMANCE.md`

### ✂️ Cut Line (Phase 4)
- **Must keep:** working LLM adjudication behind a swappable interface, graceful failure handling, cost/accuracy numbers measured
- **Can drop without breaking the phase:** cluster summarization (can move to Phase 7 if time is short, since it's dashboard-facing, not core-logic)

---

## Phase 5 — Cluster Lifecycle Management

**Goal:** Make clusters a living thing, not a static bucket — merge, split, confidence tracking, and a visible history of why a cluster changed shape.

> **Primary Test Strategy (under strict duplicate-equivalence granularity):** Because Phase 1 locks cluster granularity to strict duplicate-equivalence (where most real Stack Exchange clusters stay size 1–2 and organic merges/splits are sparse), **deliberate adversarial and synthetic test streams are the primary verification strategy** for merge, split, drift, and oscillation logic in this phase—not a fallback.

### Tasks
- **Decide the trigger cadence before implementing merge/split — don't default to scanning every cluster pair on every ingested record.** Checking all cluster pairs for convergence is O(C²) and will bottleneck a live replay once cluster counts reach even a few thousand. Instead, trigger **localized checks only on the cluster a record just touched**: when a record updates cluster `C`, check `C`'s own variance for a split trigger, and query Qdrant for `C`'s nearest-neighbor centroids (top-k) to check for a merge candidate — this keeps lifecycle management roughly O(log C) per record instead of O(C²) per record
- Merge logic: using the localized top-k check above, detect when two clusters' centroids have converged below a distance threshold over time (not just at creation), and merge them with a logged reason
- Split logic: detect when a cluster's internal variance crosses a threshold (or periodic LLM spot-check flags mixed topics within a cluster), and split it, reassigning members
- Confidence score: define it concretely (e.g., a function of intra-cluster similarity spread and recent assignment agreement rates) and track it over a cluster's lifetime
- Emerging-issue/new-topic detection: flag clusters that grew unusually fast in a short window, since this is often the actually-useful signal in real use (e.g., "20 new near-duplicate tickets about the same new bug in 2 hours")
- Event log: every merge, split, and confidence change recorded in the SQLite `cluster_events` table (append-only), with a timestamp and the evidence that triggered it (not just the outcome) — this is exactly the kind of mutable, queryable state Qdrant payloads are a poor fit for, which is why it lives in SQLite

### Learning Checkpoints (Phase 5)
- What's a concrete scenario where merge and split logic could oscillate (keep undoing each other), and how does your threshold design prevent or at least dampen that?
- Why is logging the *evidence* behind a merge/split, not just the fact that it happened, important for this project's believability?

### Risks (Phase 5)
- Merge/split thresholds set too aggressively causing oscillation — test this deliberately with a synthetic adversarial case, don't just hope it doesn't happen
- Scanning all cluster pairs on every record instead of localized, cluster-touch-triggered checks — fine at a few dozen clusters in early testing, but will visibly bottleneck the live replay demo once cluster counts grow, which is exactly when you'll be showing it off
- Split logic reassigning cluster members incorrectly (orphaned records, records assigned to neither resulting cluster) — needs an explicit invariant check
- Confidence score becoming a number nobody can explain — keep the formula simple enough to describe in one sentence
- Emerging-issue detection generating false alarms on normal traffic spikes — needs a sane baseline/threshold, not a fixed arbitrary count

### Documentation Tasks (Phase 5)
- [ ] `DECISIONS.md` — ADR: merge/split thresholds and the concrete confidence score formula, with reasoning
- [ ] `DECISIONS.md` — ADR: how emerging-issue detection is defined and why that threshold
- [ ] `AI_BUILD_LOG.md` — log: any AI help debugging an oscillation or reassignment bug, and what you learned about why it happened
- [ ] `ARCHITECTURE.md` — fill in: cluster lifecycle section with the merge/split/confidence model
- [ ] `CHANGELOG.md` — Phase 5 complete entry

### ✅ Eval: Phase 5 is Done When
- A synthetic adversarial test (two clusters deliberately near the merge threshold) does not oscillate across repeated runs
- A deliberate split scenario (inject a clearly mixed-topic cluster) correctly triggers a split with no orphaned records
- Every merge/split event in a test run has a logged reason traceable back to real evidence (similarity scores, variance numbers)
- `DECISIONS.md` has 2+ new ADRs

### ✂️ Cut Line (Phase 5)
- **Must keep:** working merge and split logic with no orphaned records, a simple explainable confidence score, an event log
- **Can drop without breaking the phase:** emerging-issue detection can be reduced to a simple rate-based heuristic rather than anything statistically sophisticated — document it as a known simplification

---

## Phase 6 — Backend API Layer (FastAPI)

**Goal:** Expose the whole pipeline through a clean, documented API so the dashboard (and anyone else) can use it without touching internals.

### Tasks
- Endpoints: ingest a new record, list/query clusters (with pagination and filtering, backed by SQLite's relational querying — not Qdrant), get one cluster's detail + member records + evidence, get a record's assignment history, trigger/consume a "replay" stream for demo purposes (see SSE note below), get overall stats (total records, total clusters, LLM usage stats)
- Input validation, idempotency (re-ingesting the same `record_id` must not double-count cluster size or corrupt a centroid), and consistent error responses (don't let a malformed record 500 the whole service)
- **`async def` does not make CPU-bound work non-blocking.** Embedding inference (`model.encode()` or fastembed equivalent) run directly inside an `async def` endpoint freezes the entire event loop — including health checks and dashboard polling during a replay. Offload CPU-bound embedding calls to `asyncio.to_thread(...)` (or a background worker/queue if you want to go further); reserve genuine `async def` for I/O-bound work like the LLM API call and Qdrant queries
- Auto-generated API docs (FastAPI gives you this almost for free — use it, don't skip it)
- Basic rate-limiting or at least a sane timeout on long-running endpoints (e.g., a full dataset replay)

### Learning Checkpoints (Phase 6)
- Which of your endpoints genuinely benefit from being async, and which would behave identically if they were sync — can you justify each choice?
- What does your API return for a request for a cluster ID that doesn't exist, and is that the right status code and shape for a client to handle sensibly?

### Risks (Phase 6)
- Treating "it works when I call it" as sufficient instead of testing invalid inputs, missing fields, and nonexistent IDs
- A long-running replay/ingestion endpoint blocking the event loop because CPU-bound embedding work was left directly inside `async def` instead of offloaded via `asyncio.to_thread`
- Re-ingesting a record (e.g. during a replay restart) silently double-counting it in a cluster because idempotency wasn't handled
- CORS misconfiguration that "works" locally by accident (wildcard origin) but would be wrong in production
- API shape designed around what's convenient for the backend rather than what's sensible for the dashboard to consume — revisit this once Phase 7 starts actually using it

### Documentation Tasks (Phase 6)
- [ ] `DECISIONS.md` — ADR: API design decisions — pagination approach, error response shape, what's async vs. sync and why
- [ ] `AI_BUILD_LOG.md` — log: any AI help with FastAPI patterns you hadn't used before (e.g., dependency injection, background tasks)
- [ ] `ARCHITECTURE.md` — fill in: API layer section with endpoint list and a short contract for each
- [ ] `TESTING.md` — updated: API-level tests, valid and invalid input cases
- [ ] `CHANGELOG.md` — Phase 6 complete entry

### ✅ Eval: Phase 6 is Done When
- Every endpoint returns correct status codes for both valid and invalid inputs (tested, not assumed)
- Auto-generated API docs are live and accurate
- At least one deliberate concurrency/load check exists (e.g., firing several requests at once during a replay) with no corrupted state
- `TESTING.md` documents what's tested and explicitly what isn't (and why)

### ✂️ Cut Line (Phase 6)
- **Must keep:** all core endpoints working with validated input and correct error handling
- **Can drop without breaking the phase:** formal rate-limiting middleware (a simple timeout is enough for v1; note rate-limiting as a known gap)

---

## Phase 7 — Dashboard (Next.js)

**Goal:** A clean, click-through interface that makes the system's internals visible and credible to a non-technical reviewer in under 5 minutes — this is your demo.

### Tasks
- Cluster browser: list of clusters with size, confidence, last-updated, searchable/filterable
- Cluster detail view: member records, centroid info, the evidence behind why each member was assigned (similarity score, or LLM reasoning if it went through adjudication)
- Evidence viewer: for a specific duplicate decision, show the two texts side by side with the similarity score and/or LLM explanation that justified it
- Live/simulated ingestion view: replay the dataset through the API at a visible pace and watch clusters form, merge, and split in near-real-time (this is the single most impressive thing a reviewer can watch) — implement the transport as **Server-Sent Events** (FastAPI's `StreamingResponse`) rather than WebSockets or polling; SSE is simpler to implement for this one-directional server-to-client stream and avoids polling lag
- Analytics: cluster count over time, LLM usage/cost over time, precision/recall trend if you re-run the eval set across pipeline versions (via Recharts)
- Loading and error states for every data-fetching view — don't let a slow API call show a blank screen

### Learning Checkpoints (Phase 7)
- Where does server state (cluster data from the API) live vs. local UI state (which tab is open, which filter is selected) in your app, and why does that split matter?
- What happens in your UI specifically when the API is slow or returns an error — did you build for that, or only the happy path?

### Risks (Phase 7)
- Building only the happy path and discovering during a demo that a slow network makes the UI look broken
- Over-scoping the dashboard into a general-purpose admin panel instead of the specific views that make this project's story clear
- The "live ingestion" view being the hardest thing to get smooth — budget real time for this, it's worth it
- Chart libraries fighting with Next.js App Router server/client component boundaries — isolate chart components as client components early

### Documentation Tasks (Phase 7)
- [ ] `DECISIONS.md` — ADR: state management choice (React Query vs. alternatives) and why it's enough at this scale
- [ ] `AI_BUILD_LOG.md` — log: any AI help with the live-ingestion visualization approach, what you tried and changed
- [ ] `ARCHITECTURE.md` — fill in: frontend section, how it talks to the backend, what's polled vs. pushed
- [ ] `CHANGELOG.md` — Phase 7 complete entry

### ✅ Eval: Phase 7 is Done When
- The dashboard works correctly when the API is slow or returns an error (test this deliberately — throttle or mock a failure)
- Responsive on a mobile viewport, not just desktop
- The live/simulated ingestion view runs end-to-end and is demo-ready — a stranger could watch it for 2 minutes and understand what's happening without narration
- Lighthouse performance score measured and logged

### Results to Record (Phase 7)
- [ ] Lighthouse score (performance, accessibility) — `PERFORMANCE.md`

### ✂️ Cut Line (Phase 7)
- **Must keep:** cluster browser, cluster detail/evidence view, the live ingestion demo view
- **Can drop without breaking the phase:** the analytics/trend charts can be reduced to 1-2 simple charts instead of a full suite

---

## Phase 8 — Full Evaluation, Benchmarking & Core Documentation

**Goal:** Pull every number together into a coherent, honest story, and finalize the documentation that makes the project legible to someone who didn't build it.

### Tasks
- Run the full pipeline (every version: TF-IDF baseline, flat embedding detector, incremental clustering, full LLM-adjudicated pipeline) against the held-out eval set one final time, and present them side by side
- Write up at least one deliberately hard/failure case in detail — what broke, why, and what you'd do differently (interviewers remember this more than a clean success story)
- Finalize `README.md`: architecture diagram, stack table with one-line justification per tool, setup instructions tested on a clean clone, screenshots/GIF of the dashboard, the final performance numbers
- Finalize `ARCHITECTURE.md`: full data flow narrative, trade-offs, what you'd change at 10x data scale
- Write `CONTRIBUTING.md`

### Learning Checkpoints (Phase 8)
- Looking at the final precision/recall numbers across all four pipeline versions, what's the actual story — where did embeddings help, where did LLM adjudication help, and was it worth the added cost/latency?
- If you had to name one thing you'd change at 10x the data volume, what is it and why?

### Risks (Phase 8)
- Writing the README/ARCHITECTURE before this point would have described an earlier, wrong version of the system — confirm everything here matches what was actually built
- Cherry-picking a flattering demo case instead of including the honest failure case
- Setup instructions that only work because of leftover local state on your machine — test on a genuinely clean clone/environment

### Documentation Tasks (Phase 8)
- [ ] `DECISIONS.md` — ADR (if any new consolidation decisions arose while finalizing numbers)
- [ ] `AI_BUILD_LOG.md` — log: any AI help structuring the final README/ARCHITECTURE narrative
- [ ] `TESTING.md` — finalized: full Evaluation Set results across all pipeline versions
- [ ] `PERFORMANCE.md` — finalized: the complete numbers story
- [ ] `CHANGELOG.md` — Phase 8 complete entry

### ✅ Eval: Phase 8 is Done When
- All four pipeline versions have eval-set numbers presented side by side in `TESTING.md`
- `README.md` setup instructions work on a genuinely clean clone (test it)
- At least one documented failure case exists with real detail, not a vague mention

### ✂️ Cut Line (Phase 8)
- **Must keep:** final side-by-side numbers, working clean-clone setup, one documented failure case
- **Can drop without breaking the phase:** a polished architecture diagram tool (a clear hand-drawn-style diagram via any simple tool is enough)

---

## Phase 9 — Deployment & Packaging

**Goal:** Make the project reachable by a link, not just "clone and run" — this is the difference between a GitHub repo and something a recruiter actually opens.

### Tasks
- Dockerize the FastAPI backend — using `fastembed` instead of `sentence-transformers` (per the Phase 0/2 decision) keeps this image meaningfully smaller and lighter on RAM, which matters directly for what follows
- Confirm `docker-compose` brings up backend + Qdrant + the SQLite volume together, with Qdrant's data directory mounted to a **persistent** volume — many free-tier platforms offer ephemeral disk by default, which would silently wipe cluster state on every sleep/redeploy; verify this explicitly, don't assume
- Deploy backend + Qdrant (a small persistent VM — e.g. a low-cost Hetzner/DigitalOcean droplet or an always-free ARM instance — or Qdrant Cloud's free tier for the vector store specifically, with the backend hosted elsewhere); pick based on actual free-tier RAM limits (many free tiers cap around 512MB, which is tight even with `fastembed`) and document the choice and its limits honestly
- Deploy the Next.js dashboard (Vercel is the natural fit)
- **Put HTTPS in front of the backend VM before wiring up the dashboard.** Vercel serves over HTTPS by default, and browsers block both normal API requests and the SSE/`EventSource` connection from an HTTPS page to a plain `http://<ip>:port` backend under mixed-content rules — this will manifest as SSE simply failing to connect with a confusing, non-obvious cause. Terminate TLS on the VM (e.g. Caddy + Let's Encrypt with a domain or a free `sslip.io`-style hostname, or a Cloudflare Tunnel) rather than trying to proxy SSE through a Vercel serverless function, which hits serverless timeout limits and isn't a real fix
- Environment/secrets handled correctly in production (the LLM API key, specifically — revisit `SECURITY.md`)
- Write `RUNBOOK.md`: how to deploy, restart, roll back, recover from Qdrant data loss, rotate the LLM API key

### Learning Checkpoints (Phase 9)
- What's different about how your API key is handled locally (`.env`) vs. in your deployment platform's secret manager, and why does that matter?
- If Qdrant's data volume were lost right now, what's your actual recovery path — do you have one, or does this expose a gap?

### Risks (Phase 9)
- Free-tier hosting limits (sleep-on-idle, memory caps, often ~512MB) making the demo look broken to a reviewer who hits it cold, or outright OOM-killing the backend — document expected cold-start behavior if it exists, and confirm actual measured RAM usage fits before relying on a given tier
- Qdrant persistence not actually configured correctly (ephemeral disk by default on many platforms), meaning a redeploy silently wipes cluster state — test a redeploy deliberately and confirm data survives, don't assume
- CORS/environment differences between local and deployed breaking the frontend-to-backend connection in a way that didn't show up locally
- Mixed-content blocking: Vercel's HTTPS dashboard silently failing to connect to a plain-HTTP backend VM, especially the SSE live-replay connection — set up TLS termination before debugging this as if it were a CORS or logic bug
- Secrets committed accidentally during the deploy config process — re-run a secret scan before and after

### Documentation Tasks (Phase 9)
- [ ] `DECISIONS.md` — ADR: hosting choice and why, with the free-tier trade-offs named explicitly
- [ ] `AI_BUILD_LOG.md` — log: any AI help debugging a deploy-specific issue (these are genuinely common and worth logging)
- [ ] `RUNBOOK.md` — created in full
- [ ] `SECURITY.md` — updated with production secret handling
- [ ] `CHANGELOG.md` — Phase 9 complete entry

### ✅ Eval: Phase 9 is Done When
- The deployed dashboard is reachable at a public URL and the live-ingestion demo works there, not just locally
- A deliberate "redeploy" test confirms Qdrant data survives (or you've documented that it doesn't, and why that's an accepted limitation)
- `RUNBOOK.md` steps are followed literally by you once, start to finish, to confirm they actually work

### ✂️ Cut Line (Phase 9)
- **Must keep:** backend + Qdrant deployed and reachable, dashboard deployed and reachable, secrets handled correctly
- **Can drop without breaking the phase:** a fully automated CI/CD pipeline (manual deploy is acceptable for v1; note automation as a named extension)

---

## Phase 10 — Extensions (Optional — kept light until you choose one)

You said you want an even spread across the stack, which the core phases already give you. These are optional depth additions if you want to keep going — pick based on what you want a future employer to see more of. Each is described at a high level only; tell me which one(s) to expand into full phases with tasks, checkpoints, risks, and eval criteria.

- **Local-model fallback:** swap the `LLMAdjudicator` interface to also support a local model (using your 16GB RAM realistically bounds you to a small quantized model) — demonstrates the hosted/local trade-off hands-on, ties back to your original idea
- **Multi-dataset generalization:** run the same pipeline against a second, structurally different dataset (e.g., news articles or product listings) to show the system isn't overfit to Stack Exchange's shape
- **Automated CI/CD:** GitHub Actions running the Evaluation Set on every push, failing the build if precision/recall regresses past a threshold — a strong "I think about regressions" signal
- **Admin controls:** manual override UI for merging/splitting clusters by a human, with the system's own suggestion shown alongside — demonstrates human-in-the-loop design thinking
- **Observability:** structured logging/metrics (e.g., basic Prometheus/Grafana or even a simple custom dashboard) on pipeline health, not just product-facing stats

---

## Draft Resume Bullet (DRAFT — fill in numbers after building)

> Built Semantrix, an incremental semantic deduplication and clustering system (Python, FastAPI, Qdrant, Next.js) that embeds and clusters unstructured text in real time, routing ambiguous cases to an LLM for adjudication; validated against a held-out, human-labeled dataset of ~X pairs, achieving ~Y% precision / ~Z% recall (vs. ~W% for a TF-IDF baseline), while requiring LLM calls on only ~V% of records to control cost.

## Draft Interview Talking Points (DRAFT — 3-5 per major phase)

**Data & Evaluation (Phase 1-2)**
- Chose a dataset with real human-labeled ground truth (Stack Exchange duplicate links) specifically to avoid self-graded evaluation — explain why that mattered
- Built a TF-IDF baseline deliberately, not just the embedding model, to make the "semantic search helps" claim falsifiable
- Trade-off: picked a smaller embedding model for CPU speed over a larger one for marginally better accuracy — explain the numbers behind that call

**Incremental Clustering (Phase 3)**
- Explain the assign/ambiguous/new-cluster decision logic and why a flat one-shot clustering run wouldn't fit a system that needs to handle a continuous stream of new records
- Describe a specific drift or oscillation issue you hit (if any) and how you diagnosed and fixed it
- Trade-off accepted: simple heuristic over a more statistically rigorous online-clustering algorithm, and why that was the right call for this project's scope

**LLM Adjudication (Phase 4)**
- Explain why only ambiguous cases go to the LLM, with the actual cost/latency numbers you measured
- Describe the swappable-provider interface design and why that's a better engineering choice than hardcoding one vendor's SDK calls everywhere

**Lifecycle & API/Dashboard (Phase 5-7)**
- Walk through a concrete merge or split event from your event log, with the evidence that triggered it
- Explain the FastAPI/Next.js split decision and one specific async-vs-sync call you made and why

---

> Once your project is deployed and you've completed the core phases, come back and share your DECISIONS.md, AI_BUILD_LOG.md, and PERFORMANCE.md. Claude will generate your final resume bullet and interview answers based on what you actually built, the real decisions you made, and the real numbers you measured — which will be significantly stronger than any draft written before you started.