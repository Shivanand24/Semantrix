# Semantrix

> An AI-powered system that detects semantic duplicates in large text datasets and incrementally organizes them into evolving, explainable clusters.

*Status: Phase 0 / Phase 1 scaffolding in progress.*

## Overview

Semantrix ingests unstructured text records, embeds them on CPU (`fastembed`), and maintains a live set of incremental clusters stored across **Qdrant** (vector similarity search) and **SQLite** (authoritative cluster metadata, assignments, lifecycle events, and LLM audit logs). Ambiguous similarity matches are adjudicated by a swappable `LLMAdjudicator` interface.

## Repository Layout

- `backend/` — FastAPI service and `semantrix_core/` ML/clustering package
- `frontend/` — Next.js (App Router) dashboard
- `data/` — Local raw dataset dumps (gitignored)
- `eval/` — Held-out evaluation sets and benchmarking scripts
- `docker-compose.yml` — Local Qdrant vector store with persistent volume

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md)
- [DECISIONS.md](DECISIONS.md)
- [AI_BUILD_LOG.md](AI_BUILD_LOG.md)
