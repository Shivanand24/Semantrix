"""Phase 2 script: build chronological working subset (retaining all duplicate/eval posts), embed, cache, and index into Qdrant."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.config import get_settings
from semantrix_core.embedder import DEFAULT_EMBEDDING_MODEL, FastEmbedder
from semantrix_core.ingestion import iter_duplicate_links
from semantrix_core.vector_store import QdrantVectorStore, RECORDS_COLLECTION


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def build_stratified_working_subset(
    all_records: list[dict],
    post_links_xml: Path,
    eval_path: Path,
    dev_path: Path,
    target_size: int = 10000,
) -> list[dict]:
    """Select target_size chronological records, preserving 100% of duplicate-component & eval/dev posts."""
    must_keep_ids: set[str] = set()

    for link in iter_duplicate_links(post_links_xml):
        must_keep_ids.add(link.source_post_id)
        must_keep_ids.add(link.target_post_id)

    for split_path in (eval_path, dev_path):
        if split_path.exists():
            data = json.loads(split_path.read_text(encoding="utf-8"))
            for p in data["pairs"]:
                must_keep_ids.add(str(p["post_a_id"]))
                must_keep_ids.add(str(p["post_b_id"]))

    kept = [r for r in all_records if str(r["id"]) in must_keep_ids]
    others = [r for r in all_records if str(r["id"]) not in must_keep_ids]

    remaining_slots = max(0, target_size - len(kept))
    if remaining_slots > 0 and others:
        # Uniformly sample across the chronological timeline so background topics match full distribution
        step = max(1, len(others) // remaining_slots)
        sampled_others = others[::step][:remaining_slots]
    else:
        sampled_others = []

    combined = kept + sampled_others
    combined.sort(key=lambda r: (r.get("creation_date", ""), str(r["id"])))
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed working dataset and index into Qdrant.")
    parser.add_argument("--questions-jsonl", type=Path, default=Path("../data/processed/questions.jsonl"))
    parser.add_argument("--post-links-xml", type=Path, default=Path("../data/raw/softwareengineering_se/PostLinks.xml"))
    parser.add_argument("--eval-json", type=Path, default=Path("../eval/eval_set_v1.json"))
    parser.add_argument("--dev-json", type=Path, default=Path("../eval/dev_set_v1.json"))
    parser.add_argument("--working-out", type=Path, default=Path("../data/processed/working_10k.jsonl"))
    parser.add_argument("--cache-out", type=Path, default=Path("../data/processed/embeddings_minilm_10k.npz"))
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--target-size", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--recreate", action="store_true", help="Recreate Qdrant collection from scratch")
    args = parser.parse_args()

    settings = get_settings()
    all_records = load_jsonl(args.questions_jsonl)
    records = build_stratified_working_subset(
        all_records=all_records,
        post_links_xml=args.post_links_xml,
        eval_path=args.eval_json,
        dev_path=args.dev_json,
        target_size=args.target_size,
    )

    args.working_out.parent.mkdir(parents=True, exist_ok=True)
    with args.working_out.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    texts = [r["clean_text"] for r in records]
    ids = [str(r["id"]) for r in records]
    print(f"Prepared {len(records)} chronological working records -> {args.working_out}.")

    embedder = FastEmbedder(model_name=args.model)

    if args.cache_out.exists():
        print(f"Loading cached embeddings from {args.cache_out}...")
        cached = np.load(args.cache_out, allow_pickle=False)
        vectors = cached["vectors"]
        cached_ids = cached["ids"].tolist()
        if cached_ids != ids:
            raise ValueError("Cached embedding IDs do not match working_10k.jsonl order!")
    else:
        print(f"Embedding {len(texts)} records with {args.model} (dim={embedder.dimension})...")
        t0 = time.perf_counter()
        vectors = embedder.embed_texts(texts, batch_size=args.batch_size)
        embed_sec = time.perf_counter() - t0
        throughput = len(texts) / embed_sec if embed_sec > 0 else 0.0
        print(f"Embedded {len(texts)} records in {embed_sec:.2f}s ({throughput:.2f} records/sec).")
        np.savez(args.cache_out, ids=np.array(ids), vectors=vectors)
        print(f"Cached embeddings to {args.cache_out}.")

    store = QdrantVectorStore(url=settings.qdrant_url)
    store.ensure_collection(RECORDS_COLLECTION, vector_size=embedder.dimension, recreate=args.recreate)

    t_up = time.perf_counter()
    count = store.upsert_records(records=records, vectors=vectors, collection_name=RECORDS_COLLECTION, batch_size=256)
    up_sec = time.perf_counter() - t_up
    total_in_qdrant = store.count(RECORDS_COLLECTION)
    print(f"Upserted {count} points in {up_sec:.2f}s. Exact Qdrant count({RECORDS_COLLECTION}) = {total_in_qdrant}.")

    sample = records[0]
    hits = store.search_records(vectors[0], limit=4, exclude_record_id=sample["id"])
    print(f"\nSpot-check neighbors for [{sample['id']}] {sample['title']!r}:")
    for h in hits:
        print(f"  score={h.score:.4f} id={h.item_id} title={h.payload.get('title')!r}")


if __name__ == "__main__":
    main()
