"""Phase 3 script: dev threshold sweep, held-out chronological eval, SQLite+Qdrant replay, and drift check."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.clustering import (
    ClusteringConfig,
    InMemoryCentroidIndex,
    IncrementalClusteringEngine,
    QdrantCentroidIndex,
    evaluate_chronological_pairs,
)
from semantrix_core.config import get_settings
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.models import Cluster
from semantrix_core.vector_store import QdrantVectorStore


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    working_path = root / "data" / "processed" / "working_10k.jsonl"
    cache_path = root / "data" / "processed" / "embeddings_minilm_10k.npz"
    dev_path = root / "eval" / "dev_set_v1.json"
    eval_path = root / "eval" / "eval_set_v1.json"
    out_path = root / "eval" / "phase3_results.json"

    records = load_jsonl(working_path)
    cached = np.load(cache_path, allow_pickle=False)
    vectors = cached["vectors"]
    cached_ids = cached["ids"].tolist()
    assert cached_ids == [str(r["id"]) for r in records], "Cache ID order mismatch!"

    dev_pairs = json.loads(dev_path.read_text(encoding="utf-8"))["pairs"]
    eval_pairs = json.loads(eval_path.read_text(encoding="utf-8"))["pairs"]

    # 1. Sweep high_threshold and update_mode ONLY on dev_set_v1.json (Protocol a)
    print(f"Sweeping incremental clustering thresholds on dev_set_v1.json ({len(records)} chronological records)...")
    sweep_rows: list[dict] = []
    high_grid = [0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56, 0.58, 0.60]

    for mode in ("running_mean", "decay_weighted"):
        for high_t in high_grid:
            low_t = round(high_t - 0.12, 2)
            cfg = ClusteringConfig(high_threshold=high_t, low_threshold=low_t, update_mode=mode, decay_alpha=0.20)
            metrics, _ = evaluate_chronological_pairs(records, vectors, dev_pairs, cfg)
            sweep_rows.append(metrics)
            print(
                f"  mode={mode:14s} high={high_t:.2f} low={low_t:.2f} | "
                f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
                f"clusters={metrics['total_clusters']} ambig={metrics['ambiguous_pct']:.1f}%"
            )

    best_dev = max(sweep_rows, key=lambda r: (r["f1"], r["precision"], -r["hard_negative_fpr"]))
    chosen_high = float(best_dev["high_threshold"])
    chosen_mode = str(best_dev["update_mode"])

    # Pick low_threshold on dev so ambiguous band stays cost-bounded (~10-25% of stream)
    # Check candidate low thresholds below chosen_high on the full 10k stream ambiguous rate
    low_candidates = [round(chosen_high - d, 2) for d in (0.06, 0.08, 0.10, 0.12, 0.14)]
    low_analysis: list[dict] = []
    chosen_low = round(chosen_high - 0.08, 2)
    for low_t in low_candidates:
        cfg = ClusteringConfig(high_threshold=chosen_high, low_threshold=low_t, update_mode=chosen_mode, decay_alpha=0.20)
        m, _ = evaluate_chronological_pairs(records, vectors, dev_pairs, cfg)
        low_analysis.append({"low_threshold": low_t, "ambiguous_pct": m["ambiguous_pct"], "ambiguous_count": m["ambiguous_count"]})

    # Choose the widest band that keeps ambiguous escalation <= 25% of records
    under_25 = [x for x in low_analysis if x["ambiguous_pct"] <= 25.0]
    if under_25:
        chosen_low = float(min(under_25, key=lambda x: x["low_threshold"])["low_threshold"])

    print(f"\nLocked Phase 3 config from dev: mode={chosen_mode}, high={chosen_high}, low={chosen_low}")
    print("Ambiguous band sweep:", low_analysis)

    # 2. Evaluate once on held-out eval_set_v1.json
    final_cfg = ClusteringConfig(
        high_threshold=chosen_high,
        low_threshold=chosen_low,
        update_mode=chosen_mode,  # type: ignore[arg-type]
        decay_alpha=0.20,
    )
    t_inc = time.perf_counter()
    eval_metrics, final_clusterer = evaluate_chronological_pairs(records, vectors, eval_pairs, final_cfg)
    inc_sec = time.perf_counter() - t_inc

    # Measure hypothetical O(N^2) full pairwise similarity baseline timing on same 10k vectors
    t_full = time.perf_counter()
    _ = vectors @ vectors[:1000].T  # 1/10th of full N^2 matrix, extrapolate 10x to avoid huge RAM spike
    full_recompute_est_sec = (time.perf_counter() - t_full) * 10.0

    # Cluster size distribution
    sizes = list(final_clusterer.sizes.values())
    singleton_clusters = sum(s == 1 for s in sizes)
    multi_clusters = sum(s >= 2 for s in sizes)
    max_cluster_size = max(sizes) if sizes else 0

    print(
        f"\n[Held-Out Eval (Phase 3 Incremental)] P={eval_metrics['precision']} R={eval_metrics['recall']} "
        f"F1={eval_metrics['f1']} hard_neg_fpr={eval_metrics['hard_negative_fpr']} opp_fpr={eval_metrics['opposite_intent_fpr']}"
    )
    print(
        f"Clusters={eval_metrics['total_clusters']} (singletons={singleton_clusters}, size>=2={multi_clusters}, max={max_cluster_size}) | "
        f"ambig={eval_metrics['ambiguous_pct']}% | replay_time={inc_sec:.2f}s"
    )

    # 3. Verify real SQLite (WAL) + Qdrant centroid collection replay on first 500 records + idempotency + norm check
    settings = get_settings()
    db_path = root / "data" / "processed" / "semantrix_phase3_smoke.db"
    if db_path.exists():
        db_path.unlink()
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)

    store = QdrantVectorStore(url=settings.qdrant_url)
    qdrant_idx = QdrantCentroidIndex(store, vector_size=vectors.shape[1], recreate=True)
    db_clusterer = IncrementalClusteringEngine(session_factory=sf, centroid_index=qdrant_idx, config=final_cfg)

    t_db = time.perf_counter()
    for rec, vec in zip(records[:500], vectors[:500], strict=True):
        db_clusterer.ingest_record(
            record_id=str(rec["id"]),
            title=str(rec["title"]),
            body=str(rec.get("body", "")),
            clean_text=str(rec["clean_text"]),
            vector=vec,
            source_created_at=rec.get("creation_date"),
        )
    db_replay_sec = time.perf_counter() - t_db

    # Spot-check idempotency & centroid L2 unit norm in SQLite
    dup_res = db_clusterer.ingest_record(
        record_id=str(records[0]["id"]),
        title=str(records[0]["title"]),
        body=str(records[0].get("body", "")),
        clean_text=str(records[0]["clean_text"]),
        vector=vectors[0],
        source_created_at=records[0].get("creation_date"),
    )
    assert dup_res.skipped_idempotent is True

    with sf() as session:
        clusters = session.query(Cluster).all()
        max_norm_err = max(
            abs(float(np.linalg.norm(np.array(json.loads(c.centroid_json or "[]"), dtype=np.float32))) - 1.0)
            for c in clusters
        )
        largest_clusters = sorted(clusters, key=lambda c: c.size, reverse=True)[:5]
        largest_summary = [{"id": c.id, "size": c.size, "label": c.label, "confidence": c.confidence} for c in largest_clusters]

    engine.dispose()
    print(
        f"\n[SQLite+Qdrant 500-record Replay] time={db_replay_sec:.2f}s | clusters={len(clusters)} | "
        f"max_centroid_norm_err={max_norm_err:.2e} | idempotent_check=PASSED"
    )
    print("Top 5 clusters in 500-record DB+Qdrant replay:", json.dumps(largest_summary, indent=2))

    results_payload = {
        "chosen_config": {
            "high_threshold": chosen_high,
            "low_threshold": chosen_low,
            "update_mode": chosen_mode,
            "decay_alpha": 0.20,
        },
        "dev_best": best_dev,
        "ambiguous_band_analysis": low_analysis,
        "held_out_eval": eval_metrics,
        "cluster_distribution_10k": {
            "total_clusters": len(sizes),
            "singleton_clusters": singleton_clusters,
            "multi_member_clusters": multi_clusters,
            "max_cluster_size": max_cluster_size,
        },
        "timing": {
            "incremental_10k_inmemory_sec": round(inc_sec, 3),
            "hypothetical_full_pairwise_10k_est_sec": round(full_recompute_est_sec, 3),
            "sqlite_qdrant_500_replay_sec": round(db_replay_sec, 3),
            "max_centroid_norm_error": float(f"{max_norm_err:.2e}"),
        },
        "top_clusters_500_sample": largest_summary,
        "dev_sweep": sweep_rows,
    }
    out_path.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    print(f"Saved Phase 3 results to {out_path}")


if __name__ == "__main__":
    main()
