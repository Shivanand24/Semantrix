"""Extract concrete failure cases (FP on hard/opposite-intent negative & FN on duplicate) from eval_set_v1."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.clustering import ClusteringConfig, FastIncrementalClusterer


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    eval_pairs = json.loads((root / "eval" / "eval_set_v1.json").read_text(encoding="utf-8"))["pairs"]
    with (root / "data" / "processed" / "working_10k.jsonl").open("r", encoding="utf-8") as fh:
        records = [json.loads(line) for line in fh]

    cached = np.load(root / "data" / "processed" / "embeddings_minilm_10k.npz", allow_pickle=False)
    vectors = cached["vectors"]
    vec_map = {str(rid): vec for rid, vec in zip(cached["ids"].tolist(), vectors, strict=True)}

    cfg = ClusteringConfig(high_threshold=0.46, low_threshold=0.32, update_mode="running_mean")
    clusterer = FastIncrementalClusterer(config=cfg)
    arrival_cluster: dict[str, str] = {}
    arrival_sim: dict[str, float] = {}
    arrival_decision: dict[str, str] = {}

    for rec, vec in zip(records, vectors, strict=True):
        rid = str(rec["id"])
        res = clusterer.ingest(rid, vec)
        arrival_cluster[rid] = res.cluster_id
        arrival_sim[rid] = res.top_similarity
        arrival_decision[rid] = res.decision

    hard_fps = []
    dup_fns = []
    for pair in eval_pairs:
        ida, idb = str(pair["post_a_id"]), str(pair["post_b_id"])
        pair_cos = float(np.dot(vec_map[ida], vec_map[idb]))
        ca, cb = pair["post_a"]["creation_date"], pair["post_b"]["creation_date"]
        earlier_id, later_id = (ida, idb) if (ca, ida) <= (cb, idb) else (idb, ida)
        same_cluster = arrival_cluster[earlier_id] == arrival_cluster[later_id]

        if pair["label"] == 0 and same_cluster and pair["pair_type"] == "hard_negative":
            hard_fps.append((pair_cos, pair, earlier_id, later_id, arrival_sim[later_id]))
        elif pair["label"] == 1 and not same_cluster:
            dup_fns.append((pair_cos, pair, earlier_id, later_id, arrival_sim[later_id], arrival_decision[later_id]))

    hard_fps.sort(key=lambda x: x[0], reverse=True)
    dup_fns.sort(key=lambda x: x[0])

    print(f"Total hard-negative FPs in P3 clustering: {len(hard_fps)}")
    for cos, p, eid, lid, c_sim in hard_fps[:3]:
        print("\n[HARD-NEG FP]")
        print(f"  pair_cos={cos:.4f}, later_centroid_sim={c_sim:.4f}, flags={p['flags']}")
        print(f"  A ({p['post_a_id']}): {p['post_a']['title']}")
        print(f"  B ({p['post_b_id']}): {p['post_b']['title']}")

    print(f"\nTotal duplicate FNs in P3 clustering: {len(dup_fns)}")
    for cos, p, eid, lid, c_sim, dec in dup_fns[:3]:
        print("\n[DUPLICATE FN]")
        print(f"  pair_cos={cos:.4f}, later_centroid_sim={c_sim:.4f}, decision={dec}, earlier_cluster_size={clusterer.sizes[arrival_cluster[eid]]}")
        print(f"  A ({p['post_a_id']}): {p['post_a']['title']}")
        print(f"  B ({p['post_b_id']}): {p['post_b']['title']}")


if __name__ == "__main__":
    main()
