"""CI ML regression gate: checks split isolation and verifies flat embedding F1 stays above threshold."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.baselines import compute_pairwise_metrics, score_embedding_pairs
from semantrix_core.embedder import FastEmbedder


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    eval_pairs = json.loads((root / "eval" / "eval_set_v1.json").read_text(encoding="utf-8"))["pairs"]
    dev_pairs = json.loads((root / "eval" / "dev_set_v1.json").read_text(encoding="utf-8"))["pairs"]

    eval_ids = {str(p["post_a_id"]) for p in eval_pairs} | {str(p["post_b_id"]) for p in eval_pairs}
    dev_ids = {str(p["post_a_id"]) for p in dev_pairs} | {str(p["post_b_id"]) for p in dev_pairs}
    overlap = eval_ids & dev_ids
    assert len(overlap) == 0, f"Leakage detected: {len(overlap)} overlapping IDs between dev and eval!"

    embedder = FastEmbedder()
    scores = score_embedding_pairs(eval_pairs, embedder, batch_size=64)
    metrics = compute_pairwise_metrics(scores, eval_pairs, threshold=0.44)
    print(f"CI Eval Regression Check -> P={metrics.precision} R={metrics.recall} F1={metrics.f1}")

    assert metrics.f1 >= 0.70, f"F1 regressed below 0.70: {metrics.f1}"
    assert metrics.precision >= 0.68, f"Precision regressed below 0.68: {metrics.precision}"
    print("ML regression gate PASSED.")


if __name__ == "__main__":
    main()
