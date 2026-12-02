"""Phase 2 benchmark: token truncation check, fastembed model comparison, dev sweep, and held-out eval."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.baselines import (
    TfidfDuplicateScorer,
    compute_pairwise_metrics,
    score_embedding_pairs,
    sweep_thresholds,
)
from semantrix_core.embedder import FastEmbedder


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    questions_path = root / "data" / "processed" / "questions.jsonl"
    dev_path = root / "eval" / "dev_set_v1.json"
    eval_path = root / "eval" / "eval_set_v1.json"
    out_path = root / "eval" / "phase2_results.json"

    print("Loading questions.jsonl, dev_set_v1.json, and eval_set_v1.json...")
    all_questions = load_jsonl(questions_path)
    corpus_texts = [q["clean_text"] for q in all_questions]
    dev_pairs = json.loads(dev_path.read_text(encoding="utf-8"))["pairs"]
    eval_pairs = json.loads(eval_path.read_text(encoding="utf-8"))["pairs"]

    # 1. Fair TF-IDF Baseline (fit on full corpus, tuned ONLY on dev_set_v1)
    t0 = time.perf_counter()
    tfidf = TfidfDuplicateScorer(ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True).fit(corpus_texts)
    tfidf_fit_sec = time.perf_counter() - t0
    tfidf_dev_scores = tfidf.score_pairs(dev_pairs)
    tfidf_best_dev, tfidf_dev_curve = sweep_thresholds(tfidf_dev_scores, dev_pairs)
    tfidf_eval_scores = tfidf.score_pairs(eval_pairs)
    tfidf_eval_metrics = compute_pairwise_metrics(tfidf_eval_scores, eval_pairs, tfidf_best_dev.threshold)
    print(f"\n[TF-IDF Baseline] fit={tfidf_fit_sec:.2f}s | dev best thresh={tfidf_best_dev.threshold} (F1={tfidf_best_dev.f1})")
    print(f"[TF-IDF Held-Out] P={tfidf_eval_metrics.precision} R={tfidf_eval_metrics.recall} F1={tfidf_eval_metrics.f1} hard_neg_fpr={tfidf_eval_metrics.hard_negative_fpr} opp_fpr={tfidf_eval_metrics.opposite_intent_fpr}")

    # 2. Compare two fastembed CPU models on dev_set_v1 + throughput on 500 records
    sample_500 = corpus_texts[:500]
    candidate_models = [
        ("BAAI/bge-small-en-v1.5", 512),
        ("sentence-transformers/all-MiniLM-L6-v2", 256),
    ]
    model_results: dict[str, dict] = {}

    for model_name, max_toks in candidate_models:
        print(f"\nLoading fastembed model: {model_name} (max_tokens={max_toks})...")
        t_load = time.perf_counter()
        embedder = FastEmbedder(model_name=model_name)
        load_sec = time.perf_counter() - t_load

        trunc = embedder.inspect_truncation(corpus_texts[:2000], max_tokens_limit=max_toks)
        print(
            f"  Token lengths (2000 sample): p50={trunc.p50_tokens}, p95={trunc.p95_tokens}, max={trunc.max_observed_tokens}, "
            f">256={trunc.pct_exceeding_256:.1f}%, >512={trunc.pct_exceeding_512:.1f}%"
        )

        # Throughput benchmark on 500 questions
        t_emb = time.perf_counter()
        _ = embedder.embed_texts(sample_500, batch_size=64)
        emb_sec = time.perf_counter() - t_emb
        throughput = len(sample_500) / emb_sec
        print(f"  Throughput (500 records): {throughput:.1f} records/sec ({emb_sec:.2f}s)")

        dev_scores = score_embedding_pairs(dev_pairs, embedder, batch_size=64)
        best_dev, dev_curve = sweep_thresholds(dev_scores, dev_pairs)

        eval_scores = score_embedding_pairs(eval_pairs, embedder, batch_size=64)
        eval_metrics = compute_pairwise_metrics(eval_scores, eval_pairs, best_dev.threshold)

        print(f"  Dev best thresh={best_dev.threshold} (P={best_dev.precision} R={best_dev.recall} F1={best_dev.f1})")
        print(
            f"  Held-Out Eval: P={eval_metrics.precision} R={eval_metrics.recall} F1={eval_metrics.f1} "
            f"hard_neg_fpr={eval_metrics.hard_negative_fpr} opp_fpr={eval_metrics.opposite_intent_fpr}"
        )

        model_results[model_name] = {
            "dimension": embedder.dimension,
            "max_tokens_limit": max_toks,
            "load_sec": round(load_sec, 3),
            "throughput_records_per_sec": round(throughput, 2),
            "truncation_2k_sample": {
                "p50_tokens": trunc.p50_tokens,
                "p95_tokens": trunc.p95_tokens,
                "max_observed_tokens": trunc.max_observed_tokens,
                "pct_exceeding_256": round(trunc.pct_exceeding_256, 2),
                "pct_exceeding_512": round(trunc.pct_exceeding_512, 2),
            },
            "dev_best": best_dev.to_dict(),
            "held_out_eval": eval_metrics.to_dict(),
            "dev_curve": [m.to_dict() for m in dev_curve],
        }

    winner_name = max(
        model_results.keys(),
        key=lambda k: (model_results[k]["dev_best"]["f1"], -model_results[k]["truncation_2k_sample"]["pct_exceeding_512"]),
    )

    payload = {
        "winner_model": winner_name,
        "tfidf_baseline": {
            "fit_sec": round(tfidf_fit_sec, 3),
            "dev_best": tfidf_best_dev.to_dict(),
            "held_out_eval": tfidf_eval_metrics.to_dict(),
            "dev_curve": [m.to_dict() for m in tfidf_dev_curve],
        },
        "embedding_models": model_results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved full Phase 2 benchmark results to {out_path}. Winner on dev F1: {winner_name}")


if __name__ == "__main__":
    main()
