"""Phase 4 evaluation & cost estimator: runs embedding -> clustering -> LLMAdjudicator end-to-end."""

from __future__ import annotations

import argparse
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
    update_centroid,
)
from semantrix_core.config import get_settings
from semantrix_core.db import Base, create_db_engine, create_session_factory
from semantrix_core.embedder import l2_normalize
from semantrix_core.llm_adjudicator import (
    AdjudicationRequest,
    CandidateClusterContext,
    DEFAULT_MODELS,
    LLMAdjudicator,
    MockLLMAdjudicator,
    build_adjudicator,
    estimate_cost_usd,
)
from semantrix_core.models import LLMCall


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def run_chronological_with_llm(
    records: list[dict],
    vectors: np.ndarray,
    pairs: list[dict],
    config: ClusteringConfig,
    adjudicator: LLMAdjudicator,
    adjudicate_eval_targets_only: bool = False,
) -> dict:
    """Run Protocol (a) end-to-end with LLMAdjudicator on ambiguous arrivals."""
    index = InMemoryCentroidIndex()
    centroids: dict[str, np.ndarray] = {}
    sizes: dict[str, int] = {}
    labels: dict[str, str] = {}
    members: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    record_to_cluster: dict[str, str] = {}

    pair_by_later_id: dict[str, list[tuple[int, dict, str]]] = {}
    eval_target_ids: set[str] = set()
    for idx, pair in enumerate(pairs):
        ca = pair["post_a"]["creation_date"]
        cb = pair["post_b"]["creation_date"]
        if (ca, pair["post_a_id"]) <= (cb, pair["post_b_id"]):
            earlier_id, later_id = str(pair["post_a_id"]), str(pair["post_b_id"])
        else:
            earlier_id, later_id = str(pair["post_b_id"]), str(pair["post_a_id"])
        pair_by_later_id.setdefault(later_id, []).append((idx, pair, earlier_id))
        eval_target_ids.add(later_id)

    predictions = [0] * len(pairs)
    next_id = 1
    ambiguous_total = 0
    llm_called = 0
    llm_assigned = 0
    llm_fallback = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_latency_ms = 0.0
    total_cost_usd = 0.0

    for rec, vec in zip(records, vectors, strict=True):
        rid = str(rec["id"])
        unit_vec = l2_normalize(vec)
        hits = index.search(unit_vec, limit=config.top_k_candidates)
        top_cid = hits[0].item_id if hits else None
        top_sim = hits[0].score if hits else 0.0

        assigned_cid: str | None = None

        if top_cid is not None and top_sim >= config.high_threshold:
            assigned_cid = top_cid
        elif top_cid is not None and top_sim >= config.low_threshold:
            ambiguous_total += 1
            should_call = (not adjudicate_eval_targets_only) or (rid in eval_target_ids)
            if should_call:
                cand_contexts: list[CandidateClusterContext] = []
                for h in hits:
                    if h.score < config.low_threshold:
                        continue
                    c_vec = centroids[h.item_id]
                    ranked_reps = sorted(
                        members[h.item_id],
                        key=lambda item: float(np.dot(item[2], c_vec)),
                        reverse=True,
                    )
                    cand_contexts.append(
                        CandidateClusterContext(
                            cluster_id=h.item_id,
                            similarity=float(h.score),
                            label=labels.get(h.item_id),
                            representative_texts=[item[1] for item in ranked_reps[:2]],
                        )
                    )
                if cand_contexts:
                    req = AdjudicationRequest(
                        record_id=rid,
                        record_title=str(rec["title"]),
                        record_text=str(rec["clean_text"]),
                        candidates=cand_contexts,
                    )
                    res = adjudicator.adjudicate(req)
                    llm_called += 1
                    total_prompt_tokens += res.prompt_tokens
                    total_completion_tokens += res.completion_tokens
                    total_latency_ms += res.latency_ms
                    total_cost_usd += res.estimated_cost_usd
                    if res.status == "fallback_on_error":
                        llm_fallback += 1
                    elif res.decision == "duplicate" and res.target_cluster_id in centroids:
                        assigned_cid = res.target_cluster_id
                        llm_assigned += 1

        if assigned_cid is not None:
            new_c = update_centroid(centroids[assigned_cid], unit_vec, sizes[assigned_cid], mode=config.update_mode)
            centroids[assigned_cid] = new_c
            sizes[assigned_cid] += 1
            members[assigned_cid].append((rid, str(rec["clean_text"]), unit_vec))
            index.upsert(assigned_cid, new_c, sizes[assigned_cid], labels[assigned_cid])
        else:
            assigned_cid = f"c_{next_id}"
            next_id += 1
            centroids[assigned_cid] = unit_vec
            sizes[assigned_cid] = 1
            labels[assigned_cid] = str(rec["title"])[:240]
            members[assigned_cid] = [(rid, str(rec["clean_text"]), unit_vec)]
            index.upsert(assigned_cid, unit_vec, 1, labels[assigned_cid])

        record_to_cluster[rid] = assigned_cid
        if rid in pair_by_later_id:
            for idx, _pair, earlier_id in pair_by_later_id[rid]:
                if record_to_cluster.get(earlier_id) == assigned_cid:
                    predictions[idx] = 1

    tp = fp = tn = fn = 0
    hard_total = hard_fp = opp_total = opp_fp = 0
    for pred, pair in zip(predictions, pairs, strict=True):
        label = int(pair["label"])
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
        if pair.get("pair_type") == "hard_negative":
            hard_total += 1
            if pred == 1:
                hard_fp += 1
        if label == 0 and "opposite_intent" in pair.get("flags", []):
            opp_total += 1
            if pred == 1:
                opp_fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    avg_in = total_prompt_tokens / llm_called if llm_called else 0.0
    avg_out = total_completion_tokens / llm_called if llm_called else 0.0
    projected_costs = {
        prov: {
            "model": DEFAULT_MODELS[prov],
            "eval_targets_only_usd": round(estimate_cost_usd(DEFAULT_MODELS[prov], int(avg_in * llm_called), int(avg_out * llm_called)), 6),
            "full_10k_stream_usd": round(estimate_cost_usd(DEFAULT_MODELS[prov], int(avg_in * ambiguous_total), int(avg_out * ambiguous_total)), 4),
        }
        for prov in ("openai", "anthropic", "gemini")
    }

    return {
        "provider": adjudicator.provider_name,
        "model": adjudicator.model_name,
        "adjudicate_eval_targets_only": adjudicate_eval_targets_only,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "hard_negative_fpr": round(hard_fp / hard_total, 4) if hard_total else 0.0,
        "opposite_intent_fpr": round(opp_fp / opp_total, 4) if opp_total else 0.0,
        "total_records": len(records),
        "total_clusters": len(centroids),
        "ambiguous_records": ambiguous_total,
        "ambiguous_pct": round((ambiguous_total / max(1, len(records))) * 100.0, 2),
        "llm_calls_made": llm_called,
        "llm_assigned_duplicate": llm_assigned,
        "llm_fallback_errors": llm_fallback,
        "avg_latency_ms": round(total_latency_ms / max(1, llm_called), 2),
        "measured_cost_usd": round(total_cost_usd, 6),
        "projected_provider_costs": projected_costs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 end-to-end eval & cost projection.")
    parser.add_argument("--provider", choices=["mock", "openai", "anthropic", "gemini"], default="mock")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--eval-targets-only", action="store_true", help="Only call LLM on held-out eval target arrivals (saves live API tokens)")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[2]
    records = load_jsonl(root / "data" / "processed" / "working_10k.jsonl")
    cached = np.load(root / "data" / "processed" / "embeddings_minilm_10k.npz", allow_pickle=False)
    vectors = cached["vectors"]
    eval_pairs = json.loads((root / "eval" / "eval_set_v1.json").read_text(encoding="utf-8"))["pairs"]

    cfg = ClusteringConfig(high_threshold=0.46, low_threshold=0.32, update_mode="running_mean")

    if args.provider == "mock":
        adjudicator: LLMAdjudicator = MockLLMAdjudicator(duplicate_threshold=0.39)
    else:
        settings = get_settings()
        api_key = settings.resolved_llm_api_key(args.provider)
        if not api_key:
            raise SystemExit(f"No API key found for provider '{args.provider}'. Set LLM_API_KEY or {args.provider.upper()}_API_KEY in backend/.env")
        adjudicator = build_adjudicator(
            provider=args.provider,
            api_key=api_key,
            model_name=args.model or settings.llm_model or None,
            base_url=settings.llm_base_url,
            timeout_sec=settings.llm_timeout_sec,
            max_retries=settings.llm_max_retries,
        )

    t0 = time.perf_counter()
    summary = run_chronological_with_llm(
        records=records,
        vectors=vectors,
        pairs=eval_pairs,
        config=cfg,
        adjudicator=adjudicator,
        adjudicate_eval_targets_only=args.eval_targets_only or (args.provider != "mock"),
    )
    elapsed = round(time.perf_counter() - t0, 2)
    summary["wall_time_sec"] = elapsed

    # Also verify SQLite + Mock failure degradation on a 100-record live DB sample
    db_path = root / "data" / "processed" / "semantrix_phase4_smoke.db"
    if db_path.exists():
        db_path.unlink()
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    Base.metadata.create_all(bind=engine)
    sf = create_session_factory(engine)
    db_clusterer = IncrementalClusteringEngine(
        session_factory=sf,
        centroid_index=InMemoryCentroidIndex(),
        config=cfg,
        adjudicator=MockLLMAdjudicator(simulate_failure=True),
    )
    for rec, vec in zip(records[:100], vectors[:100], strict=True):
        db_clusterer.ingest_record(
            record_id=str(rec["id"]),
            title=str(rec["title"]),
            body=str(rec.get("body", "")),
            clean_text=str(rec["clean_text"]),
            vector=vec,
            source_created_at=rec.get("creation_date"),
        )
    with sf() as session:
        fallback_calls = session.query(LLMCall).filter(LLMCall.status == "fallback_on_error").count()
    engine.dispose()
    summary["sqlite_failure_degradation_check"] = {"records_tested": 100, "fallback_llm_calls_logged": fallback_calls}

    out_path = root / "eval" / "phase4_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
