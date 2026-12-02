"""Phase 1 CLI: parse Stack Exchange Posts.xml + PostLinks.xml and build component-disjoint eval/dev sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from semantrix_core.ingestion import (
    CodeBlockMode,
    build_duplicate_components,
    build_split_pairs,
    iter_duplicate_links,
    iter_questions,
    pair_to_dict,
    split_components_disjoint,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Semantrix dataset and component-disjoint eval/dev sets.")
    parser.add_argument("--site", type=str, default="softwareengineering.stackexchange.com")
    parser.add_argument("--posts-xml", type=Path, required=True, help="Path to Stack Exchange Posts.xml")
    parser.add_argument("--post-links-xml", type=Path, required=True, help="Path to PostLinks.xml")
    parser.add_argument("--out-dir", type=Path, default=Path("../data/processed"), help="Output directory for working records")
    parser.add_argument("--eval-out", type=Path, default=Path("../eval/eval_set_v1.json"), help="Output path for held-out eval set")
    parser.add_argument("--dev-out", type=Path, default=Path("../eval/dev_set_v1.json"), help="Output path for dev tuning set")
    parser.add_argument("--code-mode", choices=["keep", "truncate_blocks", "strip_blocks"], default="truncate_blocks")
    parser.add_argument("--target-eval-positives", type=int, default=120)
    parser.add_argument("--target-dev-positives", type=int, default=120)
    parser.add_argument("--max-pairs-per-component", type=int, default=2)
    parser.add_argument("--target-hard-negatives", type=int, default=90)
    parser.add_argument("--target-random-negatives", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mode: CodeBlockMode = args.code_mode
    print(f"[{args.site}] Streaming questions (PostTypeId=1) from {args.posts_xml} (code_mode={mode})...")
    questions = {q.id: q for q in iter_questions(args.posts_xml, code_mode=mode)}
    print(f"Loaded {len(questions)} questions.")

    print(f"Streaming duplicate links (LinkTypeId=3) from {args.post_links_xml}...")
    links = list(iter_duplicate_links(args.post_links_xml))
    components, all_duplicate_pairs, link_stats = build_duplicate_components(set(questions.keys()), links)

    eval_pos, dev_pos, working_pos, reserved_dup_posts = split_components_disjoint(
        components=components,
        target_eval_positives=args.target_eval_positives,
        target_dev_positives=args.target_dev_positives,
        max_pairs_per_component=args.max_pairs_per_component,
        seed=args.seed,
    )

    eval_post_ids = {pid for pair in eval_pos for pid in pair}
    dev_post_ids = {pid for pair in dev_pos for pid in pair}
    assert eval_post_ids.isdisjoint(dev_post_ids), "Component split leaked posts between eval and dev!"

    # Partition remaining non-duplicate questions between eval and dev negative pools so no post is shared
    remaining_ids = [qid for qid in sorted(questions.keys()) if qid not in reserved_dup_posts]
    rng = random.Random(args.seed)
    rng.shuffle(remaining_ids)
    mid = len(remaining_ids) // 2
    eval_pool_ids = sorted(eval_post_ids | set(remaining_ids[:mid]))
    dev_pool_ids = sorted(dev_post_ids | set(remaining_ids[mid:]))

    eval_pairs = build_split_pairs(
        questions=questions,
        all_duplicate_pairs=all_duplicate_pairs,
        positive_pairs=eval_pos,
        candidate_pool_ids=eval_pool_ids,
        target_hard_negatives=args.target_hard_negatives,
        target_random_negatives=args.target_random_negatives,
        seed=args.seed,
    )

    dev_pairs = build_split_pairs(
        questions=questions,
        all_duplicate_pairs=all_duplicate_pairs,
        positive_pairs=dev_pos,
        candidate_pool_ids=dev_pool_ids,
        target_hard_negatives=args.target_hard_negatives,
        target_random_negatives=args.target_random_negatives,
        seed=args.seed + 1,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.eval_out.parent.mkdir(parents=True, exist_ok=True)
    args.dev_out.parent.mkdir(parents=True, exist_ok=True)

    records_path = args.out_dir / "questions.jsonl"
    with records_path.open("w", encoding="utf-8") as fh:
        for q in sorted(questions.values(), key=lambda item: (item.creation_date, item.id)):
            fh.write(
                json.dumps(
                    {
                        "id": q.id,
                        "title": q.title,
                        "body": q.body,
                        "clean_text": q.clean_text,
                        "tags": q.tags,
                        "creation_date": q.creation_date,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    def _summarize(pairs_list) -> dict[str, int]:
        return {
            "total_pairs": len(pairs_list),
            "positives": sum(p.label == 1 for p in pairs_list),
            "hard_negatives": sum(p.pair_type == "hard_negative" for p in pairs_list),
            "random_negatives": sum(p.pair_type == "random_negative" for p in pairs_list),
            "opposite_intent_flagged": sum("opposite_intent" in p.flags for p in pairs_list),
            "short_post_flagged": sum("short_post" in p.flags for p in pairs_list),
        }

    common_stats = {
        "site": args.site,
        "total_questions": len(questions),
        **link_stats,
        "working_duplicate_pairs_remaining": len(working_pos),
    }

    eval_payload = {
        "version": "v1",
        "split": "held_out_eval",
        "seed": args.seed,
        "code_mode": mode,
        "stats": {**common_stats, **_summarize(eval_pairs)},
        "pairs": [pair_to_dict(p, questions) for p in eval_pairs],
    }
    dev_payload = {
        "version": "v1",
        "split": "dev_validation",
        "seed": args.seed + 1,
        "code_mode": mode,
        "stats": {**common_stats, **_summarize(dev_pairs)},
        "pairs": [pair_to_dict(p, questions) for p in dev_pairs],
    }

    args.eval_out.write_text(json.dumps(eval_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    args.dev_out.write_text(json.dumps(dev_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(questions)} chronological records to {records_path}")
    print(f"Wrote held-out eval set to {args.eval_out}: {json.dumps(eval_payload['stats'], indent=2)}")
    print(f"Wrote dev validation set to {args.dev_out}: {json.dumps(dev_payload['stats'], indent=2)}")


if __name__ == "__main__":
    main()
