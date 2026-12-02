"""Baseline duplicate detectors (TF-IDF + flat cosine) and evaluation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(slots=True)
class EvalMetrics:
    """Pairwise duplicate-detection metrics including hard-negative error rates."""

    threshold: float
    total_pairs: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    hard_negative_fpr: float
    opposite_intent_fpr: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_pairwise_metrics(
    scores: Sequence[float],
    pairs: Sequence[dict],
    threshold: float,
) -> EvalMetrics:
    """Evaluate pairwise similarity scores against ground-truth labeled pairs."""
    tp = fp = tn = fn = 0
    hard_neg_total = hard_neg_fp = 0
    opp_total = opp_fp = 0

    for score, pair in zip(scores, pairs, strict=True):
        label = int(pair["label"])
        pred = 1 if score >= threshold else 0

        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

        if pair.get("pair_type") == "hard_negative":
            hard_neg_total += 1
            if pred == 1:
                hard_neg_fp += 1

        if label == 0 and "opposite_intent" in pair.get("flags", []):
            opp_total += 1
            if pred == 1:
                opp_fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return EvalMetrics(
        threshold=round(float(threshold), 4),
        total_pairs=len(pairs),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        hard_negative_fpr=round(hard_neg_fp / hard_neg_total, 4) if hard_neg_total > 0 else 0.0,
        opposite_intent_fpr=round(opp_fp / opp_total, 4) if opp_total > 0 else 0.0,
    )


def sweep_thresholds(
    scores: Sequence[float],
    pairs: Sequence[dict],
    thresholds: Sequence[float] | None = None,
) -> tuple[EvalMetrics, list[EvalMetrics]]:
    """Sweep thresholds and return (best_by_f1, all_curve_points)."""
    grid = (
        list(thresholds)
        if thresholds is not None
        else [round(0.02 + 0.02 * i, 2) for i in range(47)]  # 0.02 .. 0.94
    )
    curve = [compute_pairwise_metrics(scores, pairs, t) for t in grid]
    best = max(curve, key=lambda m: (m.f1, m.precision, -m.hard_negative_fpr))
    return best, curve


class TfidfDuplicateScorer:
    """Fairly tuned TF-IDF n-gram cosine similarity baseline."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95,
        sublinear_tf: bool = True,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf,
            stop_words="english",
            strip_accents="unicode",
        )

    def fit(self, corpus_texts: Sequence[str]) -> "TfidfDuplicateScorer":
        """Fit TF-IDF vocabulary and IDF weights on working corpus."""
        self.vectorizer.fit(corpus_texts)
        return self

    def score_pairs(self, pairs: Sequence[dict]) -> list[float]:
        """Compute cosine similarity for each (post_a, post_b) pair."""
        if not pairs:
            return []
        texts_a = [p["post_a"]["clean_text"] for p in pairs]
        texts_b = [p["post_b"]["clean_text"] for p in pairs]
        mat_a = self.vectorizer.transform(texts_a)
        mat_b = self.vectorizer.transform(texts_b)
        # TF-IDF rows from scikit-learn are L2-normalized by default
        sims = np.asarray(mat_a.multiply(mat_b).sum(axis=1)).ravel()
        return [float(x) for x in sims]


def score_embedding_pairs(
    pairs: Sequence[dict],
    embedder,
    batch_size: int = 64,
) -> list[float]:
    """Compute cosine similarity for pairs using an embedder with .embed_texts()."""
    if not pairs:
        return []
    unique_texts: dict[str, str] = {}
    for p in pairs:
        unique_texts[p["post_a_id"]] = p["post_a"]["clean_text"]
        unique_texts[p["post_b_id"]] = p["post_b"]["clean_text"]

    ids = list(unique_texts.keys())
    vectors = embedder.embed_texts([unique_texts[qid] for qid in ids], batch_size=batch_size)
    vec_map = {qid: vec for qid, vec in zip(ids, vectors, strict=True)}

    scores: list[float] = []
    for p in pairs:
        va = vec_map[p["post_a_id"]]
        vb = vec_map[p["post_b_id"]]
        scores.append(float(np.dot(va, vb)))
    return scores
