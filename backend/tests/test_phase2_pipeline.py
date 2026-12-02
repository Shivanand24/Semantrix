"""Unit tests for Phase 2 normalization, TF-IDF baseline, threshold sweep, and Qdrant point IDs."""

import numpy as np

from semantrix_core.baselines import (
    TfidfDuplicateScorer,
    compute_pairwise_metrics,
    score_embedding_pairs,
    sweep_thresholds,
)
from semantrix_core.embedder import l2_normalize
from semantrix_core.vector_store import deterministic_point_id


def test_l2_normalize_handles_1d_2d_and_zero() -> None:
    v1 = l2_normalize(np.array([3.0, 4.0], dtype=np.float32))
    assert np.isclose(np.linalg.norm(v1), 1.0)

    v_zero = l2_normalize(np.array([0.0, 0.0], dtype=np.float32))
    assert np.allclose(v_zero, [0.0, 0.0])

    mat = l2_normalize(np.array([[1.0, 1.0], [0.0, 5.0]], dtype=np.float32))
    assert np.allclose(np.linalg.norm(mat, axis=1), [1.0, 1.0])


def test_tfidf_scorer_and_threshold_sweep() -> None:
    corpus = [
        "How to enable dark mode in IDE settings",
        "Turn on dark theme in editor preferences",
        "How to disable dark mode in IDE settings",
        "Best database schema for financial ledger transactions",
    ]
    pairs = [
        {
            "post_a_id": "1",
            "post_b_id": "2",
            "label": 1,
            "pair_type": "duplicate",
            "flags": [],
            "post_a": {"clean_text": corpus[0]},
            "post_b": {"clean_text": corpus[1]},
        },
        {
            "post_a_id": "1",
            "post_b_id": "3",
            "label": 0,
            "pair_type": "hard_negative",
            "flags": ["opposite_intent"],
            "post_a": {"clean_text": corpus[0]},
            "post_b": {"clean_text": corpus[2]},
        },
        {
            "post_a_id": "1",
            "post_b_id": "4",
            "label": 0,
            "pair_type": "random_negative",
            "flags": [],
            "post_a": {"clean_text": corpus[0]},
            "post_b": {"clean_text": corpus[3]},
        },
    ]

    scorer = TfidfDuplicateScorer(min_df=1).fit(corpus)
    scores = scorer.score_pairs(pairs)
    assert len(scores) == 3
    assert scores[0] > scores[2]

    best, curve = sweep_thresholds(scores, pairs, thresholds=[0.1, 0.5, 0.9])
    assert len(curve) == 3
    m = compute_pairwise_metrics([0.9, 0.2, 0.1], pairs, threshold=0.5)
    assert m.f1 == 1.0
    assert m.hard_negative_fpr == 0.0
    assert m.opposite_intent_fpr == 0.0


def test_score_embedding_pairs_and_deterministic_id() -> None:
    class _FakeEmbedder:
        def embed_texts(self, texts, batch_size=64):
            vecs = []
            for t in texts:
                if "dark" in t:
                    vecs.append([1.0, 0.0])
                else:
                    vecs.append([0.0, 1.0])
            return l2_normalize(np.array(vecs, dtype=np.float32))

    pairs = [
        {
            "post_a_id": "a",
            "post_b_id": "b",
            "label": 1,
            "pair_type": "duplicate",
            "flags": [],
            "post_a": {"clean_text": "dark mode"},
            "post_b": {"clean_text": "dark theme"},
        },
        {
            "post_a_id": "a",
            "post_b_id": "c",
            "label": 0,
            "pair_type": "random_negative",
            "flags": [],
            "post_a": {"clean_text": "dark mode"},
            "post_b": {"clean_text": "sql ledger"},
        },
    ]
    scores = score_embedding_pairs(pairs, _FakeEmbedder())
    assert np.isclose(scores[0], 1.0)
    assert np.isclose(scores[1], 0.0)
    assert deterministic_point_id("record", "42") == deterministic_point_id("record", "42")
    assert deterministic_point_id("record", "42") != deterministic_point_id("record", "43")
