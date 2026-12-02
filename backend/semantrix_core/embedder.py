"""CPU-friendly ONNX embedding wrapper using fastembed with explicit L2 normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from fastembed import TextEmbedding
import numpy as np


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(slots=True)
class TruncationReport:
    """Summary of token length and silent-truncation rates for a text sample."""

    sample_size: int
    max_tokens_limit: int
    p50_tokens: int
    p95_tokens: int
    max_observed_tokens: int
    pct_exceeding_256: float
    pct_exceeding_512: float


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vectors (safe for zero vectors)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0)
    return arr / norms


class FastEmbedder:
    """Thin wrapper over fastembed.TextEmbedding with L2 normalization and token inspection."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, threads: int | None = None) -> None:
        self.model_name = model_name
        kwargs = {"threads": threads} if threads is not None else {}
        self._model = TextEmbedding(model_name=model_name, **kwargs)

    @property
    def dimension(self) -> int:
        """Return embedding vector dimension."""
        return int(self._model.embedding_size)

    def embed_texts(self, texts: Sequence[str] | Iterable[str], batch_size: int = 64) -> np.ndarray:
        """Embed texts into L2-normalized float32 numpy array of shape (N, dim)."""
        text_list = list(texts)
        if not text_list:
            return np.zeros((0, self.dimension), dtype=np.float32)
        raw = np.vstack(list(self._model.embed(text_list, batch_size=batch_size)))
        return l2_normalize(raw)

    def inspect_truncation(self, texts: Sequence[str], max_tokens_limit: int = 512) -> TruncationReport:
        """Count true unpadded/untruncated token lengths using a cloned tokenizer."""
        tokenizer = getattr(getattr(self._model, "model", None), "tokenizer", None)
        if tokenizer is None:
            lengths = [len(t.split()) for t in texts]
        else:
            from tokenizers import Tokenizer

            raw_tok = Tokenizer.from_str(tokenizer.to_str())
            raw_tok.no_truncation()
            raw_tok.no_padding()
            lengths = [len(enc.ids) for enc in raw_tok.encode_batch(list(texts))]

        if not lengths:
            return TruncationReport(0, max_tokens_limit, 0, 0, 0, 0.0, 0.0)

        arr = np.array(lengths, dtype=np.int32)
        return TruncationReport(
            sample_size=len(lengths),
            max_tokens_limit=max_tokens_limit,
            p50_tokens=int(np.percentile(arr, 50)),
            p95_tokens=int(np.percentile(arr, 95)),
            max_observed_tokens=int(np.max(arr)),
            pct_exceeding_256=float(np.mean(arr > 256) * 100.0),
            pct_exceeding_512=float(np.mean(arr > 512) * 100.0),
        )
