from __future__ import annotations

from dataclasses import dataclass

import numpy as np


METRIC_NAMES = ("mrr", "top1", "top5", "top10")


@dataclass(frozen=True)
class RetrievalMetrics:
    mrr: float
    top1: float
    top5: float
    top10: float

    def as_dict(self) -> dict[str, float]:
        return {name: float(getattr(self, name)) for name in METRIC_NAMES}


def conservative_ranks(scores: np.ndarray) -> np.ndarray:
    matrix = np.asarray(scores)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Retrieval score matrix must be square, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise FloatingPointError("Non-finite retrieval score")
    diagonal = np.diag(matrix)
    # Correct item is excluded; every tied non-correct gallery item counts ahead.
    return 1 + (matrix >= diagonal[:, None]).sum(axis=1) - 1


def retrieval_metrics(scores: np.ndarray) -> RetrievalMetrics:
    ranks = conservative_ranks(scores)
    return RetrievalMetrics(
        mrr=float(np.mean(1.0 / ranks)),
        top1=float(np.mean(ranks <= 1)),
        top5=float(np.mean(ranks <= 5)),
        top10=float(np.mean(ranks <= 10)),
    )


def normalized_score(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left64 = np.asarray(left, dtype=np.float64)
    right64 = np.asarray(right, dtype=np.float64)
    left64 /= np.maximum(np.linalg.norm(left64, axis=-1, keepdims=True), 1e-12)
    right64 /= np.maximum(np.linalg.norm(right64, axis=-1, keepdims=True), 1e-12)
    scores = left64 @ right64.T
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite normalized score")
    return scores.astype(np.float32)
