from __future__ import annotations

import numpy as np

from .upstream_contract import N_OFFICIAL


METRIC_NAMES = ("mrr", "top1", "top5", "top10")


def conservative_target_ranks(scores: np.ndarray) -> np.ndarray:
    """Return the frozen benchmark's 1-based target ranks."""
    values = np.asarray(scores, dtype=np.float32)
    if values.shape != (N_OFFICIAL, N_OFFICIAL) or not np.isfinite(values).all():
        raise ValueError(f"invalid score matrix: {values.shape}/{values.dtype}")
    diagonal = np.diag(values)
    return np.sum(values >= diagonal[:, None], axis=1, dtype=np.int64)


def native_retrieval_metrics(scores: np.ndarray) -> dict[str, float]:
    values = np.asarray(scores, dtype=np.float32)
    if values.shape != (N_OFFICIAL, N_OFFICIAL) or not np.isfinite(values).all():
        raise ValueError(f"invalid score matrix: {values.shape}/{values.dtype}")
    # Preserve the frozen benchmark's conservative target-tie convention.
    ranks = conservative_target_ranks(values)
    return {
        "mrr": float(np.mean(1.0 / ranks, dtype=np.float64)),
        "top1": float(np.mean(ranks <= 1, dtype=np.float64)),
        "top5": float(np.mean(ranks <= 5, dtype=np.float64)),
        "top10": float(np.mean(ranks <= 10, dtype=np.float64)),
    }


def metrics_close(left: dict[str, float], right: dict[str, float], *, atol: float = 1e-12) -> bool:
    return all(
        name in left
        and name in right
        and np.isclose(float(left[name]), float(right[name]), rtol=0.0, atol=atol)
        for name in set(left) & set(right)
    )
