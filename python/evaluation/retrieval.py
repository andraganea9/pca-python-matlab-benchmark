"""Exhaustive cosine retrieval and stage-level timing."""
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from python.evaluation.performance_metrics import timed


def normalize(x: NDArray) -> NDArray:
    """L2-normalize rows while preserving zero vectors."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norms, out=np.zeros_like(x), where=norms != 0)


def top_indices(scores: NDArray, cutoff: int) -> NDArray:
    """Return top columns, breaking ties by pre-sorted document ID."""
    return np.argsort(-scores, axis=1, kind="stable")[:, :cutoff]


def search(q: NDArray, corpus: NDArray, cutoff: int,
           project: Callable[[NDArray], NDArray]) -> tuple[NDArray, dict]:
    """Measure projection, normalization, similarities and ranking."""
    def pipeline():
        projected, projection = timed(lambda: project(q))
        unit, normalization = timed(lambda: normalize(projected))
        scores, similarity = timed(lambda: unit @ corpus.T)
        ranked, selection = timed(lambda: top_indices(scores, cutoff))
        return ranked, dict(projection_s=projection, normalization_s=normalization,
                            similarity_s=similarity, selection_s=selection)

    (ranked, durations), total = timed(pipeline)
    return ranked, dict(durations, total_s=total, queries=len(q))
