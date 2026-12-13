"""Relevance, overlap and similarity distortion metrics."""
import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata


def relevance(documents: list[str], qrels: dict[str, int], cutoff: int) -> dict[str, float]:
    """Calculate metrics for a query with at least one positive judgment."""
    positives = [value for value in qrels.values() if value > 0]
    if not positives:
        raise ValueError("Query has no positively judged documents")
    gains = np.maximum(0, [qrels.get(doc, 0) for doc in documents[:cutoff]])
    discount = np.log2(np.arange(cutoff) + 2)
    ideal = np.asarray(sorted(positives, reverse=True)[:cutoff], dtype=float)
    dcg = np.sum((2.0**gains - 1) / discount[:len(gains)])
    idcg = np.sum((2.0**ideal - 1) / discount[:len(ideal)])
    positions = np.flatnonzero(gains)
    return dict(recall=len(positions) / len(positives), ndcg=float(dcg / idcg),
                mrr=1 / (int(positions[0]) + 1) if positions.size else 0.0)


def overlap(left: list[str], right: list[str], cutoff: int) -> float:
    """Measure the fraction of shared top documents."""
    count = min(cutoff, len(left), len(right))
    return len(set(left[:count]) & set(right[:count])) / count if count else 0.0


def distortion(before: NDArray, after: NDArray) -> dict:
    """Measure similarity errors and correlations on paired observations."""
    def correlation(a, b):
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    delta = before.astype("float64") - after
    return dict(cosine_mae=float(np.mean(np.abs(delta))), cosine_rmse=float(np.sqrt(np.mean(delta**2))),
                cosine_pearson=correlation(before, after),
                cosine_spearman=correlation(rankdata(before), rankdata(after)))
