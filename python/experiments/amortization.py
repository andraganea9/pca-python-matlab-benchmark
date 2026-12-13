"""Break-even and Pareto selection using measured latencies."""
from math import ceil


def break_even(original_preparation: float, reduced_preparation: float,
               original_query: float, reduced_query: float) -> int | None:
    """Return the eventual query threshold, or None without eventual savings."""
    cost = reduced_preparation - original_preparation
    saving = original_query - reduced_query
    if saving > 0:
        return max(0, ceil(cost / saving))
    return 0 if saving == 0 and cost <= 0 else None


def pareto(rows: list[dict]) -> list[dict]:
    """Return undominated rows in quality, latency and storage."""
    def objectives(row):
        return -row["ndcg_at_10"], row["latency_median_s"], row["total_bytes"]

    return [row for row in rows if not any(
        all(a <= b for a, b in zip(objectives(other), objectives(row))) and objectives(other) != objectives(row)
        for other in rows
    )]
