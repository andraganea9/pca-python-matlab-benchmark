"""Timing and process RSS primitives."""
from time import perf_counter_ns
from typing import Callable, TypeVar

import numpy as np

T = TypeVar("T")


def timed(operation: Callable[[], T]) -> tuple[T, float]:
    """Return a result and wall clock duration in seconds."""
    start = perf_counter_ns()
    result = operation()
    return result, (perf_counter_ns() - start) / 1e9


def summary(values: list[float]) -> dict[str, float]:
    """Aggregate all observations with sample standard deviation."""
    x = np.asarray(values)
    q25, median, q75 = np.percentile(x, [25, 50, 75])
    return dict(mean=float(x.mean()), median=float(median), std=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                min=float(x.min()), max=float(x.max()), p25=float(q25), p75=float(q75))


def estimated_bytes(n: int, d: int, k: int) -> int:
    """Budget float64 reference, persistent inputs, outputs and solver workspaces."""
    r = min(n, d)
    return 8 * (8*n*d + 5*d*d + 4*(n+d)*r + 4*n*k)
