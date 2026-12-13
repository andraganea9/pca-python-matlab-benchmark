"""Deterministic validation inputs shared with the report."""
import numpy as np


def validation_cases() -> dict:
    """Return small examples and a reproducible 384-feature matrix."""
    rng = np.random.default_rng(42)
    return {
        "perfect": (np.array([[2, 1], [4, 2], [6, 3], [8, 4], [10, 5]], dtype=float), [1]),
        "imperfect": (np.array([[2, 1], [4, 3], [6, 2], [8, 5], [10, 4]], dtype=float), [1]),
        "multidimensional": (rng.standard_normal((1000, 384)), [16, 64, 128]),
        "constant": (np.full((12, 4), 0.1), [1]),
        "rank_deficient": (rng.standard_normal((30, 2)) @ rng.standard_normal((2, 8)), [2]),
        "wide": (rng.standard_normal((12, 32)), [4, 12]),
    }
