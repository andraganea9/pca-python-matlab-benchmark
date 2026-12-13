"""Seeded synthetic matrices with configurable spectral structure."""
import numpy as np
from numpy.typing import NDArray


def generate(n: int, d: int, *, kind: str = "gaussian", seed: int = 42,
             rank: int | None = None, condition: float = 1.0, noise: float = 0.05,
             dtype: str = "float64") -> NDArray:
    """Generate observations in float64 before applying the requested precision."""
    if n < 2 or d < 1 or dtype not in {"float32", "float64"}:
        raise ValueError("Invalid shape or precision")
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.standard_normal((n, d)).astype(dtype, copy=False)
    maximum = min(n - 1, d)
    r = maximum if rank is None else rank
    if not 1 <= r <= maximum:
        raise ValueError("Rank must be between 1 and min(N - 1, D)")
    if kind == "latent":
        if not np.isfinite(noise) or noise < 0:
            raise ValueError("Noise must be finite and nonnegative")
        x = rng.standard_normal((n, r)) @ rng.standard_normal((r, d))
        x += noise * rng.standard_normal((n, d))
    elif kind in {"rank", "conditioned"}:
        if not np.isfinite(condition) or condition < 1 or (r == 1 and condition != 1):
            raise ValueError("Condition must be finite and attainable")
        left = rng.standard_normal((n, r))
        left -= left.mean(axis=0)
        u = np.linalg.qr(left, mode="reduced")[0]
        v = np.linalg.qr(rng.standard_normal((d, r)), mode="reduced")[0]
        x = (u * np.geomspace(1, 1 / condition, r)) @ v.T
    else:
        raise ValueError(f"Unknown matrix generator: {kind}")
    return x.astype(dtype, copy=False)


def conditioning(x: NDArray, rank: int, target: float) -> dict:
    """Measure the spectrum after centering in input precision."""
    centered = (x - x.mean(axis=0)).astype("float64")
    singular = np.linalg.svd(centered, compute_uv=False)
    effective = float(singular[0] / singular[rank - 1]) if singular[rank - 1] else None
    numeric_rank = int(np.count_nonzero(singular > singular[0] * np.finfo(x.dtype).eps * max(x.shape)))
    return dict(condition_target=target, condition_effective=effective,
                condition_covariance_theoretical=effective**2 if effective and rank == x.shape[1] else None,
                rank_numeric=numeric_rank,
                condition_resolved=effective is not None and abs(effective / target - 1) <= 0.05
                and numeric_rank >= rank)
