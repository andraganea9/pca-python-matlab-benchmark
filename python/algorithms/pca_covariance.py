"""PCA computed by symmetric eigendecomposition."""
import numpy as np
from numpy.typing import NDArray

from .common import PCA


class PCACovariance(PCA):
    """Solve the feature-space covariance eigenproblem."""

    def _solve(self, x: NDArray, original: NDArray, k: int) -> tuple[NDArray, NDArray, NDArray]:
        covariance = (x.T @ x) / (len(x) - 1)
        values, vectors = np.linalg.eigh(covariance)
        raw = values[::-1].copy()
        tolerance = np.finfo(x.dtype).eps * max(x.shape) * np.max(np.abs(raw))
        corrected = np.where((raw < 0) & (raw >= -tolerance), 0, raw)
        return vectors[:, ::-1][:, :k], corrected, raw
