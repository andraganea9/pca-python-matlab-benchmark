"""PCA computed by economy SVD."""
import numpy as np
from numpy.typing import NDArray

from .common import PCA


class PCASVD(PCA):
    """Extract the right singular vectors of centered observations."""

    def _solve(self, x: NDArray, original: NDArray, k: int) -> tuple[NDArray, NDArray, NDArray]:
        _, singular, vt = np.linalg.svd(x, full_matrices=False)
        values = singular**2 / (len(x) - 1)
        return vt[:k].T, values, values.copy()
