"""Scikit-learn full solver adapted to the common PCA interface."""
import warnings

import numpy as np
from numpy.typing import NDArray

from .common import PCA


class PCAReference(PCA):
    """Provide an independent full-SVD implementation for validation."""

    def _solve(self, x: NDArray, original: NDArray, k: int) -> tuple[NDArray, NDArray, NDArray]:
        from sklearn.decomposition import PCA as SklearnPCA

        with warnings.catch_warnings():
            if not np.any(x):
                warnings.filterwarnings("ignore", "invalid value encountered in divide", RuntimeWarning)
            model = SklearnPCA(n_components=min(x.shape), svd_solver="full").fit(original)
        values = model.explained_variance_.copy()
        spectrum = values if np.any(x) else np.zeros_like(values)
        return model.components_[:k].T, spectrum, values
