"""Shared PCA API using column-oriented components (features × components)."""
from abc import ABC, abstractmethod
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray


def matrix(value: ArrayLike, columns: int | None = None) -> NDArray:
    """Validate a finite matrix without promoting its precision."""
    x = np.asarray(value)
    if x.ndim != 2 or not x.shape[1] or (columns is not None and x.shape[1] != columns):
        raise ValueError("Invalid matrix shape")
    if x.dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise TypeError("Expected float32 or float64")
    if not np.isfinite(x).all():
        raise ValueError("Matrix contains NaN or Inf")
    return x


class PCA(ABC):
    """Fit centered PCA using a solver supplied by a subclass."""

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components

    @abstractmethod
    def _solve(self, x: NDArray, original: NDArray, k: int) -> tuple[NDArray, NDArray, NDArray]:
        """Return components, corrected spectrum and raw spectrum."""

    def _fit(self, value: ArrayLike) -> NDArray:
        x = matrix(value)
        n, d = x.shape
        k = min(n, d) if self.n_components is None else self.n_components
        if n < 2 or isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= min(n, d):
            raise ValueError("Expected at least two rows and 1 <= n_components <= min(N, D)")
        # Use the exact value for constant columns, avoiding summation drift.
        mean = x.mean(axis=0)
        constant = (x == x[0]).all(axis=0)
        mean[constant] = x[0, constant]
        centered = x - mean
        vectors, spectrum, raw = self._solve(centered, x, k)
        total = np.einsum("ij,ij->", centered, centered) / (n - 1)
        self.mean_ = mean
        self.components_ = vectors.copy()
        self.raw_eigenvalues_ = raw
        self.eigenvalues_ = spectrum
        self.explained_variance_ = spectrum[:k].copy()
        self.explained_variance_ratio_ = spectrum[:k] / total if total else np.zeros(k, dtype=x.dtype)
        self.n_samples_, self.n_features_, self.n_components_, self.dtype_ = n, d, k, x.dtype
        return centered

    def fit(self, x: ArrayLike) -> Self:
        """Fit PCA and return this estimator."""
        self._fit(x)
        return self

    def fit_transform(self, x: ArrayLike) -> NDArray:
        """Fit PCA and explicitly project observations."""
        return self._fit(x) @ self.components_

    def _check(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("Fit PCA before projecting or reconstructing")

    def transform(self, x: ArrayLike) -> NDArray:
        """Project observations using the training mean and basis."""
        self._check()
        return (matrix(x, self.n_features_).astype(self.dtype_, copy=False) - self.mean_) @ self.components_

    def inverse_transform(self, z: ArrayLike) -> NDArray:
        """Reconstruct observations from PCA scores."""
        self._check()
        return matrix(z, self.n_components_).astype(self.dtype_, copy=False) @ self.components_.T + self.mean_
