"""Numerical metrics evaluated with float64 arithmetic."""
import numpy as np
from numpy.typing import NDArray


def reconstruction(x: NDArray, rebuilt: NDArray) -> dict[str, float]:
    """Return MSE, RMSE and centered relative Frobenius error."""
    x = x.astype("float64", copy=False)
    error = x - rebuilt
    mse = float(np.mean(error**2))
    shifted = x - x[0]
    denominator = np.linalg.norm(shifted - shifted.mean(axis=0))
    numerator = np.linalg.norm(error)
    relative = numerator / denominator if denominator else (0 if not numerator else np.inf)
    return dict(mse=mse, rmse=np.sqrt(mse), relative_error=relative)


def subspace(a: NDArray, b: NDArray) -> float:
    """Return the Frobenius distance between orthogonal projectors."""
    a, b = a.astype("float64"), b.astype("float64")
    return float(np.linalg.norm(a @ a.T - b @ b.T))


def orthogonality(vectors: NDArray) -> float:
    """Measure deviation from an orthonormal basis."""
    vectors = vectors.astype("float64")
    return float(np.linalg.norm(vectors.T @ vectors - np.eye(vectors.shape[1])))


def spectrum_errors(values: NDArray, reference: NDArray, tail: int | None = None) -> dict:
    """Compare equally indexed eigenvalues above a float64 relative floor."""
    delta = np.abs(values - reference)
    valid = np.abs(reference) > np.finfo("float64").eps * len(reference) * np.max(np.abs(reference))
    if tail is not None:
        delta, valid, reference = delta[-tail:], valid[-tail:], reference[-tail:]
    return dict(eigen_abs_max=float(delta.max()),
                eigen_rel_max=float((delta[valid] / np.abs(reference[valid])).max()) if valid.any() else None)


def storage(x: NDArray, z: NDArray, components: NDArray, mean: NDArray) -> dict:
    """Report uncompressed array payload sizes and dimensional compression."""
    total = z.nbytes + components.nbytes + mean.nbytes
    return dict(original_bytes=x.nbytes, reduced_bytes=z.nbytes,
                components_bytes=components.nbytes, mean_bytes=mean.nbytes,
                total_bytes=total, storage_reduction_pct=100 * (1 - total / x.nbytes),
                compression=x.shape[1] / z.shape[1],
                reduction_pct=100 * (1 - z.shape[1] / x.shape[1]))
