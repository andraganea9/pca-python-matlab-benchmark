import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from python.algorithms import PCACovariance, PCAReference, PCASVD
from python.evaluation.numerical_metrics import orthogonality, reconstruction, subspace


@pytest.mark.parametrize("solver", [PCACovariance, PCASVD, PCAReference])
@pytest.mark.parametrize("dtype,tol", [("float32", 2e-5), ("float64", 1e-12)])
def test_rank_one_and_projection(solver, dtype, tol):
    x = np.arange(1, 6, dtype=dtype)[:, None] * np.array([2, 1], dtype=dtype)
    model = solver(1)
    z = model.fit_transform(x)
    assert z.dtype == x.dtype
    np.testing.assert_allclose(model.eigenvalues_, [12.5, 0], atol=tol)
    np.testing.assert_allclose(model.explained_variance_ratio_, [1], atol=tol)
    np.testing.assert_allclose(model.inverse_transform(z), x, atol=tol)
    np.testing.assert_allclose(model.transform(x[:2] + 1), (x[:2] + 1 - model.mean_) @ model.components_)
    assert orthogonality(model.components_) < tol


@pytest.mark.parametrize("shape,ks", [((1000, 384), (1, 24, 128)), ((12, 31), (1, 8, 12)), ((8, 2), (1, 2))])
def test_reference_agreement(shape, ks):
    x = np.random.default_rng(42).standard_normal(shape)
    with threadpool_limits(1):
        for k in ks:
            ref = PCAReference(k).fit(x)
            for cls in (PCACovariance, PCASVD):
                model = cls(k).fit(x)
                identifiable = min(k, shape[0] - 1)
                assert subspace(model.components_[:, :identifiable],
                                ref.components_[:, :identifiable]) < 1e-8
                np.testing.assert_allclose(model.explained_variance_ratio_, ref.explained_variance_ratio_, atol=1e-12)
                assert np.all(np.diff(model.eigenvalues_) <= 0)
                assert np.all(np.diff(np.cumsum(model.explained_variance_ratio_)) >= 0)
                if shape == (8, 2) and k == 1:
                    assert reconstruction(x, model.inverse_transform(model.transform(x)))["mse"] > 0


@pytest.mark.parametrize("solver", [PCACovariance, PCASVD, PCAReference])
def test_constant_and_invalid(solver):
    x = np.full((16, 5), 0.1, dtype="float32")
    model = solver(2)
    with pytest.raises(RuntimeError):
        model.transform(x)
    np.testing.assert_array_equal(model.fit(x).explained_variance_ratio_, [0, 0])
    np.testing.assert_array_equal(model.inverse_transform(model.transform(x)), x)
    for invalid in [x[0], x[:1], x * np.nan, np.full_like(x, np.inf)]:
        with pytest.raises(ValueError):
            model.fit(invalid)
    for k in [0, 6, True, 1.5]:
        with pytest.raises(ValueError):
            solver(k).fit(x)
    with pytest.raises(TypeError):
        model.fit(x.astype(int))
    with pytest.raises(ValueError):
        model.transform(x[:, :2])
