import numpy as np
from scipy.io import loadmat

from python.algorithms import PCACovariance, PCASVD
from python.datasets.export_data import export_matrix
from python.datasets.synthetic_generator import conditioning, generate
from python.evaluation.numerical_metrics import spectrum_errors


def test_rank_and_export(tmp_path):
    x = generate(32, 12, kind="rank", rank=4)
    np.testing.assert_array_equal(x, generate(32, 12, kind="rank", rank=4))
    assert np.linalg.matrix_rank(x) == 4
    model = PCASVD(4).fit(x)
    np.testing.assert_allclose(model.inverse_transform(model.transform(x)), x, atol=1e-14)
    export_matrix(tmp_path / "matrix", x, {"seed": 42, "rank": 4})
    np.testing.assert_array_equal(x, loadmat(tmp_path / "matrix.mat")["X"])
    np.testing.assert_array_equal(x, np.load(tmp_path / "matrix.npy"))


def test_conditioned_float64():
    x = generate(64, 12, kind="conditioned", condition=1e6)
    assert conditioning(x, 12, 1e6)["condition_resolved"]


def test_conditioned_float32_tail():
    x = generate(64, 12, kind="conditioned", condition=1e8, dtype="float32")
    ref = PCASVD().fit(x.astype("float64")).eigenvalues_
    svd = spectrum_errors(PCASVD().fit(x).eigenvalues_, ref)
    eig = spectrum_errors(PCACovariance().fit(x).raw_eigenvalues_, ref)
    assert svd["eigen_rel_max"] < eig["eigen_rel_max"]
    assert not conditioning(x, 12, 1e8)["condition_resolved"]
