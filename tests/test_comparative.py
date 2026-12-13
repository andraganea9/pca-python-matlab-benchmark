import numpy as np

from python.algorithms import PCACovariance, PCASVD
from python.experiments.comparative import comparison
from python.utils.comparative_reporting import matched, per_query_intervals


def test_equivalence_handles_sign_and_undefined_cutoff():
    x = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    ref = PCASVD(1).fit(x)
    eig = PCACovariance(1).fit(x)
    eig.components_ = -eig.components_
    result = comparison(eig, ref, x, ref)
    assert result["passed"] and not result["identifiable"]
    assert result["projector_error"] is None
    ref = PCASVD(2).fit(x)
    eig = PCACovariance(2).fit(x)
    eig.components_ = -eig.components_
    result = comparison(eig, ref, x, ref)
    assert result["passed"] and result["identifiable"]
    assert result["projector_error"] < 1e-14


def test_comparison_requires_matching_input_and_protocol():
    base = dict(status="ok", runtime="Python", matrix_sha256="actual", protocol_version="v2")
    matlab = dict(base, runtime="MATLAB")
    assert len(list(matched([base, matlab]))) == 1
    assert list(matched([base, dict(matlab, matrix_sha256="different")])) == []
    assert list(matched([base, dict(matlab, protocol_version="v1")])) == []
    assert list(matched([base, dict(matlab, status="failed")])) == []


def test_bootstrap_is_paired_by_id():
    base = dict(status="ok", matrix_sha256="actual", protocol_version="v2", method="SVD")
    rows = [dict(base, runtime=runtime, query=query, ndcg_at_10=score)
            for runtime, query, score in (("Python", "10", .25), ("Python", "2", .5),
                                          ("MATLAB", "2", .75), ("MATLAB", "10", .5))]
    result, = per_query_intervals(rows)
    assert result["queries"] == 2
    assert result["difference"] == result["ci_low"] == result["ci_high"] == .25
