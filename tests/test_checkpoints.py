import numpy as np

from python.algorithms import PCASVD
from python.experiments.checkpoints import read_checkpoint, write_checkpoint


def test_checkpoint_requires_matching_identity_and_complete_repetitions(tmp_path):
    identity = dict(k=1, n=3, d=2, dtype="float64", method="SVD", runtime="Python",
                    matrix_sha256="actual", protocol_version="v2", run_id="first", execution_order=1)
    model = PCASVD(1).fit(np.array([[0., 1.], [1., 3.], [2., 4.]]))
    path = tmp_path / "checkpoint.json.gz"
    write_checkpoint(path, identity, dict(identity, status="ok"), [dict(repetition=1, fit_s=.1)], [], model, [])
    record, restored = read_checkpoint(path, dict(identity, run_id="second"), 1, ("fit_s",), False)
    assert record["row"]["run_id"] == "first"
    np.testing.assert_array_equal(restored.components_, model.components_)
    assert read_checkpoint(path, dict(identity, matrix_sha256="other"), 1, ("fit_s",), False) is None
    assert read_checkpoint(path, identity, 2, ("fit_s",), False) is None
    assert read_checkpoint(path, identity, 1, ("fit_s",), True) is None
