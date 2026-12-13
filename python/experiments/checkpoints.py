"""Atomic per-method checkpoints for the comparative numerical runner."""
import gzip
import hashlib
import json
import logging
from pathlib import Path
from uuid import uuid4

import numpy as np
from threadpoolctl import threadpool_info

from python.algorithms import PCACovariance, PCASVD
from python.utils.result_manager import write_json

MODEL_FIELDS = ("mean_", "components_", "raw_eigenvalues_", "eigenvalues_",
                "explained_variance_", "explained_variance_ratio_")


def fingerprint(run_metadata, session):
    root = Path(__file__).resolve().parents[2]
    sources = sorted([*root.glob("python/**/*.py"), *root.glob("matlab/**/*.m"), root / "main.py"])
    python = {key: run_metadata[key] for key in
              ("platform", "processor", "machine", "physical_cores", "logical_cores", "python", "packages")}
    python["backends"] = [dict((k, v) for k, v in pool.items() if k != "num_threads")
                          for pool in threadpool_info()]
    matlab = {key: value for key, value in session.metadata.items() if key != "pid"} if session else None
    return dict(python=python, matlab=matlab,
                sources={str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sources})


def signature(identity):
    return {key: value for key, value in identity.items() if key not in {"run_id", "execution_order"}}


def write_checkpoint(path, identity, row, samples, spectra, model, pools):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(uuid4().hex + ".tmp")
    value = dict(identity=signature(identity), row=row, samples=samples, spectra=spectra, pools=pools,
                 model={field: getattr(model, field).tolist() for field in MODEL_FIELDS})
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, default=lambda x: x.item())
    temporary.replace(path)


def read_checkpoint(path, identity, repeats, timing_keys, require_rss):
    if not path.is_file():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            value = json.load(stream)
        row, samples = value["row"], value["samples"]
        if value["identity"] != signature(identity) or any(row.get(k) != v for k,v in signature(identity).items()):
            raise ValueError("configuration or checksum mismatch")
        if (row["status"] != "ok" or len(samples) != repeats
                or sorted(sample["repetition"] for sample in samples) != list(range(1, repeats+1))
                or not all(np.isfinite(sample[k]) and sample[k] >= 0 for sample in samples for k in timing_keys)
                or require_rss and ("rss_peak_bytes" not in row or row.get("rss_status") == "failed")):
            raise ValueError("incomplete observations")
        k, n, d = (identity[key] for key in ("k", "n", "d"))
        model = (PCACovariance if identity["method"] == "EIG" else PCASVD)(k)
        model.n_samples_, model.n_features_, model.n_components_ = n, d, k
        model.dtype_ = np.dtype(identity["dtype"])
        for field in MODEL_FIELDS:
            setattr(model, field, np.asarray(value["model"][field], dtype=model.dtype_))
        if (model.mean_.shape != (d,) or model.components_.shape != (d,k)
                or model.explained_variance_ratio_.shape != (k,)
                or not all(np.isfinite(getattr(model, field)).all() for field in MODEL_FIELDS)):
            raise ValueError("invalid model")
        return value, model
    except (OSError, EOFError, ValueError, TypeError, KeyError) as error:
        logging.warning("Ignoring checkpoint %s: %s", path, error)
        return None
