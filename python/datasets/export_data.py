"""Exchange identical matrices and provenance with MATLAB."""
import hashlib
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def export_matrix(path: Path, x: NDArray, metadata: dict) -> None:
    """Write NumPy and MATLAB matrices with a canonical payload checksum."""
    from scipy.io import savemat

    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("<"))
    details = dict(metadata, shape=list(x.shape), dtype=x.dtype.name,
                   checksum_sha256=hashlib.sha256(memoryview(data).cast("B")).hexdigest(),
                   checksum_layout="row-major little-endian")
    np.save(path.with_suffix(".npy"), x, allow_pickle=False)
    savemat(path.with_suffix(".mat"), {"X": x}, do_compression=True)
    path.with_suffix(".json").write_text(json.dumps(details, indent=2, allow_nan=False), encoding="utf-8")


def export_profile(config: dict, output: Path = Path("data/shared"), *,
                   selected=None, include_semantic: bool = True) -> Path:
    """Export one matrix per unique input and map every case to its matrix."""
    from dataclasses import asdict
    from scipy.io import loadmat
    from threadpoolctl import threadpool_limits

    from python.datasets.synthetic_generator import conditioning
    from python.evaluation.performance_metrics import estimated_bytes
    from python.experiments.run_experiments import cases
    from python.utils.result_manager import write_json

    manifest = []
    exported = set()
    with threadpool_limits(1):
        for case in cases(config) if selected is None else selected:
            entry = asdict(case)
            if estimated_bytes(case.n, case.d, case.k) > config["memory_limit_mib"] * 2**20:
                manifest.append(dict(entry, status="skipped", reason="Estimated workspace exceeds profile budget"))
                continue
            seed = 42 if case.example else config["seed"]
            condition_id = format(case.condition, ".17g").replace(".", "p")
            identity = f"{case.kind}-{case.n}x{case.d}-{case.dtype}-{condition_id}-seed{seed}"
            if case.example:
                identity = f"{case.example}-{identity}"
            path = output / identity
            if identity not in exported:
                metadata = dict(seed=seed, generator=case.example or case.kind,
                                parameters=dict(n=case.n, d=case.d, dtype=case.dtype))
                if selected is not None:
                    metadata["rng"] = "NumPy default_rng / PCG64 (fixed literals where applicable)"
                if case.kind == "latent":
                    metadata["parameters"].update(rank=min(12, case.n-1, case.d), noise=0.05)
                if case.kind == "conditioned":
                    metadata["parameters"]["condition"] = case.condition
                cached = all(path.with_suffix(suffix).is_file() for suffix in (".npy", ".mat", ".json"))
                if cached:
                    old = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
                    data = np.load(path.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
                    canonical = np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))
                    checksum = hashlib.sha256(memoryview(canonical).cast("B")).hexdigest()
                    cached = (data.shape == (case.n, case.d) and data.dtype.name == case.dtype
                              and old.get("checksum_sha256") == checksum
                              and all(old.get(key) == value for key, value in metadata.items()))
                    if cached:
                        exchanged = loadmat(path.with_suffix(".mat"), variable_names=["X"], mat_dtype=True)["X"]
                        payload = np.ascontiguousarray(exchanged, dtype=exchanged.dtype.newbyteorder("<"))
                        cached = (exchanged.shape == data.shape and exchanged.dtype.name == data.dtype.name
                                  and hashlib.sha256(memoryview(payload).cast("B")).hexdigest() == checksum)
                if not cached:
                    x = case.data(config["seed"])
                    if case.kind == "conditioned":
                        rank = min(case.n-1, case.d)
                        metadata.update(rank_target=rank, **conditioning(x, rank, case.condition))
                        if selected is not None:
                            metadata["theoretical_eigenvalues"] = (
                                np.geomspace(1, 1 / case.condition, rank)**2 / (case.n - 1)
                            ).tolist()
                    export_matrix(path, x, metadata)
                exported.add(identity)
            manifest.append(dict(entry, matrix=path.with_suffix(".mat").name, seed=seed, status="ok"))
    write_json(output / "manifest.json", dict(config=config, cases=manifest))
    cache = Path("data/embeddings")
    if include_semantic and (cache / "embedding_metadata.json").is_file():
        from scipy.io import savemat

        from python.datasets.embedding_generator import FILES
        from python.datasets.scifact_loader import digest

        metadata = json.loads((cache / "embedding_metadata.json").read_text(encoding="utf-8"))
        for file in FILES:
            if digest(cache / file) != metadata["files"][file]:
                raise ValueError(f"Invalid semantic cache artifact: {file}")
        values = {Path(file).stem: np.load(cache / file, allow_pickle=False) for file in FILES[:2]}
        values.update({Path(file).stem: np.asarray(json.loads((cache / file).read_text(encoding="utf-8")), dtype=object)
                       for file in FILES[2:4]})
        values["qrels_json"] = (cache / "qrels.json").read_text(encoding="utf-8")
        values["embedding_metadata_json"] = json.dumps(metadata)
        savemat(output / "scifact_embeddings.mat", values, do_compression=True, oned_as="column")
    return output
