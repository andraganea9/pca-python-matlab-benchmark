"""Controlled numerical experiments and isolated per-method RSS measurements."""
from dataclasses import asdict, dataclass
import hashlib
import logging
from multiprocessing import get_context
from pathlib import Path
from time import monotonic

import numpy as np
import psutil
from threadpoolctl import threadpool_info, threadpool_limits

from python.algorithms import PCACovariance, PCAReference, PCASVD
from python.datasets.synthetic_generator import conditioning, generate
from python.evaluation.numerical_metrics import orthogonality, reconstruction, spectrum_errors, storage, subspace
from python.evaluation.performance_metrics import estimated_bytes, summary, timed
from python.experiments.correctness import validation_cases
from python.utils.result_manager import create_run, write_csv, write_json

SOLVERS = {"EIG": PCACovariance, "SVD": PCASVD, "Scikit-learn": PCAReference}


@dataclass(frozen=True)
class Case:
    """Identify a machine-independent experimental configuration."""
    experiment: str
    n: int
    d: int
    k: int
    dtype: str = "float64"
    kind: str = "gaussian"
    condition: float = 1.0
    threads: int = 1
    example: str = ""

    def data(self, seed: int) -> np.ndarray:
        if self.example:
            return validation_cases()[self.example][0]
        return generate(self.n, self.d, kind=self.kind, condition=self.condition,
                        rank=min(12, self.n-1, self.d) if self.kind == "latent" else None,
                        seed=seed, dtype=self.dtype)


def cases(config: dict) -> list[Case]:
    """Expand a profile into numerical and optional threading configurations."""
    threads = config["threads"]
    output = [Case("E1", *x.shape, k, threads=threads, example=name)
              for name, (x, ks) in validation_cases().items() for k in ks]
    output += [Case("E2", n, config["sample_d"], config["sample_k"], threads=threads)
               for n in config["samples"]]
    output += [Case("E3", config["feature_n"], d, config["feature_k"], threads=threads)
               for d in config["features"]]
    output += [Case("E3", n, d, k, threads=threads) for n, d, k in config["wide"]]
    output += [Case("E4", n, config["sample_d"], config["sample_k"], dtype, threads=threads)
               for n in config["precision_n"] for dtype in ("float32", "float64")]
    n, d, k = config["stability"]
    output += [Case("E5", n, d, rank, dtype, "conditioned", target, threads)
               for target in config["conditions"] for dtype in ("float32", "float64")
               for rank in sorted({k, min(n, d)})]
    output += [Case("E6", *config["component_shape"], k, kind=kind, threads=threads)
               for k in config["components"] for kind in ("gaussian", "latent")]
    if config.get("comparative_latent"):
        n, d = config["component_shape"]
        output += [Case("E6", n, d, k, kind="latent", threads=threads)
                   for k in (4, 8, 12) if k <= min(n, d) and k not in config["components"]]
    thread_shape = config.get("thread_shape", [config["feature_n"], config["sample_d"], config["sample_k"]])
    output += [Case("E9", *thread_shape, threads=t)
               for t in (1, 2, 4, 8) if t <= (psutil.cpu_count() or 1)]
    return output


def metrics(x: np.ndarray, model, z: np.ndarray, ref: PCASVD) -> dict:
    """Evaluate the fitted basis outside timed operations."""
    k = model.n_components_
    values = ref.eigenvalues_
    eps = np.finfo(x.dtype).eps * max(x.shape)
    unique = k == x.shape[1] or (k < len(values) and values[k-1] - values[k] > eps * values[0])
    raw = model.raw_eigenvalues_
    cutoff = eps * np.max(np.abs(raw))
    ratios = model.explained_variance_ratio_
    return dict(**reconstruction(x, model.inverse_transform(z)),
                **storage(x, z, model.components_, model.mean_),
                **spectrum_errors(raw[:len(values)], values),
                **{f"tail_{key}": value for key, value in
                   spectrum_errors(raw[:len(values)], values, tail=8).items()},
                orthogonality=orthogonality(model.components_),
                subspace=subspace(model.components_, ref.components_) if unique else None,
                explained=float(ratios.sum()),
                explained_delta=float(ratios.sum() - ref.explained_variance_ratio_.sum()),
                negatives=int((raw < 0).sum()), significant_negatives=int((raw < -cutoff).sum()),
                smallest_eigenvalue=float(raw[-1]),
                estimated_model_rank=int((raw > (cutoff if isinstance(model, PCACovariance) else cutoff * eps)).sum()))


def _worker(connection, case: Case, method: str, config: dict, mode: str) -> None:
    """Run timed operations or one separate RSS trial in a child."""
    try:
        # Load the reference backend before applying thread limits.
        if method == "Scikit-learn":
            from sklearn.decomposition import PCA as _Reference
        if "shared_matrix" in config:
            x = np.load(config["shared_matrix"], allow_pickle=False)
            actual = hashlib.sha256(
                memoryview(np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("<"))).cast("B")
            ).hexdigest()
            if x.shape != (case.n, case.d) or x.dtype.name != case.dtype or actual != config["matrix_sha256"]:
                raise ValueError("NPY shape, dtype or checksum mismatch")
        else:
            with threadpool_limits(1):
                x = case.data(config["seed"])
        with threadpool_limits(case.threads):
            cls = SOLVERS[method]
            pools = threadpool_info()
            if case.experiment == "E9":
                blas = [pool for pool in pools if pool["user_api"] == "blas"]
                if not blas or any(pool["num_threads"] != case.threads for pool in blas):
                    raise RuntimeError(f"Unable to verify Python BLAS ceiling {case.threads}")
            if mode == "rss":
                connection.send(("ready", psutil.Process().memory_info().rss))
                connection.recv()
                z = cls(case.k).fit_transform(x)
                connection.send(("done", psutil.Process().memory_info().rss))
                return
            rows = []
            for index in range(config["warmup"] + config["repeats"]):
                model = cls(case.k)
                _, fit = timed(lambda: model.fit(x))
                z, transform = timed(lambda: model.transform(x))
                _, inverse = timed(lambda: model.inverse_transform(z))
                _, combined = timed(lambda: cls(case.k).fit_transform(x))
                if index >= config["warmup"]:
                    rows.append(dict(repetition=index-config["warmup"]+1, fit_s=fit,
                                     transform_s=transform, inverse_s=inverse, fit_transform_s=combined))
            ref = PCASVD(case.k).fit(x.astype("float64", copy=False))
            measured = metrics(x, model, z, ref)
            measured["matrix_sha256"] = hashlib.sha256(
                memoryview(np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("<"))).cast("B")
            ).hexdigest()
            if case.kind == "conditioned":
                measured.update(conditioning(x, min(case.n-1, case.d), case.condition))
            if case.experiment == "E9":
                measured["threads_reported"] = case.threads
            result = (rows, measured, pools, model.raw_eigenvalues_.tolist())
            if "shared_matrix" in config:
                result += (model,)
            connection.send(("done", result))
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        connection.close()


def isolated(case: Case, method: str, config: dict, mode: str):
    """Enforce a deadline and sample the child RSS when requested."""
    context = get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_worker, args=(child, case, method, config, mode))
    process.start()
    child.close()
    deadline = monotonic() + config["timeout_s"]
    sampler = psutil.Process(process.pid)
    baseline = peak = 0
    try:
        while monotonic() < deadline:
            if parent.poll(config["rss_interval_s"] if mode == "rss" else 0.05):
                try:
                    state, payload = parent.recv()
                except EOFError as error:
                    raise RuntimeError(f"Child ended (exit code {process.exitcode})") from error
                if state == "error":
                    raise RuntimeError(payload)
                if state == "ready":
                    baseline = peak = payload
                    parent.send("start")
                elif mode == "rss":
                    peak = max(peak, payload)
                    return dict(rss_initial_bytes=baseline, rss_peak_bytes=peak,
                                rss_delta_bytes=max(0, peak-baseline),
                                rss_interval_s=config["rss_interval_s"], rss_pid=process.pid)
                else:
                    return payload
            if baseline:
                try:
                    peak = max(peak, sampler.memory_info().rss)
                except psutil.NoSuchProcess:
                    pass
        raise TimeoutError(f"{mode} exceeded {config['timeout_s']} s")
    finally:
        parent.close()
        process.join(0.1)
        if process.is_alive():
            process.terminate()
            process.join()
        process.close()


def benchmark(config: dict, profile: str, experiment: str | None) -> Path:
    """Execute selected cases and save raw measurements, summaries and failures."""
    run = create_run(profile, dict(config, experiment=experiment))
    started = monotonic()
    raw, aggregates, spectra, backends = [], [], [], {}
    rng = np.random.default_rng(config["seed"])
    for case in cases(config):
        if experiment != case.experiment and (experiment or case.experiment == "E9"):
            continue
        logging.info("%s: %s", case.experiment, case)
        methods = list(SOLVERS) if case.experiment == "E1" else ["EIG", "SVD"]
        for method in rng.permutation(methods):
            identity = dict(asdict(case), run_id=run.name, seed=42 if case.example else config["seed"],
                            method=str(method), runtime="Python")
            row = dict(identity, status="ok")
            try:
                budget = min(config["memory_limit_mib"] * 2**20, psutil.virtual_memory().available * 0.8)
                if estimated_bytes(case.n, case.d, case.k) > budget:
                    row.update(status="skipped", reason="Estimated workspace exceeds memory budget")
                    continue
                repetitions, quality, pools, spectrum = isolated(case, str(method), config, "time")
                backends[f"{method}-{case.threads}"] = pools
                row.update(quality)
                for key in ("fit_s", "transform_s", "inverse_s", "fit_transform_s"):
                    row.update({f"{key}_{stat}": value for stat, value in summary([r[key] for r in repetitions]).items()})
                raw.extend(dict(identity, matrix_sha256=quality["matrix_sha256"], **rep) for rep in repetitions)
                if case.experiment == "E5":
                    spectra.extend(dict(identity, component=i, eigenvalue=value) for i, value in enumerate(spectrum, 1))
                if config["memory"] and case.experiment != "E1":
                    row.update(isolated(case, str(method), config, "rss"))
            except (RuntimeError, TimeoutError, OSError) as error:
                row.update(status="failed", reason=str(error))
                logging.error("%s: %s", method, error)
            finally:
                aggregates.append(row)
                write_csv(run / "raw" / "timings.csv", raw)
                write_csv(run / "processed" / "numerical.csv", aggregates)
                write_csv(run / "raw" / "spectra.csv", spectra)
                write_json(run / "metadata" / "backends.json", backends)
    write_json(run / "metadata" / "completion.json", dict(elapsed_s=monotonic()-started,
               measured=sum(row["status"] == "ok" for row in aggregates), total=len(aggregates)))
    return run
