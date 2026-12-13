"""Sequential CPU experiments over verified shared MATLAB and NumPy inputs."""
import json
import hashlib
from contextlib import nullcontext
import logging
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic, sleep
from uuid import uuid4

import numpy as np
import psutil
from scipy.io import loadmat
from threadpoolctl import threadpool_limits

from python.algorithms import PCACovariance, PCASVD
from python.datasets.export_data import export_profile
from python.evaluation.numerical_metrics import orthogonality, subspace
from python.evaluation.performance_metrics import estimated_bytes, summary
from python.experiments.run_experiments import cases, isolated, metrics
from python.experiments.checkpoints import fingerprint, read_checkpoint, write_checkpoint
from python.utils.result_manager import create_run, write_csv, write_json

PROTOCOL = "pca-comparative-v2"
TIMINGS = ("fit_s", "transform_s", "inverse_s", "fit_transform_s")


def read_artifact(reader, path, **options):
    """Retry transient Windows file-sharing errors after publication."""
    for _ in range(20):
        try:
            return reader(path, **options)
        except PermissionError:
            sleep(.05)
    return reader(path, **options)


def read_json(path):
    return json.loads(read_artifact(Path.read_text, path, encoding="utf-8"))


def executable(path):
    candidate = path or os.getenv("PCA_MATLAB") or shutil.which("matlab")
    if not candidate and os.name == "nt":
        installations = Path(os.getenv("ProgramFiles", "C:/Program Files")) / "MATLAB"
        candidate = next(iter(sorted(installations.glob("R*/bin/matlab.exe"), reverse=True)), None)
    if not candidate or not Path(candidate).is_file():
        raise ValueError("MATLAB executable not found. Use --matlab or PCA_MATLAB.")
    return Path(candidate).resolve()


def literal(path):
    return "'" + Path(path).resolve().as_posix().replace("'", "''") + "'"


class Matlab:
    """One MATLAB session per run, with PID-based RSS and job deadlines."""

    def __init__(self, path, run, timeout):
        self.path = executable(path)
        self.folder = run / "matlab_jobs"
        self.folder.mkdir(exist_ok=True)
        self.timeout = timeout
        self.process = None
        self.pid = None
        self.sequence = 0

    def __enter__(self):
        source = Path(__file__).resolve().parents[2] / "matlab"
        expression = f"addpath({literal(source)}); comparison_worker({literal(self.folder)})"
        with (self.folder / "stdout.log").open("ab") as stdout, (self.folder / "stderr.log").open("ab") as stderr:
            self.process = subprocess.Popen(
                [str(self.path), *(["-wait"] if os.name == "nt" else []), "-batch", expression],
                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
            )
        try:
            self.wait(self.folder / "startup.json", monotonic() + self.timeout)
            self.metadata = read_json(self.folder / "startup.json")
            self.pid = self.metadata["pid"]
            sampler = psutil.Process(self.pid)
            if sampler.pid != self.process.pid and sampler not in psutil.Process(self.process.pid).children(recursive=True):
                raise RuntimeError(f"MATLAB PID {self.pid} is outside launcher process tree")
            return self
        except BaseException:
            self.close()
            raise

    def wait(self, path, deadline, interval=.01, failure=None):
        while not path.is_file():
            if failure and failure.is_file():
                raise RuntimeError(read_json(failure).get("reason", "Missing MATLAB output"))
            code = self.process.poll()
            if code is not None:
                raise RuntimeError(f"MATLAB exited ({code}); see {self.folder / 'stderr.log'}")
            if monotonic() >= deadline:
                raise TimeoutError(f"MATLAB deadline reached waiting for {path.name}")
            sleep(interval)

    def job(self, mode, threads, interval=.002, **parameters):
        uid = uuid4().hex
        prefix = self.folder / uid
        response = prefix.with_suffix(".json")
        request = self.folder / f"request-{self.sequence+1:04d}.json"
        temporary = prefix.with_suffix(".request")
        write_json(temporary, dict(parameters, id=uid, mode=mode, threads=threads))
        read_artifact(Path.replace, temporary, target=request)
        self.sequence += 1
        deadline = monotonic() + self.timeout
        memory = {}
        if mode == "rss":
            self.wait(prefix.with_suffix(".ready"), deadline, interval, response)
            process = psutil.Process(self.pid)
            baseline = peak = process.memory_info().rss
            prefix.with_suffix(".go").touch()
            while True:
                peak = max(peak, process.memory_info().rss)
                if prefix.with_suffix(".done").is_file():
                    peak = max(peak, process.memory_info().rss)
                    break
                if response.is_file() or self.process.poll() is not None or monotonic() >= deadline:
                    self.wait(prefix.with_suffix(".done"), deadline, interval, response)
                sleep(interval)
            prefix.with_suffix(".ack").touch()
            memory = dict(rss_initial_bytes=baseline, rss_peak_bytes=peak,
                          rss_delta_bytes=peak-baseline, rss_interval_s=interval)
        try:
            self.wait(response, deadline)
        except TimeoutError as error:
            raise TimeoutError(f"{error}; job={uid}, sequence={self.sequence}, deadline_s={self.timeout}") from error
        info = read_json(response)
        if info["status"] != "ok":
            raise RuntimeError(info["reason"])
        if info["threads"] != threads:
            raise RuntimeError(f"MATLAB reported thread ceiling {info['threads']} for {threads}")
        return prefix, dict(info, **memory)

    def close(self):
        if self.process is None or self.process.poll() is not None:
            return
        (self.folder / "stop").touch()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            launcher = psutil.Process(self.process.pid)
            for child in launcher.children(recursive=True):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            self.process.kill()
            self.process.wait(timeout=10)

    def __exit__(self, *_):
        self.close()


def matlab_fit(session, x, identity, config, matrix):
    job = dict(matrix=str(matrix.resolve()), method=identity["method"], n=identity["n"],
               d=identity["d"], k=identity["k"], matrix_sha256=identity["matrix_sha256"],
               matlab_dtype={"float32": "single", "float64": "double"}[identity["dtype"]],
               warmup=config["warmup"], repeats=config["repeats"])
    if config.get("solver_precision") == "double" and identity["dtype"] == "float32":
        job["solver_precision"] = "double"
    prefix, info = session.job("time", identity["threads"], **job)
    artifact = read_artifact(loadmat, prefix.with_suffix(".mat"), squeeze_me=False,
                             struct_as_record=False, mat_dtype=True)
    m = artifact["model"][0, 0]
    cls = PCACovariance if identity["method"] == "EIG" else PCASVD
    model = cls(identity["k"])
    for key in ("mean", "components", "raw_eigenvalues", "eigenvalues",
                "explained_variance", "explained_variance_ratio"):
        value = getattr(m, key)
        setattr(model, key + "_", value if key == "components" else value.ravel())
    model.n_samples_, model.n_features_ = x.shape
    model.n_components_, model.dtype_ = identity["k"], x.dtype
    if (model.components_.shape != (identity["d"], identity["k"])
            or any(getattr(model, key + "_").dtype != x.dtype for key in
                   ("mean", "components", "raw_eigenvalues", "eigenvalues", "explained_variance",
                    "explained_variance_ratio"))
            or not np.isfinite(model.raw_eigenvalues_).all()):
        raise ValueError("Invalid MATLAB model shape, spectrum or dtype")
    timings = artifact["timings"]
    if timings.shape != (config["repeats"], len(TIMINGS)) or not np.isfinite(timings).all() or (timings < 0).any():
        raise ValueError("Invalid MATLAB timing artifact")
    with threadpool_limits(1):
        ref = PCASVD(identity["k"]).fit(x.astype("float64", copy=False))
        quality = metrics(x, model, model.transform(x), ref)
    mse = float(artifact["mse"].item())
    quality.update(mse=mse, rmse=np.sqrt(mse), relative_error=float(artifact["relative_error"].item()),
                   threads_reported=info["threads"])
    raw = [dict(zip(TIMINGS, map(float, values)), repetition=index)
           for index, values in enumerate(timings, 1)]
    return raw, quality, model, job


def comparison(left, right, x, ref):
    """Compare identifiable subspaces and report an explicit tolerance verdict."""
    d, k = left.components_.shape
    eps = np.finfo(x.dtype).eps * max(x.shape)
    spectrum = ref.eigenvalues_
    scale = float(spectrum[0])
    pairs = min(len(left.eigenvalues_), len(right.eigenvalues_))
    mean_error = float(np.max(np.abs(left.mean_.astype(float) - right.mean_)))
    spectral_error = float(np.max(np.abs(left.eigenvalues_[:pairs].astype(float) - right.eigenvalues_[:pairs])))
    gap = float(spectrum[k-1] - (spectrum[k] if k < len(spectrum) else 0))
    identifiable = k == d or gap > 8 * eps * scale and gap > 0
    projector_error = subspace(left.components_, right.components_) if identifiable else None
    projector_tolerance = (8 * np.sqrt(k) * eps * scale / gap if k < d and identifiable
                           else 8 * np.sqrt(k) * eps)
    ratios = left.explained_variance_ratio_.astype(float) - right.explained_variance_ratio_
    ratio_error = float(np.max(np.abs(ratios)))
    variance_error = float(np.max(np.abs(left.explained_variance_.astype(float) - right.explained_variance_)))
    cumulative_error = float(abs(ratios.sum()))
    mean_tolerance = 8 * eps * float(np.max(np.abs(x)))
    spectrum_tolerance = 8 * eps * scale
    orthogonality_error = max(orthogonality(left.components_), orthogonality(right.components_))
    orthogonality_tolerance = 8 * np.sqrt(k) * eps
    passed = (mean_error <= mean_tolerance and max(spectral_error, variance_error) <= spectrum_tolerance
              and ratio_error <= 8 * eps and cumulative_error <= 8 * eps
              and orthogonality_error <= orthogonality_tolerance
              and (projector_error is None or projector_error <= projector_tolerance))
    return dict(passed=bool(passed), mean_abs_error=mean_error, mean_tolerance=mean_tolerance,
                eigen_abs_error=spectral_error, eigen_tolerance=spectrum_tolerance,
                variance_abs_error=variance_error, ratio_abs_error=ratio_error,
                cumulative_error=cumulative_error, gap=gap, identifiable=identifiable,
                orthogonality_max=orthogonality_error, orthogonality_tolerance=orthogonality_tolerance,
                projector_error=projector_error, projector_tolerance=projector_tolerance if identifiable else None)


def benchmark_comparative(config, profile, experiment, environment, path=None, validate=False, resume=None,
                          *, checkpoint=None, selected_cases=None):
    """Run each case in a reproducibly shuffled order across both environments."""
    from dataclasses import asdict
    from itertools import combinations

    config = dict(config, comparative_latent=True)
    protocol = "pca-controlled-double-v1" if config.get("solver_precision") else PROTOCOL
    identity_config = dict(config, experiment=experiment, environment=environment, protocol_version=protocol)
    source = None
    if resume or checkpoint:
        from python.utils.result_manager import select_run
        previous = select_run(resume or checkpoint)
        saved = json.loads((previous / "metadata" / "run.json").read_text(encoding="utf-8"))
        source = previous / "inputs"
        if saved["config"] != identity_config or validate or not (source / "manifest.json").is_file():
            raise ValueError("Resume requires an existing benchmark with the same configuration")
    run = create_run(profile + "-" + environment, identity_config)
    selected = (selected_cases if selected_cases is not None else
                [case for case in cases(config)
                 if case.experiment == experiment or experiment is None and case.experiment != "E9"])
    inputs = run / "inputs"
    if source:
        shutil.copytree(source, inputs)
        write_json(run / "metadata" / "retry.json", dict(previous_run=previous.name,
                   mode="checkpoint" if checkpoint else "rerun"))
    else:
        export_profile(config, inputs, selected=selected, include_semantic=False)
    manifest = json.loads((inputs / "manifest.json").read_text(encoding="utf-8"))["cases"]
    if len(selected) != len(manifest):
        raise ValueError("Unexpected comparative manifest length")
    rng = np.random.default_rng(config["seed"])
    order = 0
    aggregates, raw, paired, spectra = [], [], [], []
    backends = {}
    started = monotonic()
    logging.info("Comparative run %s", run)
    with (Matlab(path, run, config["timeout_s"]) if environment != "python" else nullcontext()) as matlab:
        if matlab is not None:
            write_json(run / "metadata" / "matlab.json", matlab.metadata)
        provenance = fingerprint(read_json(run / "metadata" / "run.json"), matlab)
        if checkpoint:
            previous_fingerprint = previous / "metadata" / "checkpoint_fingerprint.json"
            if not previous_fingerprint.is_file() or read_json(previous_fingerprint) != provenance:
                raise ValueError("Checkpoint software, hardware, backends or source code differ")
        write_json(run / "metadata" / "checkpoint_fingerprint.json", provenance)
        if validate:
            _, tests = matlab.job("tests", config["threads"])
            write_json(run / "metadata" / "matlab_tests.json", tests)
            optional = int(not matlab.metadata["statistics_toolbox"])
            if tests["failed"] or tests["incomplete"] != optional:
                raise RuntimeError("MATLAB unit tests failed")
        for case_index, (case, entry) in enumerate(zip(selected, manifest)):
            fields = asdict(case)
            if any(entry[key] != value for key, value in fields.items()):
                raise ValueError("Manifest case identity mismatch")
            matrix = run / "inputs" / entry.get("matrix", "missing.mat")
            metadata = (json.loads(matrix.with_suffix(".json").read_text(encoding="utf-8"))
                        if entry["status"] == "ok" else {})
            checksum = metadata.get("checksum_sha256")
            x = None
            if checksum:
                if (metadata["shape"] != [case.n, case.d] or metadata["dtype"] != case.dtype
                        or metadata["seed"] != entry["seed"] or metadata["generator"] != (case.example or case.kind)):
                    raise ValueError("Manifest input provenance mismatch")
                x = np.load(matrix.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
                if checkpoint:
                    inputs_to_check = [x]
                    if matlab is not None:
                        inputs_to_check.append(loadmat(matrix, variable_names=["X"], mat_dtype=True)["X"])
                    for payload in inputs_to_check:
                        canonical = np.ascontiguousarray(payload, dtype=payload.dtype.newbyteorder("<"))
                        actual = hashlib.sha256(memoryview(canonical).cast("B")).hexdigest()
                        if payload.shape != (case.n, case.d) or payload.dtype.name != case.dtype or actual != checksum:
                            raise ValueError("Checkpoint input checksum, shape or dtype mismatch")
            methods = [("MATLAB", "EIG"), ("MATLAB", "SVD")] if matlab is not None else []
            if environment in {"both", "python"}:
                methods += [("Python", "EIG"), ("Python", "SVD")]
            if case.experiment == "E1":
                if matlab is not None:
                    methods.append(("MATLAB", "MATLAB-pca"))
                if environment in {"both", "python"}:
                    methods.append(("Python", "Scikit-learn"))
            models = {}
            rows = {}
            indices = np.roll(rng.permutation(len(methods)), config.get("timing_round", 1)-1)
            for index in indices:
                runtime, method = methods[index]
                order += 1
                identity = dict(fields, run_id=run.name, seed=entry.get("seed", config["seed"]),
                                runtime=runtime, environment=runtime, method=method, execution_order=order,
                                protocol_version=protocol, matrix_sha256=checksum)
                if config.get("solver_precision"):
                    identity["solver_precision"] = config["solver_precision"]
                if config.get("timing_round"):
                    identity["timing_round"] = config["timing_round"]
                row = dict(identity, status="ok", estimated_workspace_bytes=estimated_bytes(case.n, case.d, case.k))
                checkpoint_name = Path("checkpoints") / f"{case_index:04d}-{runtime}-{method}.json.gz"
                require_rss = config["memory"] and case.experiment != "E1"
                case_spectra = []
                pools = None
                try:
                    stored = (read_checkpoint(previous / checkpoint_name, identity, config["repeats"],
                                              TIMINGS, require_rss) if checkpoint else None)
                    if stored is not None:
                        value, model = stored
                        row = dict(value["row"], reused_in_run=run.name)
                        models[runtime, method] = model
                        rows[runtime, method] = row
                        origin = dict(identity, run_id=row["run_id"], execution_order=row["execution_order"])
                        raw.extend(dict(origin | sample, reused_in_run=run.name)
                                   for sample in value["samples"])
                        spectra.extend(dict(item, reused_in_run=run.name) for item in value["spectra"])
                        if value["pools"] is not None:
                            backends[f"{method}-{case.threads}"] = value["pools"]
                        (run / checkpoint_name).parent.mkdir(exist_ok=True)
                        shutil.copy2(previous / checkpoint_name, run / checkpoint_name)
                        continue
                    budget = min(config["memory_limit_mib"] * 2**20, psutil.virtual_memory().available * .8)
                    if not checksum or row["estimated_workspace_bytes"] > budget:
                        row.update(status="skipped", reason="Estimated workspace exceeds memory budget")
                        continue
                    if method == "MATLAB-pca" and not matlab.metadata["statistics_toolbox"]:
                        row.update(status="unavailable", reason="Statistics and Machine Learning Toolbox")
                        continue
                    if runtime == "Python":
                        worker = dict(config, shared_matrix=str(matrix.with_suffix(".npy")), matrix_sha256=checksum)
                        samples, quality, pools, _, model = isolated(case, method, worker, "time")
                        backends[f"{method}-{case.threads}"] = pools
                    else:
                        samples, quality, model, job = matlab_fit(matlab, x, identity, config, matrix)
                    row.update(quality)
                    for key in TIMINGS:
                        stats = summary([trial[key] for trial in samples])
                        stats["iqr"] = stats["p75"] - stats["p25"]
                        stats["cv"] = stats["std"] / stats["mean"] if stats["mean"] else None
                        row.update({f"{key}_{name}": val for name, val in stats.items()})
                    models[runtime, method] = model
                    rows[runtime, method] = row
                    raw.extend(dict(identity, **trial) for trial in samples)
                    if case.experiment == "E5":
                        for j, (value, corrected) in enumerate(zip(model.raw_eigenvalues_, model.eigenvalues_), 1):
                            theoretical = metadata["theoretical_eigenvalues"]
                            case_spectra.append(dict(identity, component=j, eigenvalue=value, corrected=corrected,
                                                     theoretical=theoretical[j-1] if j <= len(theoretical) else 0))
                        spectra.extend(case_spectra)
                        row.update({key: metadata[key] for key in ("condition_target", "condition_effective",
                                   "rank_numeric", "condition_resolved", "condition_covariance_theoretical")})
                    if config["memory"] and case.experiment != "E1":
                        try:
                            if runtime == "Python":
                                row.update(isolated(case, method, worker, "rss"))
                            else:
                                _, memory = matlab.job("rss", case.threads, config["rss_interval_s"], **job)
                                row.update({key: value for key, value in memory.items() if key.startswith("rss_")})
                            row["rss_process_protocol"] = "python-fresh" if runtime == "Python" else "matlab-reused"
                        except (RuntimeError, OSError, psutil.Error) as error:
                            row.update(rss_status="failed", rss_reason=str(error))
                    if row.get("rss_status") != "failed":
                        write_checkpoint(run / checkpoint_name, identity, row, samples, case_spectra, model, pools)
                except (RuntimeError, OSError, ValueError, psutil.Error) as error:
                    row.update(status="failed", reason=str(error))
                    logging.error("%s %s %s: %s", case.experiment, runtime, method, error)
                finally:
                    aggregates.append(row)
                    write_csv(run / "processed" / "numerical.csv", aggregates)
                    write_csv(run / "raw" / "timings.csv", raw)
            if len(models) >= 2:
                with threadpool_limits(1):
                    ref = PCASVD(case.k).fit(x.astype("float64", copy=False))
                    for a, b in combinations(sorted(models), 2):
                        if all(key[1] in {"EIG", "SVD"} for key in (a, b)) or case.experiment == "E1":
                            pair = comparison(models[a], models[b], x, ref)
                            pair["reconstruction_abs_delta"] = abs(rows[a]["relative_error"] - rows[b]["relative_error"])
                            if case.experiment == "E1":
                                reconstruction_tol = 8 * np.finfo(x.dtype).eps * max(x.shape)
                                pair["reconstruction_tolerance"] = reconstruction_tol
                                pair["passed"] &= bool(pair["reconstruction_abs_delta"] <= reconstruction_tol)
                            paired.append(dict(fields, matrix_sha256=checksum,
                                               left=" ".join(a), right=" ".join(b), **pair))
            write_csv(run / "processed" / "equivalence.csv", paired)
            write_csv(run / "raw" / "spectra.csv", spectra)
    write_json(run / "metadata" / "backends.json", backends)
    write_json(run / "metadata" / "completion.json", dict(
        elapsed_s=monotonic()-started, total=len(aggregates),
        measured=sum(row["status"] == "ok" for row in aggregates),
        reused=sum("reused_in_run" in row for row in aggregates),
        failed=sum(row["status"] == "failed" for row in aggregates),
        rss_failed=sum(row.get("rss_status") == "failed" for row in aggregates),
        equivalence_failures=sum(not row["passed"] for row in paired)))
    return run
