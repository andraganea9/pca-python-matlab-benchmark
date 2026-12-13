"""Scoped pre-Full measurements, separate from the main profiles."""
from collections import defaultdict
from dataclasses import asdict
from time import monotonic

import numpy as np
import psutil

from python.datasets.export_data import export_profile
from python.evaluation.performance_metrics import estimated_bytes, summary
from python.experiments.comparative import Matlab, benchmark_comparative, read_json
from python.experiments.run_experiments import Case, isolated
from python.utils.result_manager import create_run, read_csv, write_csv, write_json

MEMORY_PROTOCOL = "pca-fresh-rss-v1"
TIMING_PROTOCOL = "pca-timing-rounds-v1"


def fresh_rss(config, path=None):
    """Sample exactly one fit/transform in each new process."""
    config = dict(config, timeout_s=900)
    selected = [Case("RSS", 1200, 96, 32), Case("RSS", 96, 512, 32),
                Case("RSS", 12000, 384, 128)]
    budget = min(config["memory_limit_mib"] * 2**20, psutil.virtual_memory().available * .8)
    if any(estimated_bytes(c.n,c.d,c.k) > budget for c in selected):
        raise ValueError("Fresh RSS subset exceeds the current memory budget")
    run = create_run("fresh-rss", dict(config, protocol_version=MEMORY_PROTOCOL))
    inputs = run / "inputs"
    export_profile(config, inputs, selected=selected, include_semantic=False)
    manifest = read_json(inputs / "manifest.json")["cases"]
    methods = [(runtime, method) for runtime in ("Python", "MATLAB") for method in ("EIG", "SVD")]
    rng = np.random.default_rng(config["seed"])
    rows, started, order = [], monotonic(), 0
    for case_index, (case, entry) in enumerate(zip(selected, manifest), 1):
        matrix = inputs / entry["matrix"]
        sha = read_json(matrix.with_suffix(".json"))["checksum_sha256"]
        sequence = rng.permutation(len(methods))
        for repetition in range(1,4):
            for index in np.roll(sequence, repetition-1):
                order += 1
                runtime, method = methods[index]
                row = dict(asdict(case), runtime=runtime, method=method, repetition=repetition,
                           execution_order=order, protocol_version=MEMORY_PROTOCOL, matrix_sha256=sha,
                           run_id=run.name, status="ok", rss_process_protocol="fresh-in-both")
                try:
                    if runtime == "Python":
                        worker = dict(config, shared_matrix=str(matrix.with_suffix(".npy")), matrix_sha256=sha)
                        row.update(isolated(case, method, worker, "rss"))
                    else:
                        trial = run / "sessions" / f"{case_index}-{repetition}-{method}"
                        trial.mkdir(parents=True)
                        with Matlab(path, trial, config["timeout_s"]) as matlab:
                            _, sample = matlab.job("rss", case.threads, config["rss_interval_s"],
                                                   matrix=str(matrix.resolve()), method=method, n=case.n,
                                                   d=case.d, k=case.k, matrix_sha256=sha, matlab_dtype="double")
                            row.update({key: value for key, value in sample.items() if key.startswith("rss_")})
                            row["rss_pid"] = matlab.pid
                            write_json(trial / "matlab.json", matlab.metadata)
                except (RuntimeError, ValueError, OSError, psutil.Error) as error:
                    row.update(status="failed", reason=str(error))
                rows.append(row)
                write_csv(run / "raw" / "rss.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in ("n", "d", "k", "runtime", "method"))].append(row)
    summaries = []
    for keys, values in groups.items():
        valid = [row for row in values if row["status"] == "ok"]
        aggregate = dict(zip(("n","d","k","runtime","method"), keys), measurements=len(valid))
        for key in ("rss_initial_bytes","rss_peak_bytes","rss_delta_bytes"):
            if valid:
                stats = summary([row[key] for row in valid])
                aggregate.update({f"{key}_{stat}": val for stat,val in stats.items()})
        summaries.append(aggregate)
    write_csv(run / "processed" / "rss.csv", summaries)
    failed = sum(row["status"] != "ok" for row in rows)
    write_json(run / "metadata" / "completion.json", dict(elapsed_s=monotonic()-started,
               total=len(rows), failed=failed))
    return run


def timing_rounds(config, path=None, pilot=False):
    """Start independent round sessions and compare the rank across rounds."""
    n, d = (500, 48) if pilot else (4000, 192)
    selected = [Case("E2", n*2, d, 16), Case("E3", d, d*3, 16),
                Case("E4", n, d, 16, "float32"), Case("E4", n, d, 16)]
    config = dict(config, memory=False, repeats=3 if pilot else 7)
    run = create_run("timing-rounds", dict(config, protocol_version=TIMING_PROTOCOL))
    observations = []
    sources = []
    started = monotonic()
    for round_index in range(1,4):
        source = benchmark_comparative(dict(config, timing_round=round_index), "timing-round",
                                       None, "both", path, selected_cases=selected)
        sources.append(source.name)
        observations.extend(read_csv(source / "processed" / "numerical.csv"))
    write_csv(run / "processed" / "rounds.csv", observations)
    standings = defaultdict(dict)
    for row in observations:
        if row["status"] == "ok":
            key = tuple(row[name] for name in ("experiment", "n", "d", "k", "dtype", "matrix_sha256"))
            standings[key].setdefault(row["timing_round"], []).append(
                (float(row["fit_transform_s_median"]), row["runtime"] + " " + row["method"]))
    results = []
    for key, rounds in standings.items():
        orders = {r: [label for _,label in sorted(values)] for r,values in rounds.items() if len(values) == 4}
        complete = set(orders) == {"1","2","3"}
        results.append(dict(zip(("experiment","n","d","k","dtype","matrix_sha256"),key),
                            **{f"round_{r}": " / ".join(order) for r,order in orders.items()},
                            stable=(len({tuple(order) for order in orders.values()}) == 1) if complete else None))
    write_csv(run / "processed" / "rank_stability.csv", results)
    write_json(run / "metadata" / "completion.json", dict(sources=sources, elapsed_s=monotonic()-started,
               total=3*4*len(selected), failed=3*4*len(selected)-sum(r["status"]=="ok" for r in observations)))
    return run


def controlled_precision(config, path=None, pilot=False):
    n, d = (300, 48) if pilot else (3000, 192)
    selected = [Case("E4", n, d, 16, "float32")]
    run = create_run("precision-study", dict(config, protocol_version="pca-precision-study-v1",
                                            pilot=pilot))
    started = monotonic()
    native = benchmark_comparative(dict(config, memory=False), "precision-native", "E4",
                                   "both", path, selected_cases=selected)
    promoted = benchmark_comparative(dict(config, solver_precision="double", memory=False),
                                     "controlled-precision", "E4", "both", path,
                                     selected_cases=selected)
    rows = [dict(row, precision_arm=arm)
            for arm, source in (("native", native), ("controlled", promoted))
            for row in read_csv(source / "processed" / "numerical.csv")]
    if len({row["matrix_sha256"] for row in rows}) != 1:
        raise ValueError("Precision arms used different input payloads")
    write_csv(run / "processed" / "precision.csv", rows)
    write_json(run / "metadata" / "completion.json", dict(
        sources=[native.name,promoted.name], elapsed_s=monotonic()-started, total=8,
        failed=8-sum(row["status"]=="ok" for row in rows),
        equivalence_failures=sum(read_json(source / "metadata" / "completion.json")["equivalence_failures"]
                                 for source in (native,promoted))))
    return run
