"""Fresh-process, blocked SciFact semantic latency experiment."""
import argparse
import logging
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter as clock
from uuid import uuid4

import numpy as np
from scipy.io import savemat
from threadpoolctl import threadpool_info, threadpool_limits

from python.datasets.scifact_loader import digest
from python.evaluation.retrieval import normalize, search, top_indices
from python.experiments.comparative import Matlab, read_artifact, read_json
from python.experiments.comparative_semantic import checksum, verified_scifact
from python.experiments.semantic_evaluation import _prepare
from python.utils.result_manager import create_run, write_json

DESIGNS = (("B1", 384), ("B2", 384), ("EIG", 384), ("SVD", 384),
           ("EIG", 128), ("SVD", 128))
LABELS = ("B1", "B2", "B3 EIG", "B3 SVD", "PCA128 EIG", "PCA128 SVD")
STAGES = ("projection", "normalization", "similarity", "selection", "total", "instrumented_total")
HISTORICAL = Path("results/20261205-225027-semantic-both-ac2378")


def schedule(config, round_index, runtime):
    rng = np.random.default_rng(config["seed"])
    labels = rng.permutation(6)
    balanced = labels[[0, 1, 5, 2, 4, 3]]
    if runtime == "MATLAB":
        balanced = balanced[::-1]
    warm = [rng.permutation(6) for _ in range(config["warmup"])]
    measured = [np.roll(balanced, (round_index * config["repeats"] + i) % 6)
                for i in range(config["repeats"])]
    return np.asarray([*warm, *measured])


def layout_row(label, role, matrix):
    return dict(representation=label, role=role, shape=list(matrix.shape),
                dtype=matrix.dtype.name, bytes=matrix.nbytes, strides=list(matrix.strides),
                c_contiguous=bool(matrix.flags.c_contiguous),
                f_contiguous=bool(matrix.flags.f_contiguous), owndata=bool(matrix.flags.owndata))


def elapsed(operation):
    start = clock()
    result = operation()
    return result, clock() - start


def prepare(x, method, k, mean):
    model, z, corpus = _prepare(x, method, k, x.mean(axis=0) if method == "B2" else mean)
    if method == "B1":
        project = lambda q: q
    elif method == "B2":
        project = lambda q: q - mean
    else:
        project = model.transform
    return z, corpus, project


def python_worker(input_path, output, config):
    from scipy.io import loadmat

    job = loadmat(input_path, squeeze_me=True)
    x, q = job["corpus"], job["queries"]
    # Preserve the layouts of the verified .npy arrays rather than the MAT reader's layout.
    x = np.array(x, order=config["corpus_order"])
    q = np.array(q, order=config["query_order"])
    if checksum(x) != config["corpus_sha"] or checksum(q) != config["test_sha"]:
        raise ValueError("Python worker input checksum mismatch")
    order = job["order"] - 1
    warmup = config["warmup"]
    cutoff = max(config["cutoffs"])
    q_timing = q[:config["timing_queries"]]
    mean = x.mean(axis=0)
    timings, prep, memory, controls = [], [], [], []
    with threadpool_limits(1):
        pools = threadpool_info()
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise RuntimeError(f"Unverified Python thread limit: {pools}")
        write_json(output.with_suffix(".json"), dict(pid=os.getpid(), pools=pools))
        states = {}
        for block, sequence in enumerate(order):
            for position, index in enumerate(sequence, 1):
                method, k = DESIGNS[index]
                (z, corpus, project), duration = elapsed(lambda: prepare(x, method, k, mean))
                if block >= warmup:
                    prep.append([block + 1, position, index + 1, duration])
                if block == 0:
                    current = q[:config["search_batch_size"]]
                    projected = project(current)
                    for role, matrix in dict(input_corpus=x, input_queries=q, corpus_projected=z,
                                             corpus_unit=corpus, corpus_transpose=corpus.T,
                                             query_slice=current, query_projected=projected,
                                             query_unit=normalize(projected)).items():
                        memory.append(layout_row(LABELS[index], role, matrix))
                states[index] = corpus, project
        # The measured search phase uses a fixed prepared corpus per representation.
        for block, sequence in enumerate(order, 1):
            modes = (1, 2) if block % 2 else (2, 1)
            for position, index in enumerate(sequence, 1):
                corpus, project = states[index]
                for mode in modes:
                    step = 1 if mode == 1 else config["search_batch_size"]
                    for first in range(0, len(q_timing), step):
                        current = q_timing[first:first + step]
                        ranked, total = elapsed(lambda: top_indices(normalize(project(current)) @ corpus.T, cutoff))
                        instrumented, stages = search(current, corpus, cutoff, project)
                        if not np.array_equal(ranked, instrumented):
                            raise RuntimeError("Independent Python searches disagree")
                        if block > warmup:
                            timings.append([block, position, index + 1, mode, first + 1, len(current),
                                            *(stages[f"{stage}_s"] for stage in STAGES[:4]),
                                            total, stages["total_s"]])
        ranks, scores = [], []
        for index in range(len(DESIGNS)):
            corpus, project = states[index]
            # Use the historical batch shape for rankings and whole-test products for error.
            unit = normalize(project(q))
            scores.append(unit @ corpus.T)
            ranks.append(np.concatenate([
                top_indices(normalize(project(q[i:i + config["search_batch_size"]])) @ corpus.T, cutoff)
                for i in range(0, len(q), config["search_batch_size"])]))
        tie = top_indices(np.array([[0, 1, 1, 0]], dtype=np.float32), 4)[0]
        if tie.tolist() != [1, 2, 0, 3]:
            raise RuntimeError("Unexpected Python tie ordering")
        errors = [float(np.max(np.abs(scores[1] - score))) for score in scores]
        for block, sequence in enumerate(order[warmup:], warmup + 1):
            for position, index in enumerate(sequence, 1):
                corpus, project = states[index]
                for mode in (1, 2):
                    step = 1 if mode == 1 else config["search_batch_size"]
                    # Convert both operands before the timer. Rotate layout cases with the block.
                    for layout in np.roll(np.arange(3), block + position):
                        convert = (lambda a: a, np.ascontiguousarray, np.asfortranarray)[layout]
                        other, conversion = elapsed(lambda: convert(corpus))
                        assert np.array_equal(other, corpus)
                        right = other.T
                        for first in range(0, len(q_timing), step):
                            # Projection, normalization and layout preparation remain outside the timer.
                            target = convert(normalize(project(q_timing[first:first + step])))
                            _, similar = elapsed(lambda: target @ right)
                            controls.append([block, position, index + 1, mode, first + 1,
                                             layout + 1, similar])
                        controls.append([block, position, index + 1, mode, 1, layout + 4, conversion])
                    for first in range(0, len(q_timing), step):
                        last = first + step
                        for kind in (7, 8) if (block + position) % 2 else (8, 7):
                            vector = scores[index if kind == 7 else 0][first:last]
                            _, sort_time = elapsed(lambda: top_indices(vector, cutoff))
                            controls.append([block, position, index + 1, mode, first + 1, kind, sort_time])
        overhead = [elapsed(lambda: None)[1] for _ in range(1000)]
    write_json(output.with_name("layout.json"), memory)
    savemat(output, dict(timings=timings, prep=prep, controls=controls,
                         ranks=np.asarray(ranks) + 1, errors=errors, overhead=overhead))


def query_conversion_worker(input_path, output, config):
    """Measure just the conversions excluded from the product control."""
    from scipy.io import loadmat

    job = loadmat(input_path, squeeze_me=True)
    x = np.array(job["corpus"], order=config["corpus_order"])
    q = np.array(job["queries"], order=config["query_order"])
    if checksum(x) != config["corpus_sha"] or checksum(q) != config["test_sha"]:
        raise ValueError("Query conversion input checksum mismatch")
    order = job["order"] - 1
    records = []
    with threadpool_limits(1):
        pools = threadpool_info()
        if not pools or any(pool["num_threads"] != 1 for pool in pools):
            raise RuntimeError(f"Unverified Python thread limit: {pools}")
        mean = x.mean(axis=0)
        projects = [prepare(x, method, k, mean)[2] for method, k in DESIGNS]
        for block, sequence in enumerate(order, 1):
            for position, index in enumerate(sequence, 1):
                for mode, step in enumerate((1, config["search_batch_size"]), 1):
                    for first in range(0, len(q), step):
                        unit = normalize(projects[index](q[first:first + step]))
                        for layout in np.roll(np.arange(3), block + position):
                            convert = (lambda a: a, np.ascontiguousarray, np.asfortranarray)[layout]
                            converted, duration = elapsed(lambda: convert(unit))
                            if block > config["warmup"]:
                                records.append([block, position, index + 1, mode, first + 1,
                                                len(unit), layout, converted is not unit, duration])
    write_json(output.with_suffix(".json"), dict(pid=os.getpid(), pools=pools))
    savemat(output, dict(records=records))


def run(config, matlab_path, pilot=False, *, allow_long=False):
    from scipy.io import loadmat
    from python.experiments.semantic_latency_results import collect, finish, validate_semantics

    started = clock()
    x, all_q, docs, ids, qrels, metadata = verified_scifact(config)
    test = sorted(qrels["test"])
    train = sorted(qrels["train"])
    if (x.shape != (5183, 384) or all_q.shape != (1109, 384) or len(test) != 300
            or len(train) != 809 or sorted(train + test) != ids
            or not {doc for split in qrels.values() for judgments in split.values()
                    for doc in judgments} <= set(docs)):
        raise ValueError("Unexpected SciFact size or split IDs")
    historical_dir = HISTORICAL / "metadata"
    historical = read_json(historical_dir / "embeddings.json")
    corpus_sha, query_sha = checksum(x), checksum(all_q)
    if (corpus_sha != historical["matrix_sha256"] or query_sha != historical["query_matrix_sha256"]
            or metadata["files"] != historical["files"]):
        raise ValueError("SciFact inputs differ from the historical E7 manifest")
    q = all_q[[ids.index(query) for query in test]]
    config = dict(config, timing_queries=config["pilot_queries"] if pilot else len(q),
                  corpus_order="F" if x.flags.f_contiguous else "C",
                  query_order="F" if q.flags.f_contiguous else "C",
                  corpus_sha=corpus_sha, test_sha=checksum(q))
    if not pilot:
        settings = dict(config, timing_queries=config["pilot_queries"])
        pilots = sorted(Path("results").glob("*-semantic-latency-pilot-*/metadata/completion.json"))
        match = next((p.parent for p in reversed(pilots)
                      if read_json(p.parent / "run.json")["config"] == settings), None)
        if match is None:
            match = run(config, matlab_path, pilot=True) / "metadata"
        estimate = read_json(match / "pilot.json")["estimated_full_s"]
        logging.info("E7-S pilot %s, estimated upper duration %.1f minutes", match.parent.name, estimate / 60)
        if estimate > config["budget_s"] and not allow_long:
            raise ValueError(f"E7-S estimated at {estimate / 60:.1f} minutes; approval required (--allow-long)")
        config.update(pilot_run_id=match.parent.name, estimated_full_s=estimate)
    root = create_run("semantic-latency-pilot" if pilot else "semantic-latency", config)
    write_json(root / "metadata" / "embeddings.json",
               dict(metadata, corpus_sha256=corpus_sha, all_query_sha256=query_sha,
                    test_sha256=config["test_sha"], corpus_ids=docs.tolist(),
                    train_ids=train, test_ids=test))
    rounds = []
    for round_index in range(1 if pilot else config["rounds"]):
        combined = {}
        runtimes = ("Python", "MATLAB") if round_index % 2 == 0 else ("MATLAB", "Python")
        for runtime in runtimes:
            logging.info("E7-S round %s %s", round_index + 1, runtime)
            folder = root / f"round-{round_index + 1}" / runtime.lower()
            folder.mkdir(parents=True)
            data = folder / "input.mat"
            output = folder / "result.mat"
            order = schedule(config, round_index, runtime)
            savemat(data, dict(corpus=x, queries=q, order=order + 1))
            phase = clock()
            if runtime == "Python":
                settings = folder / "settings.json"
                write_json(settings, config)
                with (folder / "worker.log").open("w") as log:
                    subprocess.run([sys.executable, "-m", __name__, str(data), str(output), str(settings)],
                                   stdout=log, stderr=subprocess.STDOUT, check=True,
                                   timeout=config["timeout_s"])
                metadata = read_json(output.with_suffix(".json"))
                memory = read_json(folder / "layout.json")
            else:
                with Matlab(matlab_path, folder, config["timeout_s"]) as session:
                    prefix, info = session.job("semantic_latency", 1, matrix=str(data.resolve()),
                                               corpus_sha=corpus_sha, test_sha=config["test_sha"],
                                               warmup=config["warmup"], cutoff=max(config["cutoffs"]),
                                               batch_size=config["search_batch_size"],
                                               timing_queries=config["timing_queries"])
                    metadata = dict(session.metadata, **info)
                output = prefix.with_suffix(".mat")
                memory = []
            payload = read_artifact(loadmat, output, simplify_cells=True)
            combined[runtime] = dict(payload=payload, order=order, metadata=metadata,
                                     memory=memory, elapsed_s=clock() - phase,
                                     input_file_sha256=digest(data))
        rounds.append(combined)
        validate_semantics(root, rounds, test, docs, qrels["test"], pilot)
        if pilot:
            estimate = (clock() - started) * config["rounds"] * len(q) / config["timing_queries"]
            write_json(root / "metadata" / "pilot.json",
                       dict(estimated_full_s=estimate, elapsed_s=clock() - started))
    collect(root, rounds, test, config)
    finish(root, config, pilot, clock() - started)
    completion = root / "metadata" / "completion.json"
    write_json(completion, dict(read_json(completion), total_experiment_wall_s=clock() - started))
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("--query-copy-only", action="store_true")
    args = parser.parse_args()
    worker = query_conversion_worker if args.query_copy_only else python_worker
    worker(args.input, args.output, read_json(args.settings))
