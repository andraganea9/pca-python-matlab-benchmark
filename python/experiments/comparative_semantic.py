"""Shared SciFact inputs, scoring rules and sequential Python/MATLAB trials."""
from contextlib import nullcontext
import hashlib
import json
import logging
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.io import loadmat, savemat
from threadpoolctl import threadpool_info, threadpool_limits

from python.datasets.embedding_generator import CACHE, FILES, PREPROCESSING
from python.datasets.scifact_loader import ROOT, digest
from python.evaluation.numerical_metrics import reconstruction
from python.evaluation.performance_metrics import summary, timed
from python.evaluation.retrieval import normalize
from python.evaluation.semantic_metrics import distortion
from python.experiments.amortization import break_even
from python.experiments.comparative import Matlab, PROTOCOL, read_artifact
from python.experiments.semantic_evaluation import _prepare, _quality, _query_summary, _search_trials
from python.utils.result_manager import create_run, read_csv, select_run, write_csv, write_json

STAGES = ("queries", "projection_s", "normalization_s", "similarity_s", "selection_s", "total_s")


def checksum(x):
    return hashlib.sha256(memoryview(np.ascontiguousarray(x, dtype="<f4")).cast("B")).hexdigest()


def verified_scifact(config):
    metadata = json.loads((CACHE / "embedding_metadata.json").read_text(encoding="utf-8"))
    expected = dict(model=config["model"], requested_revision=config["revision"], device="cpu",
                    preprocessing=PREPROCESSING, dtype="float32",
                    dataset_metadata_sha256=digest(ROOT / "dataset_metadata.json"))
    if any(metadata.get(key) != value for key, value in expected.items()) or any(
        digest(CACHE / file) != metadata["files"].get(file) for file in FILES
    ):
        raise ValueError("SciFact cache provenance or file checksum mismatch")
    x, q = (np.load(CACHE / file, allow_pickle=False) for file in FILES[:2])
    docs, queries, qrels = (json.loads((CACHE / file).read_text(encoding="utf-8")) for file in FILES[2:])
    if (x.shape != (len(docs), metadata["dimensions"]) or q.shape != (len(queries), x.shape[1])
            or x.dtype != q.dtype or x.dtype != np.float32
            or docs != sorted(set(docs)) or queries != sorted(set(queries))
            or not np.isfinite(x).all() or not np.isfinite(q).all()):
        raise ValueError("Invalid SciFact arrays, dtype or lexical ID ordering")
    return x, q, np.asarray(docs), queries, qrels, metadata


def python_trial(x, q, method, k, splits, pairs, config):
    mean = x.mean(axis=0)
    prepared = []
    for repeat in range(config["warmup"] + config["repeats"]):
        (model, z, corpus), elapsed = timed(
            lambda: _prepare(x, method, k, x.mean(axis=0) if method == "B2" else mean))
        if repeat >= config["warmup"]:
            prepared.append(elapsed)
    if method == "B1":
        project = lambda values: values
    elif method == "B2":
        project = lambda values: values - mean
    else:
        project = model.transform
    results = {}
    base, centered = normalize(x), normalize(x - mean)
    for (split, qids, indices), (qi, di) in zip(splits, pairs):
        queries = q[indices]
        ranking, trials = _search_trials(queries, qids, corpus, project, config, {})
        b, c, p = normalize(queries), normalize(queries-mean), normalize(project(queries))
        scores = [np.einsum("ij,ij->i", a[qi], matrix[di])
                  for a, matrix in ((b, base), (c, centered), (p, corpus))]
        full_error = float(np.max(np.abs(c @ centered.T - p @ corpus.T))) if model is not None and k == x.shape[1] else None
        results[split] = ranking, trials, np.column_stack(scores), full_error
    quality = dict(explained=1., model_bytes=mean.nbytes if method == "B2" else 0, mse=0.)
    if model is not None:
        quality.update(explained=float(model.explained_variance_ratio_.sum()),
                       model_bytes=model.mean_.nbytes + model.components_.nbytes,
                       mse=reconstruction(x, model.inverse_transform(z))["mse"])
    return prepared, quality, results


def matlab_trial(session, job, splits, config):
    prefix, _ = session.job("semantic", config["threads"], **job)
    data = read_artifact(loadmat, prefix.with_suffix(".mat"), simplify_cells=True)
    quality = {key: float(data[key]) for key in ("explained", "model_bytes", "mse")}
    prepared = np.atleast_1d(data["preparation"]).tolist()
    results = {}
    for (split, qids, _), output in zip(splits, np.asarray(data["splits"]).ravel(), strict=True):
        ranking = output["rank"].astype(np.int64) - 1
        if ranking.shape != (len(qids), job["cutoff"]) or np.any((ranking < 0) | (ranking >= job["documents"])):
            raise ValueError("Invalid MATLAB retrieval ranking")
        timings = output["timings"]
        expected = config["repeats"] * (len(qids) + (len(qids)+job["batch_size"]-1)//job["batch_size"])
        if timings.shape != (expected, 9) or not np.isfinite(timings).all() or (timings < 0).any():
            raise ValueError("Invalid MATLAB retrieval timings")
        trials = []
        for mode, first, repeat, *stages in timings:
            start = int(first)-1
            trials.append(dict(zip(STAGES, stages), mode="single" if mode == 1 else "batch",
                               start_query=qids[start], start_index=start, repetition=int(repeat)))
        full_error = output["full_cosine_max_error"]
        results[split] = ranking, trials, output["pairs"], float(full_error) if np.isfinite(full_error) else None
    if len(prepared) != config["repeats"] or not np.isfinite(prepared).all():
        raise ValueError("Invalid MATLAB preparation timings")
    return prepared, quality, results


def evaluate_comparative(config, environment, path=None, *, retry=None):
    """Fit on corpus, score both splits, and select dimensionality on train."""
    x, q, docs, queries, qrels, metadata = verified_scifact(config)
    d = x.shape[1]
    available = set(docs.tolist())
    if not { "train", "test" } <= qrels.keys() or set(qrels["train"]) & set(qrels["test"]):
        raise ValueError("Independent SciFact train and test splits required")
    if any(not 1 <= k < d for k in config["components"]) or not 1 <= max(config["cutoffs"]) <= len(x):
        raise ValueError("Invalid semantic dimensions or cutoffs")
    lookup = {name: index for index, name in enumerate(queries)}
    splits, pairs = [], []
    for split in ("train", "test"):
        ids = sorted(qrels[split])
        if not ids or not all(doc in available for judgments in qrels[split].values() for doc in judgments):
            raise ValueError("Invalid SciFact relevance IDs")
        splits.append((split, ids, [lookup[key] for key in ids]))
        rng = np.random.default_rng(config["seed"])
        qi = rng.integers(len(ids), size=config["distortion_pairs"])
        di = rng.integers(len(x), size=len(qi))
        pairs.append((qi, di))
    run = create_run("semantic-" + environment, dict(config, protocol_version=PROTOCOL))
    matrix = run / "inputs" / "scifact.mat"
    matrix.parent.mkdir()
    arrays = dict(corpus=x, queries=q)
    for index, (qi, di) in enumerate(pairs, 1):
        arrays.update({f"qi{index}": qi+1, f"di{index}": di+1})
    savemat(matrix, arrays, do_compression=True, oned_as="column")
    corpus_sha, queries_sha = checksum(x), checksum(q)
    write_json(run / "metadata" / "embeddings.json", dict(
        metadata, documents=len(x), queries=len(q), splits={s: len(ids) for s, ids, _ in splits},
        matrix_sha256=corpus_sha, query_matrix_sha256=queries_sha))
    job = dict(matrix=str(matrix.resolve()), corpus_sha=corpus_sha, queries_sha=queries_sha,
               documents=len(x), splits=[dict(indices=[i+1 for i in indices]) for _, _, indices in splits],
               repeats=config["repeats"], warmup=config["warmup"],
               batch_size=config["search_batch_size"], cutoff=max(config["cutoffs"]))
    rng = np.random.default_rng(config["seed"])
    runtimes = ["MATLAB", "Python"] if environment == "both" else ["MATLAB"]
    designs = [(m, k) for k in [d, *config["components"]] for m in ("EIG", "SVD")]
    order = [(runtime, m, d) for m in ("B1", "B2") for runtime in rng.permutation(runtimes)]
    tasks = [(r, m, k) for r in runtimes for m, k in designs]
    order.extend(tasks[i] for i in rng.permutation(len(tasks)))
    if retry is not None:
        retry_runtimes = {runtime for runtime, _, _ in retry}
        order = [item for item in order
                 if item in retry or item[0] in retry_runtimes and item[1] in {"B1", "B2"}]
    rankings, bases, preparation_stats = {}, {}, {}
    rows, raw, relevance, prep, amortization, failures = [], [], [], [], [], []
    started = monotonic()
    with Matlab(path, run, config.get("timeout_s", 900)) as session, (
        threadpool_limits(config["threads"]) if environment == "both" else nullcontext()
    ):
        write_json(run / "metadata" / "matlab.json", session.metadata)
        write_json(run / "metadata" / "backends.json", threadpool_info())
        for execution_order, (runtime, method, k) in enumerate(order, 1):
            case = "B3" if k == d and method in {"EIG", "SVD"} else method if method.startswith("B") else "reduced"
            identity = dict(run_id=run.name, runtime=str(runtime), environment=str(runtime), method=method,
                            experiment="E7", k=k, case=case, protocol_version=PROTOCOL, n=len(x), d=d,
                            dtype=x.dtype.name, kind="SciFact", seed=config["seed"], threads=config["threads"],
                            matrix_sha256=corpus_sha, query_matrix_sha256=queries_sha,
                            execution_order=execution_order, status="ok")
            logging.info("SciFact %s %s k=%s", runtime, method, k)
            try:
                if runtime == "MATLAB":
                    prepared, quality, results = matlab_trial(session, dict(job, method=method, k=k), splits, config)
                else:
                    prepared, quality, results = python_trial(x, q, method, k, splits, pairs, config)
                prep.extend(dict(identity, repetition=i, preparation_s=value) for i, value in enumerate(prepared, 1))
                stats = summary(prepared)
                preparation_stats[runtime, method, k] = stats
                reduced_bytes = len(x)*k*x.dtype.itemsize
                quality.update(original_bytes=x.nbytes, reduced_bytes=reduced_bytes,
                               total_bytes=reduced_bytes+quality["model_bytes"], compression=d/k)
                quality["storage_reduction_pct"] = 100*(1-quality["total_bytes"]/x.nbytes)
                for split, ids, _ in splits:
                    ranking, trials, similarity, full_error = results[split]
                    rankings[runtime, method, k, split] = ranking
                    by_split = dict(identity, split=split)
                    raw.extend(dict(by_split, **row) for row in trials)
                    original = rankings[runtime, "B1", d, split]
                    centered = rankings.get((runtime, "B2", d, split), original)
                    ir, per_query = _quality(ranking, ids, docs, qrels[split], original, centered, config["cutoffs"])
                    relevance.extend(dict(by_split, **row) for row in per_query)
                    scores = distortion(similarity[:, 0], similarity[:, 2])
                    scores.update({f"centered_{key}": val for key, val in
                                   distortion(similarity[:, 1], similarity[:, 2]).items()})
                    if full_error is not None:
                        scores["full_cosine_max_error"] = full_error
                    for mode in ("single", "batch"):
                        latencies = _query_summary(trials, mode)
                        stages = [row for row in trials if row["mode"] == mode]
                        latencies.update({f"{phase}_mean_s": float(np.mean([row[phase]/row["queries"] for row in stages]))
                                          for phase in STAGES[1:-1]})
                        if case == "B1":
                            bases[runtime, split, mode] = latencies
                        rows.append(dict(by_split, mode=mode, **quality, **ir, **scores, **latencies))
                        if case == "reduced":
                            base = bases[runtime, split, mode]
                            pre_base = preparation_stats[runtime, "B1", d]["median"]
                            pca_query, base_query = latencies["latency_mean_s"], base["latency_mean_s"]
                            amortization.append(dict(by_split, experiment="E8", mode=mode,
                                 preparation_original_s=pre_base, preparation_reduced_s=stats["median"],
                                 preparation_additional_s=stats["median"]-pre_base,
                                 query_original_s=base_query, query_reduced_s=pca_query,
                                 queries_break_even=break_even(pre_base, stats["median"], base_query, pca_query)))
            except (RuntimeError, ValueError, OSError, KeyError) as error:
                failures.append(dict(identity, status="failed", reason=str(error)))
                write_csv(run / "processed" / "failures.csv", failures)
                logging.error("%s %s K=%s: %s", runtime, method, k, error)
    for records, identity_fields in ((rows, ("runtime", "split", "mode")),
                                     (relevance, ("runtime", "split", "query"))):
        centered = {tuple(row[key] for key in identity_fields): row for row in records if row["case"] == "B2"}
        for row in records:
            if row["case"] == "B1":
                counterpart = centered.get(tuple(row[key] for key in identity_fields))
                for cutoff in config["cutoffs"]:
                    row[f"overlap_centered_at_{cutoff}"] = counterpart[f"overlap_original_at_{cutoff}"] if counterpart else None
    candidates = select_dimensions(rows, config)
    for relative, records in (("raw/preprocessing", prep), ("raw/queries", raw),
                              ("raw/relevance", relevance), ("processed/semantic", rows),
                              ("processed/amortization", amortization), ("processed/candidates", candidates)):
        write_csv(run / (relative + ".csv"), records)
    validation = []
    for runtime, method, k in order:
        if k != d or method not in {"EIG", "SVD"}:
            continue
        for split, ids, _ in splits:
            current = rankings.get((runtime, method, k, split))
            baseline = rankings.get((runtime, "B2", d, split))
            if current is None or baseline is None:
                continue
            record = next(row for row in rows if row["runtime"] == runtime and row["method"] == method
                          and row["split"] == split and row["k"] == d)
            validation.append(dict(runtime=runtime, method=method, split=split,
                                   identical_top10_queries=int(np.all(current[:, :10] == baseline[:, :10], axis=1).sum()),
                                   queries=len(ids), full_cosine_max_error=record["full_cosine_max_error"],
                                   passed=record["full_cosine_max_error"] <= 2e-5))
    write_csv(run / "processed" / "full_cosine_validation.csv", validation)
    write_json(run / "metadata" / "completion.json", dict(
        total=len(order), measured=len(order)-len(failures), failed=len(failures),
        elapsed_s=monotonic()-started, full_cosine_failures=sum(not row["passed"] for row in validation)))
    return run


def select_dimensions(rows, config):
    """Choose K from train only, then attach the corresponding test score."""
    candidates = []
    for runtime in sorted({row["runtime"] for row in rows}):
        single = [row for row in rows if row["runtime"] == runtime and row["mode"] == "single"]
        baseline = {row["split"]: float(row["ndcg_at_10"]) for row in single if row["case"] == "B1"}
        if baseline.keys() != {"test", "train"} or baseline["train"] <= 0:
            continue
        for method in ("EIG", "SVD"):
            for threshold in config["loss_thresholds"]:
                eligible = sorted(int(row["k"]) for row in single if row["split"] == "train"
                                  and row["method"] == method and row["case"] == "reduced"
                                  and float(row["ndcg_at_10"]) >= baseline["train"]*(1-threshold))
                selected = eligible[0] if eligible else None
                test = next((row for row in single if row["split"] == "test" and row["method"] == method
                             and int(row["k"]) == selected), None)
                candidates.append(dict(runtime=runtime, method=method, loss_threshold=threshold,
                                       selection_split="train", selected_k=selected,
                                       eligible_k=" ".join(map(str, eligible)),
                                       test_ndcg_at_10=test["ndcg_at_10"] if test else None,
                                       test_baseline_ndcg_at_10=baseline["test"]))
    return candidates


def resume_semantic(config, environment, path, source_id):
    """Repeat failed designs and construct a new result with both attempts traceable."""
    source = select_run(source_id)
    original_config = json.loads((source / "metadata" / "run.json").read_text(encoding="utf-8"))["config"]
    # Deadline controls failure handling rather than the measured operation.
    if ({key: value for key, value in original_config.items() if key != "timeout_s"} !=
            {key: value for key, value in dict(config, protocol_version=PROTOCOL).items()
             if key != "timeout_s"}):
        raise ValueError("Semantic retry requires the original SciFact settings")
    meta = json.loads((source / "metadata" / "embeddings.json").read_text(encoding="utf-8"))
    runtimes = {"MATLAB", "Python"} if environment == "both" else {"MATLAB"}
    expected = {(runtime, method, k) for runtime in runtimes for method, dimensions in
                (("B1", [meta["dimensions"]]), ("B2", [meta["dimensions"]]),
                 ("SVD", [meta["dimensions"], *config["components"]]),
                 ("EIG", [meta["dimensions"], *config["components"]])) for k in dimensions}
    def key(row):
        return row["runtime"], row["method"], int(row["k"])

    def complete(run):
        rows = read_csv(run / "processed" / "semantic.csv")
        observed = {}
        for row in rows:
            if row["status"] == "ok":
                observed.setdefault(key(row), set()).add((row["split"], row["mode"]))
        return {design for design, combinations in observed.items() if len(combinations) == 4}

    existing = complete(source)
    if not existing <= expected:
        raise ValueError("Semantic retry requires the original environment selection")
    missing = expected - existing
    if not missing:
        return source
    retry = evaluate_comparative(config, environment, path, retry=missing)
    recovered_meta = json.loads((retry / "metadata" / "embeddings.json").read_text(encoding="utf-8"))
    if recovered_meta != meta:
        raise ValueError("Semantic inputs differ from the original run")
    recovered = complete(retry) & missing
    output = create_run("semantic-recovered", dict(config, protocol_version=PROTOCOL))
    write_json(output / "metadata" / "sources.json", dict(original=source.name, retry=retry.name,
               recovered_designs=sorted(recovered), missing_designs=sorted(missing - recovered)))
    write_json(output / "metadata" / "embeddings.json", meta)
    for relative in ("raw/preprocessing", "raw/queries", "raw/relevance",
                     "processed/semantic", "processed/amortization"):
        previous = [row for row in read_csv(source / (relative + ".csv")) if key(row) in existing]
        updates = [row for row in read_csv(retry / (relative + ".csv")) if key(row) in recovered]
        records = previous + updates
        write_csv(output / (relative + ".csv"), records)
        if relative == "processed/semantic":
            write_csv(output / "processed" / "candidates.csv", select_dimensions(records, config))
    cosine = read_csv(source / "processed" / "full_cosine_validation.csv")
    cosine += [row for row in read_csv(retry / "processed" / "full_cosine_validation.csv")
               if (row["runtime"], row["method"], meta["dimensions"]) in recovered]
    write_csv(output / "processed" / "full_cosine_validation.csv", cosine)
    attempts = [row for run in (source, retry) for row in read_csv(run / "processed" / "failures.csv")]
    write_csv(output / "processed" / "attempt_failures.csv", attempts)
    write_csv(output / "processed" / "failures.csv", [row for row in attempts if key(row) in missing - recovered])
    timings = [json.loads((run / "metadata" / "completion.json").read_text(encoding="utf-8"))
               for run in (source, retry)]
    write_json(output / "metadata" / "completion.json", dict(
        total=len(expected), measured=len(existing | recovered), failed=len(missing - recovered),
        elapsed_s=sum(record["elapsed_s"] for record in timings),
        full_cosine_failures=sum(row["passed"] != "True" for row in cosine)))
    return output
