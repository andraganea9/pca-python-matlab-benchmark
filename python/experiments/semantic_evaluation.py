"""SciFact compression, cosine retrieval and query cost experiments."""
import json
import logging
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from python.algorithms import PCACovariance, PCASVD
from python.datasets.embedding_generator import embeddings
from python.evaluation.numerical_metrics import reconstruction, storage
from python.evaluation.performance_metrics import summary, timed
from python.evaluation.retrieval import normalize, search
from python.evaluation.semantic_metrics import distortion, overlap, relevance
from python.experiments.amortization import break_even, pareto
from python.utils.result_manager import create_run, write_csv, write_json


def _quality(ranking, qids, documents, qrels, original, centered, cutoffs) -> tuple[dict, list[dict]]:
    per_query = []
    for query, positions, orig, cent in zip(qids, ranking, original, centered):
        judgments = qrels[query]
        if not any(score > 0 for score in judgments.values()):
            continue
        found = documents[positions].tolist()
        row = dict(query=query)
        for cutoff in cutoffs:
            for name, value in relevance(found, judgments, cutoff).items():
                row[f"{name}_at_{cutoff}"] = value
            row[f"precision_at_{cutoff}"] = sum(judgments.get(doc, 0) > 0 for doc in found[:cutoff]) / cutoff
            row[f"overlap_original_at_{cutoff}"] = overlap(found, documents[orig].tolist(), cutoff)
            row[f"overlap_centered_at_{cutoff}"] = overlap(found, documents[cent].tolist(), cutoff)
        per_query.append(row)
    if not per_query:
        raise ValueError("No queries have positive relevance judgments")
    averages = {key: float(np.mean([row[key] for row in per_query]))
                for key in per_query[0] if key != "query"}
    return dict(averages, evaluated_queries=len(per_query), excluded_queries=len(qids)-len(per_query)), per_query


def _prepare(x, method, k, mean):
    if method == "B1":
        model, z = None, x
    elif method == "B2":
        model, z = None, x - mean
    else:
        model = {"EIG": PCACovariance, "SVD": PCASVD}[method](k)
        z = model.fit_transform(x)
    return model, z, normalize(z)


def _search_trials(q, qids, corpus, project, config, identity):
    rows = []
    latest = None
    for repeat in range(config["warmup"] + config["repeats"]):
        for mode, step in (("single", 1), ("batch", config["search_batch_size"])):
            rankings = []
            for start in range(0, len(q), step):
                ranks, measurement = search(q[start:start+step], corpus, max(config["cutoffs"]), project)
                rankings.append(ranks)
                if repeat >= config["warmup"]:
                    rows.append(dict(identity, mode=mode, start_query=qids[start], start_index=start,
                                     repetition=repeat-config["warmup"]+1, **measurement))
            if mode == "batch":
                latest = np.concatenate(rankings)
    return latest, rows


def _query_summary(rows, mode):
    selected = [row for row in rows if row["mode"] == mode]
    durations = [row["total_s"] for row in selected]
    counts = [row["queries"] for row in selected]
    per_query = np.asarray(durations) / counts
    stats = summary(per_query.tolist())
    return dict(latency_mean_s=stats["mean"], latency_median_s=stats["median"],
                latency_std_s=stats["std"], latency_p95_s=float(np.percentile(per_query, 95)),
                latency_p99_s=float(np.percentile(per_query, 99)) if len(per_query) >= 100 else None,
                throughput_qps=sum(counts) / sum(durations))


def evaluate(config: dict) -> Path:
    """Measure B1/B2/B3 and reduced retrieval without tuning on test qrels."""
    cache = embeddings(config)
    x = np.load(cache / "corpus_embeddings.npy", allow_pickle=False)
    all_queries = np.load(cache / "query_embeddings.npy", allow_pickle=False)
    documents = np.asarray(json.loads((cache / "corpus_ids.json").read_text(encoding="utf-8")))
    query_ids = json.loads((cache / "query_ids.json").read_text(encoding="utf-8"))
    lookup = {name: index for index, name in enumerate(query_ids)}
    qrels = json.loads((cache / "qrels.json").read_text(encoding="utf-8"))
    dataset_metadata = json.loads((cache / "embedding_metadata.json").read_text(encoding="utf-8"))
    run = create_run("semantic", config)
    write_json(run / "metadata" / "embeddings.json", dataset_metadata)
    rng = np.random.default_rng(config["seed"])
    combined_rows, raw, relevance_rows, preparation_rows, amortization, candidates = [], [], [], [], [], []
    d = x.shape[1]
    designs = [("B1", d), ("B2", d)]
    reduced = [(method, k) for method in ("EIG", "SVD") for k in [d, *config["components"]]]
    designs.extend(reduced[i] for i in rng.permutation(len(reduced)))
    splits = [name for name in ("dev" if "dev" in qrels else "train", "test") if name in qrels]
    ranks = {}
    base_times = {}
    base_preparation = None
    with threadpool_limits(config["threads"]):
        write_json(run / "metadata" / "backends.json", threadpool_info())
        mean = x.mean(axis=0)
        base_units = normalize(x)
        centered_units = normalize(x - mean)
        for method, k in designs:
            logging.info("SciFact %s, k=%s", method, k)
            case = "B3" if k == d and method in {"EIG", "SVD"} else method if method.startswith("B") else "reduced"
            prepared = []
            for repeat in range(config["warmup"] + config["repeats"]):
                # Include the B2 mean calculation in corpus preprocessing.
                def prepare_trial():
                    return _prepare(x, method, k, x.mean(axis=0) if method == "B2" else mean)
                (model, z, corpus), seconds = timed(prepare_trial)
                if repeat >= config["warmup"]:
                    prepared.append(seconds)
                    preparation_rows.append(dict(method=method, case=case, k=k, preparation_s=seconds,
                                                 repetition=repeat-config["warmup"]+1))
            preparation = summary(prepared)
            if method == "B1":
                base_preparation = preparation
            quality = (dict(explained=float(model.explained_variance_ratio_.sum()),
                            **reconstruction(x, model.inverse_transform(z)),
                            **storage(x, z, model.components_, model.mean_))
                       if model is not None else
                       dict(explained=1.0, mse=0.0, original_bytes=x.nbytes, reduced_bytes=z.nbytes,
                            total_bytes=z.nbytes + (mean.nbytes if method == "B2" else 0), compression=1.0))
            if method == "B1":
                project = lambda q: q
            elif method == "B2":
                project = lambda q: q - mean
            else:
                project = model.transform
            for split in splits:
                qids = sorted(qrels[split])
                q = all_queries[[lookup[key] for key in qids]]
                identity = dict(method=method, case=case, k=k, split=split)
                ranking, trials = _search_trials(q, qids, corpus, project, config, identity)
                raw.extend(trials)
                if case in {"B1", "B2"}:
                    ranks[split, case] = ranking
                original = ranks[split, "B1"]
                centered = ranks.get((split, "B2"), original)
                ir, per_query = _quality(ranking, qids, documents, qrels[split], original, centered, config["cutoffs"])
                relevance_rows.extend(dict(identity, **row) for row in per_query)
                # Reuse the same query-document pairs for every representation.
                pair_rng = np.random.default_rng(config["seed"])
                qi = pair_rng.integers(len(q), size=config["distortion_pairs"])
                di = pair_rng.integers(len(x), size=len(qi))
                baseline = np.einsum("ij,ij->i", normalize(q)[qi], base_units[di])
                centered_baseline = np.einsum("ij,ij->i", normalize(q-mean)[qi], centered_units[di])
                compressed = np.einsum("ij,ij->i", normalize(project(q))[qi], corpus[di])
                similarity = distortion(baseline, compressed)
                similarity.update({f"centered_{key}": value
                                   for key, value in distortion(centered_baseline, compressed).items()})
                if case == "B3":
                    centered_scores = normalize(q-mean) @ centered_units.T
                    error = np.max(np.abs(centered_scores - normalize(project(q)) @ corpus.T))
                    similarity["full_cosine_max_error"] = float(error)
                    if error > 2e-5:
                        logging.warning("Full-dimensional cosine equivalence exceeded tolerance: %g", error)
                for mode in ("single", "batch"):
                    measured = _query_summary(trials, mode)
                    if method == "B1":
                        base_times[split, mode] = measured
                    combined_rows.append(dict(identity, mode=mode, **ir, **quality, **similarity, **measured))
                    if case == "reduced":
                        base = base_times[split, mode]
                        original_pre = base_preparation["median"]
                        original_s, reduced_s = base["latency_mean_s"], measured["latency_mean_s"]
                        amortization.append(dict(identity, mode=mode, preparation_original_s=original_pre,
                                                 preparation_reduced_s=preparation["median"],
                                                 preparation_additional_s=preparation["median"]-original_pre,
                                                 preparation_original_std_s=base_preparation["std"],
                                                 preparation_reduced_std_s=preparation["std"],
                                                 query_original_s=original_s, query_reduced_s=reduced_s,
                                                 query_original_std_s=base["latency_std_s"],
                                                 query_reduced_std_s=measured["latency_std_s"],
                                                 queries_break_even=break_even(original_pre, preparation["median"],
                                                                               original_s, reduced_s)))
    # Baseline B1 ranks predate B2, so compute their centered overlap from B2 versus B1.
    for row in combined_rows:
        if row["case"] == "B1":
            centered_row = next(other for other in combined_rows if other["case"] == "B2"
                                and other["split"] == row["split"] and other["mode"] == row["mode"])
            for cutoff in config["cutoffs"]:
                row[f"overlap_centered_at_{cutoff}"] = centered_row[f"overlap_original_at_{cutoff}"]
    for row in relevance_rows:
        if row["case"] == "B1":
            counterpart = next(other for other in relevance_rows if other["case"] == "B2"
                               and other["split"] == row["split"] and other["query"] == row["query"])
            for cutoff in config["cutoffs"]:
                row[f"overlap_centered_at_{cutoff}"] = counterpart[f"overlap_original_at_{cutoff}"]
    single = [row for row in combined_rows if row["mode"] == "single"]
    selection_split = splits[0]
    base = {row["split"]: row["ndcg_at_10"] for row in single if row["case"] == "B1"}
    for method in ("EIG", "SVD"):
        for threshold in config["loss_thresholds"]:
            eligible = sorted(row["k"] for row in single if row["split"] == selection_split
                              and row["case"] == "reduced" and row["method"] == method
                              and base[selection_split] > 0
                              and row["ndcg_at_10"] >= base[selection_split] * (1-threshold))
            selected = eligible[0] if eligible else None
            test = next((row for row in single if row["split"] == "test" and row["method"] == method
                         and row["k"] == selected), None)
            candidates.append(dict(method=method, loss_threshold=threshold, selection_split=selection_split,
                                   exploratory=selection_split == "test", eligible_k=" ".join(map(str, eligible)),
                                   selected_k=selected, test_ndcg_at_10=test["ndcg_at_10"] if test else None,
                                   test_baseline_ndcg_at_10=base["test"]))
    write_csv(run / "raw" / "queries.csv", raw)
    write_csv(run / "raw" / "relevance.csv", relevance_rows)
    write_csv(run / "raw" / "preprocessing.csv", preparation_rows)
    write_csv(run / "processed" / "semantic.csv", combined_rows)
    write_csv(run / "processed" / "amortization.csv", amortization)
    write_csv(run / "processed" / "candidates.csv", candidates)
    write_csv(run / "processed" / "pareto.csv", pareto([row for row in single if row["split"] == "test"]))
    return run
