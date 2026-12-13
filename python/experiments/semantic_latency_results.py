"""Validation, descriptive summaries and publication artifacts for E7-S."""
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.io import loadmat

from python.evaluation.performance_metrics import summary
from python.experiments.amortization import break_even
from python.experiments.semantic_evaluation import _quality
from python.experiments.semantic_latency import DESIGNS, HISTORICAL, LABELS, STAGES
from python.utils.result_manager import read_csv, write_csv, write_json

QUALITY = ("ndcg_at_10", "recall_at_10", "mrr_at_10", "overlap_original_at_10",
           "overlap_centered_at_10")
MODES = ("single", "batch")
CONTROLS = ("native", "C", "F", "convert_native", "convert_C", "convert_F",
            "sort_real", "sort_shared")
PRELIMINARY = Path("results/20261205-152721-semantic-0ac9b7")
RECOVERED = Path("results/20261205-220959-semantic-recovered-62410c")


def validate_semantics(root, rounds, queries, docs, qrels, pilot):
    historical = {(row["runtime"], row["method"], int(row["k"])): row
                  for row in read_csv(HISTORICAL / "processed/semantic.csv")
                  if row["split"] == "test" and row["mode"] == "batch"}
    previous = {(row["runtime"], row["method"], int(row["k"]), row["query"]): row
                for row in read_csv(HISTORICAL / "raw/relevance.csv") if row["split"] == "test"}
    rows, changes = [], []
    for number, result in enumerate(rounds, 1):
        for runtime, details in result.items():
            ranks = details["payload"]["ranks"].astype(np.int64) - 1
            if (ranks.shape != (6, len(queries), 100) or (ranks < 0).any() or (ranks >= len(docs)).any()
                    or (np.diff(np.sort(ranks, axis=-1), axis=-1) == 0).any()):
                raise ValueError(f"Invalid {runtime} rankings")
            for index, (method, k) in enumerate(DESIGNS):
                metrics, per_query = _quality(ranks[index], queries, docs, qrels, ranks[0], ranks[1], [10])
                old = historical[runtime, method, k]
                identity = dict(round=number, runtime=runtime, representation=LABELS[index], method=method, k=k)
                record = dict(identity, evaluated_queries=metrics["evaluated_queries"],
                              exact_top10_vs_B2=int(np.all(ranks[index, :, :10] == ranks[1, :, :10], axis=1).sum()),
                              max_cosine_error_vs_B2=float(details["payload"]["errors"][index]),
                              historical_max_cosine_error_vs_B2=old["full_cosine_max_error"],
                              synthetic_tie_order_correct=True)
                for key in QUALITY:
                    record[key] = metrics[key]
                    record["historical_" + key] = float(old[key])
                    record["delta_" + key] = metrics[key] - float(old[key])
                for observation in per_query:
                    query = observation["query"]
                    baseline = previous[runtime, method, k, query]
                    for key in QUALITY:
                        current, reference = observation[key], float(baseline[key])
                        if abs(current - reference) > 1e-12:
                            changes.append(dict(identity, query=query, metric=key,
                                                current=current, historical=reference))
                rows.append(record)
    write_csv(root / "processed/semantic_validation.csv", rows)
    write_csv(root / "processed/semantic_differences.csv", changes)
    if changes or any(row["representation"].startswith("B3") and (
        row["exact_top10_vs_B2"] != len(queries) or row["max_cosine_error_vs_B2"] > 2e-5
    ) for row in rows):
        raise ValueError(f"Semantic validation differs from the original E7 results: {root}")


def stats(values):
    base = summary(values)
    return dict(base, p95=float(np.percentile(values, 95)), valid=len(values),
                iqr=base["p75"] - base["p25"], cv=base["std"] / base["mean"] if base["mean"] else None)


def collect(root, rounds, queries, config):
    timing, order, memory, controls, prep, instrumentation, sessions = [], [], [], [], [], [], []
    warmup = config["warmup"]
    n = config["timing_queries"]
    batch = config["search_batch_size"]
    for number, result in enumerate(rounds, 1):
        for runtime_order, (runtime, details) in enumerate(result.items(), 1):
            payload = details["payload"]
            sessions.append({key: details[key] for key in ("metadata", "elapsed_s", "input_file_sha256")}
                            | dict(runtime=runtime, round=number, runtime_order=runtime_order))
            common = dict(round=number, runtime=runtime)
            for block, sequence in enumerate(details["order"], 1):
                for position, index in enumerate(sequence, 1):
                    for mode in ((0, 1) if block % 2 else (1, 0)):
                        order.append(dict(common, runtime_order=runtime_order, block=block, position=position,
                                          mode=MODES[mode], representation=LABELS[index],
                                          phase="warmup" if block <= warmup else "measured",
                                          repetition=block - warmup if block > warmup else None))
            memory.extend(dict(common, **row) for row in details["memory"])
            if runtime == "MATLAB":
                for index, matrices in enumerate(payload["memory"]):
                    for name, (m, d, size) in zip(("input_corpus", "corpus_unit", "corpus_transpose",
                                                   "query_projected"), matrices, strict=True):
                        memory.append(dict(common, representation=LABELS[index], role=name,
                                           shape=[int(m), int(d)], bytes=int(size), dtype="single",
                                           column_major=True))
            values = payload["timings"]
            count = 6 * config["repeats"] * (n + (n + batch - 1) // batch)
            if values.shape != (count, 12) or not np.isfinite(values).all() or (values[:, 6:] < 0).any():
                raise ValueError(f"Invalid timing count or duration for {common}")
            if (values[:, 10:] <= 0).any() or (payload["prep"][:, 3] <= 0).any():
                raise ValueError(f"Non-positive total or preparation durations for {common}")
            expected = {(b, p, int(i)+1, m, start+1, min(step, n-start))
                        for b, sequence in enumerate(details["order"], 1) if b > warmup
                        for p, i in enumerate(sequence, 1)
                        for m, step in enumerate((1, batch), 1) for start in range(0, n, step)}
            if {tuple(row[:6]) for row in values} != expected:
                raise ValueError(f"Invalid or duplicate timing identities for {common}")
            for block, pos, index, mode, first, count, *stages in values:
                slot = slice(int(first)-1, int(first)-1+int(count))
                timing.append(dict(common, repetition=int(block)-warmup, position=int(pos),
                                   representation=LABELS[int(index)-1], mode=MODES[int(mode)-1],
                                   start_index=int(first)-1, start_query=queries[slot.start],
                                   query_ids="|".join(queries[slot]), queries=int(count),
                                   **dict(zip(STAGES, stages, strict=True))))
            for block, pos, index, mode, first, kind, value in payload["controls"]:
                controls.append(dict(common, repetition=int(block)-warmup, position=int(pos),
                                     representation=LABELS[int(index)-1], mode=MODES[int(mode)-1],
                                     start_query=queries[int(first)-1], test=CONTROLS[int(kind)-1], seconds=value))
            for block, pos, index, value in payload["prep"]:
                prep.append(dict(common, repetition=int(block)-warmup, position=int(pos),
                                 representation=LABELS[int(index)-1], seconds=value))
            instrumentation.append(dict(common, **stats(payload["overhead"])))
    for path, rows in (("raw/timings", timing), ("raw/execution_order", order), ("raw/memory_layout", memory),
                       ("raw/microbenchmarks", controls), ("raw/preprocessing", prep),
                       ("processed/timer_overhead", instrumentation)):
        write_csv(root / (path + ".csv"), rows)
    write_json(root / "metadata/sessions.json", sessions)


def grouped(rows, *keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return groups


def latency(rows, keys, batch_size):
    records = []
    for group, samples in grouped(rows, *keys).items():
        identity = dict(zip(keys, group, strict=True))
        for stage in STAGES:
            for unit in ("per_query", "per_call"):
                durations = [float(row[stage]) for row in samples
                             if unit == "per_query" or row["mode"] == "single"
                             or int(row["queries"]) == batch_size]
                if not durations:
                    continue
                values = ([float(row[stage]) / int(row["queries"]) for row in samples]
                          if unit == "per_query" else durations)
                throughput = (sum(int(row["queries"]) for row in samples) / sum(durations)
                              if unit == "per_query" and stage == "total" else None)
                records.append(dict(identity, stage=stage, unit=unit, **stats(values),
                                    throughput_qps=throughput))
    return records


def paired(rows):
    results = []
    baselines = (("B1", "B3 EIG"), ("B1", "B3 SVD"), ("B2", "B3 EIG"), ("B2", "B3 SVD"),
                 ("B3 EIG", "PCA128 EIG"), ("B3 SVD", "PCA128 SVD"),
                 ("B1", "PCA128 EIG"), ("B1", "PCA128 SVD"))
    for (runtime, round_id, mode), samples in grouped(rows, "runtime", "round", "mode").items():
        grids = {key[0]: {(r["repetition"], r["start_index"]): r for r in group}
                 for key, group in grouped(samples, "representation").items()}
        for left, right in baselines:
            for stage in STAGES[:5]:
                a, b = grids[left], grids[right]
                if a.keys() != b.keys():
                    raise ValueError("Unpaired timing blocks")
                deltas = [(float(a[key][stage]) - float(b[key][stage])) / int(a[key]["queries"]) for key in a]
                a_median = np.median([float(r[stage]) / int(r["queries"]) for r in a.values()])
                b_median = np.median([float(r[stage]) / int(r["queries"]) for r in b.values()])
                results.append(dict(runtime=runtime, round=round_id, mode=mode, left=left, right=right,
                                    stage=stage, ratio_of_medians=a_median/b_median if b_median else None,
                                    **stats(deltas)))
    return results


def amortization(timing, prep):
    results = []
    for (runtime, round_id, mode), samples in grouped(timing, "runtime", "round", "mode").items():
        pre = {key[0]: np.median([float(r["seconds"]) for r in values])
               for key, values in grouped([r for r in prep if r["runtime"] == runtime and r["round"] == round_id],
                                          "representation").items()}
        per_query = {key[0]: [float(r["total"]) / int(r["queries"]) for r in values]
                     for key, values in grouped(samples, "representation").items()}
        for solver in ("EIG", "SVD"):
            model = f"PCA128 {solver}"
            for aggregation, statistic in (("historical_mean", np.mean), ("alternative_median", np.median)):
                original, reduced = statistic(per_query["B1"]), statistic(per_query[model])
                results.append(dict(source="E7-S", runtime=runtime, round=round_id, method=solver, mode=mode,
                                    aggregation=aggregation, preparation_original_s=pre["B1"],
                                    preparation_reduced_s=pre[model], query_original_s=original,
                                    query_reduced_s=reduced,
                                    queries_break_even=break_even(pre["B1"], pre[model], original, reduced)))
    return results


def historical_amortization():
    for source, folder in (("initial_python", PRELIMINARY), ("preliminary", RECOVERED), ("final_E8", HISTORICAL)):
        for row in read_csv(folder / "processed/amortization.csv"):
            if row["k"] == "128" and row["split"] == "test":
                yield dict(source=source, runtime=row.get("runtime", "Python"), method=row["method"],
                           mode=row["mode"], aggregation="historical_mean",
                           **{key: row.get(key) for key in ("preparation_original_s", "preparation_reduced_s",
                                                           "query_original_s", "query_reduced_s",
                                                           "queries_break_even")})


def collect_query_conversion(root, config):
    path = root / "raw/query_layout_conversion.csv"
    records = []
    for round_id in range(1, config["rounds"] + 1):
        folder = root / f"round-{round_id}" / "python"
        result = folder / "query_conversion.mat"
        if not result.is_file():
            with (folder / "query_conversion.log").open("w") as log:
                subprocess.run([sys.executable, "-m", "python.experiments.semantic_latency",
                                str(folder / "input.mat"), str(result), str(folder / "settings.json"),
                                "--query-copy-only"], stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=config["timeout_s"])
        values = loadmat(result, simplify_cells=True)["records"]
        n = config["timing_queries"]
        batch = config["search_batch_size"]
        expected = 6 * config["repeats"] * 3 * (n + (n + batch - 1) // batch)
        if values.shape != (expected, 9) or not np.isfinite(values).all() or (values[:, -1] < 0).any():
            raise ValueError("Invalid query layout conversion results")
        for block, position, index, mode, first, count, layout, copied, duration in values:
            records.append(dict(round=round_id, repetition=int(block)-config["warmup"],
                                position=int(position), representation=LABELS[int(index)-1],
                                mode=MODES[int(mode)-1], start_index=int(first)-1, queries=int(count),
                                layout=CONTROLS[int(layout)], copied=bool(copied), seconds=duration))
    write_csv(path, records)
    keys = ("representation", "mode", "layout", "round")
    aggregated = [dict(zip(keys, group, strict=True), copies=sum(row["copied"] for row in samples),
                       **stats([row["seconds"] for row in samples]))
                  for group, samples in grouped(records, *keys).items()]
    write_csv(root / "processed/query_layout_conversion.csv", aggregated)
    return len(records)


def finish(root, config, pilot, duration):
    timing = read_csv(root / "raw/timings.csv")
    if pilot:
        write_json(root / "metadata/completion.json", dict(failed=0, timing_calls=len(timing), elapsed_s=duration))
        return
    from python.experiments.semantic_latency_report import publish

    query_conversion_samples = collect_query_conversion(root, config)
    keys = ("runtime", "representation", "mode")
    combined = latency(timing, keys, config["search_batch_size"])
    by_round = latency(timing, (*keys, "round"), config["search_batch_size"])
    comparisons = paired(timing)
    control_rows = read_csv(root / "raw/microbenchmarks.csv")
    control_keys = (*keys, "test")
    controls = []
    for grouping in (control_keys, (*control_keys, "round")):
        for group, rows in grouped(control_rows, *grouping).items():
            controls.append(dict(zip(grouping, group, strict=True), **stats([float(r["seconds"]) for r in rows])))
    positions = []
    for group, rows in grouped(timing, *keys, "round", "repetition", "position").items():
        positions.append(dict(zip((*keys, "round", "repetition", "position"), group, strict=True),
                              **stats([float(r["total"])/int(r["queries"]) for r in rows])))
    e8 = amortization(timing, read_csv(root / "raw/preprocessing.csv"))
    history = [*historical_amortization(), *e8]
    main = [row for row in combined if row["stage"] == "total" and row["unit"] == "per_query"]
    for path, rows in (("processed/latency_summary", combined), ("processed/round_summary", by_round),
                       ("processed/stage_breakdown", [r for r in combined if r["stage"] in STAGES[:4]]),
                       ("processed/layout_comparison", controls), ("processed/order_effect", positions),
                       ("processed/paired_comparisons", comparisons), ("processed/amortization", e8),
                       ("tables/comparative_latency", main), ("tables/amortization_comparison", history)):
        write_csv(root / (path + ".csv"), rows)
    publish(root, main, by_round, combined, comparisons, controls, positions, history)
    write_json(root / "metadata/completion.json",
               dict(failed=0, timing_calls=len(timing), configurations=12, configuration_rounds=36,
                    microbenchmark_samples=len(control_rows), query_conversion_samples=query_conversion_samples,
                    elapsed_s=duration))
