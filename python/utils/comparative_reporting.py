"""Comparison tables and figures joined only on matching protocol and payload."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from python.utils.result_manager import create_run, read_csv, write_csv

KEY = ("experiment", "n", "d", "k", "dtype", "kind", "condition", "threads", "example", "seed",
       "matrix_sha256", "query_matrix_sha256", "protocol_version", "split", "mode")


def matched(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("status") == "ok" and row.get("matrix_sha256") and row.get("protocol_version"):
            groups[tuple(row.get(key, "") for key in KEY)].append(row)
    for group in groups.values():
        if {row["runtime"] for row in group} == {"Python", "MATLAB"}:
            yield group


def per_query_intervals(rows, seed=42):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        if row.get("status") == "ok":
            key = tuple(row.get(field, "") for field in KEY) + (row["method"],)
            groups[key][row["runtime"]][row["query"]] = float(row["ndcg_at_10"])
    rng = np.random.default_rng(seed)
    for key, runtimes in groups.items():
        python, matlab = runtimes.get("Python", {}), runtimes.get("MATLAB", {})
        if not python or python.keys() != matlab.keys():
            continue
        differences = np.array([matlab[q] - python[q] for q in sorted(python)])
        boot = differences[rng.integers(len(differences), size=(2000, len(differences)))].mean(axis=1)
        low, high = np.percentile(boot, [2.5, 97.5])
        yield dict(zip(KEY + ("method",), key), queries=len(differences), difference=float(differences.mean()),
                   ci_low=float(low), ci_high=float(high), direction="MATLAB-Python")


def speedups(groups):
    for group in groups:
        table = {(row["runtime"], row["method"]): row for row in group}
        pairs = [(r, (r, "SVD"), (r, "EIG")) for r in ("Python", "MATLAB")]
        pairs += [(m, ("Python", m), ("MATLAB", m)) for m in ("EIG", "SVD")]
        for label, top, bottom in pairs:
            if top not in table or bottom not in table:
                continue
            for metric in ("fit_s_median", "transform_s_median", "inverse_s_median", "fit_transform_s_median"):
                denominator = float(table[bottom][metric])
                if denominator > 0:
                    yield dict({key: group[0].get(key) for key in KEY}, comparison=label, metric=metric,
                               numerator=" ".join(top), denominator=" ".join(bottom),
                               speedup=float(table[top][metric])/denominator)


def stability_reference(run):
    """Recompute the double reference spectrum from each verified E5 payload."""
    manifest = run / "inputs" / "manifest.json"
    if not manifest.is_file():
        return []
    from threadpoolctl import threadpool_limits
    records, seen = [], set()
    with threadpool_limits(1):
        for case in json.loads(manifest.read_text(encoding="utf-8"))["cases"]:
            if case["experiment"] != "E5" or case["status"] != "ok" or case["matrix"] in seen:
                continue
            seen.add(case["matrix"])
            path = manifest.parent / case["matrix"]
            x = np.load(path.with_suffix(".npy"), allow_pickle=False)
            metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            canonical = np.ascontiguousarray(x, dtype=x.dtype.newbyteorder("<"))
            checksum = hashlib.sha256(memoryview(canonical).cast("B")).hexdigest()
            if checksum != metadata["checksum_sha256"] or x.shape != (case["n"], case["d"]):
                raise ValueError(f"Invalid reference payload for {path.name}")
            x = x.astype("float64", copy=False)
            singular = np.linalg.svd(x-x.mean(axis=0), compute_uv=False)
            theoretical = metadata["theoretical_eigenvalues"]
            for index, value in enumerate(singular):
                records.append(dict(matrix_sha256=checksum, component=index+1, dtype=case["dtype"],
                                    condition_target=case["condition"], condition_effective=metadata["condition_effective"],
                                    theoretical=theoretical[index] if index < len(theoretical) else 0,
                                    effective_float64=float(value**2/(len(x)-1))))
    return records


def report_comparative(run, second=None):
    """Report one comparative run or align two runs with identical settings."""
    runs = [run]
    runtimes = [None]
    if second is not None:
        runs.append(second)
        runtimes = ["Python", "MATLAB"]
        metadata = [json.loads((r / "metadata" / "run.json").read_text(encoding="utf-8"))["config"] for r in runs]
        profiles = [{key: value for key, value in item.items() if key != "environment"} for item in metadata]
        if profiles[0] != profiles[1] or not profiles[0].get("protocol_version"):
            raise ValueError("Runs must use identical comparative protocol and settings")
        run = create_run("comparison", dict(profiles[0], source_runs=[r.name for r in runs]))

    def source_rows(relative):
        return [row for source, runtime in zip(runs, runtimes)
                for row in read_csv(source / relative) if runtime is None or row.get("runtime") == runtime]

    data = {}
    counts = {}
    for filename in ("numerical", "semantic", "amortization"):
        rows = source_rows(f"processed/{filename}.csv")
        counts[filename] = (len(rows), sum(row.get("status") != "ok" for row in rows))
        groups = list(matched(rows))
        data[filename] = groups
        write_csv(run / "tables" / f"comparative_{filename}.csv", [row for group in groups for row in group])
    ratios = list(speedups(data["numerical"]))
    thread_metrics = []
    numerical = [row for group in data["numerical"] for row in group if row["experiment"] == "E9"]
    baseline = {(row["runtime"],row["method"],row["matrix_sha256"]): float(row["fit_transform_s_median"])
                for row in numerical if row["threads"] == "1"}
    for row in numerical:
        key = (row["runtime"],row["method"],row["matrix_sha256"])
        elapsed = float(row["fit_transform_s_median"])
        if key in baseline and elapsed > 0:
            ratio = baseline[key]/elapsed
            thread_metrics.append(dict(runtime=key[0], method=key[1], matrix_sha256=key[2],
                                       threads=row["threads"], speedup=ratio, efficiency=ratio/int(row["threads"])))
    write_csv(run / "tables" / "speedups.csv", ratios)
    write_csv(run / "tables" / "thread_speedups.csv", thread_metrics)
    write_csv(run / "tables" / "paired_ndcg_bootstrap.csv",
              list(per_query_intervals(source_rows("raw/relevance.csv"))))
    write_csv(run / "tables" / "stability_reference.csv", stability_reference(runs[0]))
    path = run / "comparative_report.md"
    lines = ["# Raport comparativ PCA", "", f"Rulări sursă {' și '.join(r.name for r in runs)}.", "",
             "| Tabel | Rânduri sursă | Status diferit de ok | Configurații cu ambele medii |",
             "| --- | ---: | ---: | ---: |"]
    for name, (total, failed) in counts.items():
        lines.append(f"| {name} | {total} | {failed} | {len(data[name])} |")
    lines.extend(["", "Timpii sunt în secunde, memoria în bytes și metricile de calitate sunt proporții.",
                  "Speedup-ul pe metodă este mediana Python / mediana MATLAB. Speedup-ul pe mediu este SVD / EIG.",
                  "Intervalul nDCG este un bootstrap pereche al diferenței MATLAB − Python, pe aceleași interogări.",
                  "Repetările timpilor se interpretează descriptiv din cauza dependenței temporale."])
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return path


def plot_comparative(run):
    from python.visualization.generate_figures import save, theory
    from matplotlib import pyplot as plt

    output = Path("figures") / run.name
    numerical = read_csv(run / "tables" / "comparative_numerical.csv") or read_csv(run / "processed" / "numerical.csv")
    semantic = read_csv(run / "tables" / "comparative_semantic.csv") or read_csv(run / "processed" / "semantic.csv")
    amortization = read_csv(run / "tables" / "comparative_amortization.csv") or read_csv(run / "processed" / "amortization.csv")
    if any(row["experiment"] == "E1" for group in matched(numerical) for row in group):
        theory(output)

    def plot(records, name, x, ys, logx=False, logy=()):
        records = [row for group in matched(records) for row in group if row["method"] in {"EIG", "SVD"}]
        if not records:
            return
        fig, axes = plt.subplots((len(ys)+1)//2, 2, figsize=(10, 3.2*((len(ys)+1)//2)), squeeze=False)
        for column, ax in zip(ys, axes.flat):
            for runtime, color in (("Python", "tab:blue"), ("MATLAB", "tab:orange")):
                for method, line in (("EIG", "-"), ("SVD", "--")):
                    points = sorted((float(row[x]), float(row[column])) for row in records
                                    if row["runtime"] == runtime and row["method"] == method
                                    and row.get(x) and row.get(column)
                                    and (column not in logy or float(row[column]) > 0))
                    if points:
                        ax.plot(*zip(*points), marker="o", linestyle=line, color=color, label=f"{runtime} {method}")
            ax.set(xlabel=x, ylabel=column.replace("_", " "))
            if logx:
                ax.set_xscale("log")
            if column in logy and ax.lines:
                ax.set_yscale("log")
            if ax.lines:
                ax.legend(fontsize="small")
            ax.grid(alpha=.22)
        for ax in list(axes.flat)[len(ys):]:
            ax.set_visible(False)
        fig.tight_layout()
        save(fig, output / name)

    timings = ("fit_s_median", "transform_s_median", "inverse_s_median", "fit_transform_s_median",
               "fit_s_iqr", "rss_peak_bytes", "rss_delta_bytes", "estimated_workspace_bytes",
               "components_bytes", "total_bytes")
    for experiment, field in (("E2", "n"), ("E3", "d"), ("E6", "k"), ("E9", "threads")):
        selected = [row for row in numerical if row["experiment"] == experiment]
        regimes = (("tall", "wide") if experiment == "E3" else
                   ("gaussian", "latent") if experiment == "E6" else ("all",))
        for regime in regimes:
            group = [row for row in selected if regime == "all" or regime == row["kind"]
                     or experiment == "E3" and regime == ("tall" if int(row["n"]) >= int(row["d"]) else "wide")]
            columns = timings + (("explained", "relative_error") if experiment == "E6" else ())
            plot(group, f"{experiment}_{regime}", field, columns, logy=("fit_s_median", "fit_transform_s_median"))
    for dtype in ("float32", "float64"):
        for k in sorted({row["k"] for row in numerical if row["experiment"] == "E5"}, key=int):
            group = [row for row in numerical if row["experiment"] == "E5" and row["dtype"] == dtype and row["k"] == k]
            columns = ("eigen_abs_max", "tail_eigen_rel_max", "orthogonality", "subspace", "negatives", "relative_error")
            plot(group, f"E5_{dtype}_k{k}", "condition", columns, True, ("eigen_abs_max", "tail_eigen_rel_max"))
        group = [row for row in numerical if row["experiment"] == "E4" and row["dtype"] == dtype]
        plot(group, f"E4_{dtype}", "n", ("fit_s_median", "eigen_abs_max", "orthogonality", "relative_error"))
    selected = [row for row in semantic if row["split"] == "test" and row["mode"] == "single"]
    quality = ("ndcg_at_10", "recall_at_10", "mrr_at_10", "overlap_original_at_10", "latency_median_s",
               "projection_s_mean_s", "cosine_rmse", "total_bytes")
    plot(selected, "E7_SciFact", "k", quality)
    plot(selected, "E7_varianță", "explained", ("ndcg_at_10",))
    plot(selected, "E7_stocare", "total_bytes", ("ndcg_at_10",))
    for mode in ("single", "batch"):
        selected = [row for row in amortization if row["split"] == "test" and row["mode"] == mode]
        plot(selected, f"E8_{mode}", "k", ("queries_break_even", "preparation_additional_s"))
    ratios = list(speedups(matched(numerical)))
    sc = [row for row in ratios if row["metric"] == "fit_transform_s_median"
          and row["experiment"] in {"E2", "E3", "E9"}]
    if sc:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, experiment, field in zip(axes, ("E2", "E3", "E9"), ("n", "d", "threads")):
            for label in ("EIG", "SVD", "Python", "MATLAB"):
                points = sorted((int(row[field]), row["speedup"]) for row in sc
                                if row["experiment"] == experiment and row["comparison"] == label
                                and (experiment != "E3" or int(row["n"]) >= int(row["d"])))
                if points:
                    ax.plot(*zip(*points), marker="o", label=label)
            ax.axhline(1, linewidth=1, color="grey")
            ax.set(title=experiment, xlabel=field, ylabel="Median fit + transform speedup")
            if ax.get_legend_handles_labels()[1]:
                ax.legend()
        fig.tight_layout()
        save(fig, output / "speedup")
    return output
