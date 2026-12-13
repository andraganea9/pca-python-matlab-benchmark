"""Render scientific figures with a non-interactive backend."""
from pathlib import Path
import os

# Give headless Windows runs a writable cache inside the project.
os.environ.setdefault("MPLCONFIGDIR", str(Path("figures/.mpl-cache").resolve()))

import matplotlib
matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np

from python.algorithms import PCASVD
from python.experiments.correctness import validation_cases
from python.utils.reporting import paired
from python.utils.result_manager import read_csv


def save(figure, path: Path) -> None:
    """Save raster and vector versions of a figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for extension in (".png", ".pdf"):
        figure.savefig(path.with_suffix(extension), dpi=300, bbox_inches="tight")
    plt.close(figure)


def theory(output: Path) -> None:
    """Illustrate projection and reconstruction on the imperfect 2D example."""
    x = validation_cases()["imperfect"][0]
    full = PCASVD().fit(x)
    model = PCASVD(1).fit(x)
    rebuilt = model.inverse_transform(model.transform(x))
    fig, ax = plt.subplots(layout="constrained")
    ax.scatter(*x.T, label="Observații")
    ax.scatter(*rebuilt.T, marker="x", label="Reconstrucție")
    for start, end in zip(x, rebuilt):
        ax.plot(*np.stack([start, end]).T, color="0.65", linestyle=":")
    for index, direction in enumerate(full.components_.T, 1):
        endpoints = full.mean_ + np.array([-4, 4])[:, None] * direction
        ax.plot(*endpoints.T, label=f"CP{index}")
    ax.set(title="Proiecție și reconstrucție PCA", xlabel="Caracteristica 1", ylabel="Caracteristica 2", aspect="equal")
    ax.legend()
    save(fig, output / "numerical" / "projection")
    fig, axes = plt.subplots(1, 2, layout="constrained")
    index = np.arange(1, len(full.eigenvalues_) + 1)
    axes[0].plot(index, full.eigenvalues_, "o-")
    axes[0].set(title="Spectrul", ylabel="Valoarea proprie", xlabel="Componenta")
    axes[1].plot(index, 100 * np.cumsum(full.explained_variance_ratio_), "o-")
    axes[1].set(title="Varianța cumulativă", ylabel="Varianța explicată (%)", xlabel="Componenta")
    save(fig, output / "numerical" / "spectrum_example")


COLORS = {"EIG": "#1f5a89", "SVD": "#bd521c", "Scikit-learn": "#557248", "B1": "#333333", "B2": "#767676"}
MARKERS = {"EIG": "o", "SVD": "s", "Scikit-learn": "D", "B1": "x", "B2": "^"}


def _panels(rows, group, x, xlabel, panels, path):
    """Draw related quantitative measures with shared grouping conventions."""
    if not rows:
        return
    fig, axes = plt.subplots(1, len(panels), squeeze=False, figsize=(4.8*len(panels), 3.75), layout="constrained")
    for ax, (metric, ylabel, scale, error, factor) in zip(axes[0], panels):
        for label in sorted({group(row) for row in rows}):
            subset = [row for row in rows if group(row) == label and row.get(metric) not in (None, "")
                      and (scale != "log" or float(row[metric]) > 0)]
            subset.sort(key=lambda row: float(row[x]))
            if not subset:
                continue
            method = label.split(" · ")[0]
            xs = [float(row[x]) for row in subset]
            ys = [factor*float(row[metric]) for row in subset]
            err = [factor*float(row.get(error) or 0) for row in subset] if error else None
            marker_only = xs.count(xs[0]) == len(xs) or x in {"explained", "latency_median_s"}
            ax.errorbar(xs, ys, yerr=err, marker=MARKERS.get(method, "o"), color=COLORS.get(method),
                        label=label, linestyle="none" if marker_only else ("--" if "float32" in label else "-"),
                        capsize=2)
        if x == "condition":
            ax.set_xscale("log")
        ax.set_yscale(scale)
        ax.set(xlabel=xlabel, ylabel=ylabel, title=ylabel)
        ax.grid(alpha=0.24)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize="small")
    save(fig, path)


def _numerical(run, output):
    rows = [r for r in read_csv(run / "processed/numerical.csv") if r["status"] == "ok"]
    performance, numerical = output / "performance", output / "numerical"
    time_rss = [("fit_transform_s_median", "Fit și proiecție (ms)", "linear", "fit_transform_s_std", 1000),
                ("rss_delta_bytes", "Creșterea RSS (MiB)", "linear", None, 2**-20)]
    for experiment, key, label in (("E2", "n", "Observații N"), ("E3", "d", "Caracteristici D")):
        data = [r for r in rows if r["experiment"] == experiment]
        group = lambda r: r["method"] + (" · N<D" if int(r["n"]) < int(r["d"]) else "")
        _panels(data, group, key, label, time_rss, performance / experiment)
        speed = [r for r in paired(data) if r["speedup"] is not None]
        _panels(speed, lambda r: "N<D" if int(r["n"]) < int(r["d"]) else "N≥D",
                key, label, [("speedup", "Speedup SVD/EIG", "linear", None, 1)],
                performance / f"{experiment}_speedup")
    e4 = [r for r in rows if r["experiment"] == "E4"]
    _panels(e4, lambda r: f"{r['method']} · {r['dtype']}", "n", "Observații N",
            time_rss, performance / "E4_precision")
    e5 = [r for r in rows if r["experiment"] == "E5" and int(r["k"]) < int(r["d"])]
    group = lambda r: f"{r['method']} · {r['dtype']}"
    _panels(e5, group, "condition", "Condiționare țintă",
            [("eigen_abs_max", "Eroare proprie absolută maximă", "log", None, 1),
             ("tail_eigen_rel_max", "Eroare relativă în coada spectrului", "log", None, 1),
             ("negatives", "Valori proprii negative", "linear", None, 1)], numerical / "E5_stability")
    _panels(e5, group, "condition", "Condiționare țintă",
            [("subspace", "Eroare de subspațiu", "log", None, 1),
             ("orthogonality", "Eroare de ortogonalitate", "log", None, 1)], numerical / "E5_subspaces")
    spectrum = read_csv(run / "raw/spectra.csv")
    if spectrum:
        worst = max(float(r["condition"]) for r in spectrum)
        subset = [r for r in spectrum if float(r["condition"]) == worst and r["k"] == r["d"]]
        _panels(subset, group, "component", "Indice componentă",
                [("eigenvalue", "Spectru brut, valori pozitive", "log", None, 1)], numerical / "E5_spectrum")
    for kind in ("gaussian", "latent"):
        e6 = [r for r in rows if r["experiment"] == "E6" and r["kind"] == kind]
        _panels(e6, lambda r: r["method"], "k", "Componente K",
                [("fit_s_median", "Fit (ms)", "linear", "fit_s_std", 1000),
                 ("transform_s_median", "Proiecție (ms)", "linear", "transform_s_std", 1000),
                 ("inverse_s_median", "Reconstrucție (ms)", "linear", "inverse_s_std", 1000)],
                performance / f"E6_{kind}")
        _panels(e6, lambda r: r["method"], "k", "Componente K",
                [("mse", "MSE de reconstrucție", "log", None, 1),
                 ("explained", "Varianță explicată (%)", "linear", None, 100)], numerical / f"E6_{kind}")
    _panels([r for r in rows if r["experiment"] == "E9"], lambda r: r["method"], "threads", "Thread-uri",
            [time_rss[0]], performance / "E9_threads")


def _semantic(run, output):
    rows = [r for r in read_csv(run / "processed/semantic.csv") if r["split"] == "test"]
    path = output / "semantic"
    single = [r for r in rows if r["mode"] == "single"]
    group = lambda r: r["method"]
    _panels(single, group, "k", "Dimensionalitate",
            [("ndcg_at_10", "nDCG@10", "linear", None, 1),
             ("recall_at_10", "Recall@10", "linear", None, 1),
             ("overlap_original_at_10", "Overlap@10 față de B1", "linear", None, 1)], path / "quality")
    _panels(single, group, "k", "Dimensionalitate",
            [("cosine_rmse", "RMSE cosinus față de B1", "linear", None, 1),
             ("centered_cosine_rmse", "RMSE cosinus față de B2", "linear", None, 1),
             ("total_bytes", "Stocare cu model (MiB)", "linear", None, 2**-20)], path / "distortion_storage")
    for mode in ("single", "batch"):
        _panels([r for r in rows if r["mode"] == mode], group, "k", "Dimensionalitate",
                [("latency_median_s", "Latență mediană (ms / interogare)", "linear", None, 1000),
                 ("throughput_qps", "Interogări / secundă", "linear", None, 1)], path / f"search_{mode}")
    _panels(single, group, "explained", "Fracția varianței explicate",
            [("ndcg_at_10", "nDCG@10", "linear", None, 1)], path / "variance_vs_quality")
    if single:
        fig, ax = plt.subplots(layout="constrained")
        frontier = {(r["method"], r["k"]) for r in read_csv(run / "processed/pareto.csv")}
        for method in sorted({r["method"] for r in single}):
            subset = [r for r in single if r["method"] == method]
            for index, r in enumerate(subset):
                latency = 1000*float(r["latency_median_s"])
                ndcg = float(r["ndcg_at_10"])
                on_front = (method, r["k"]) in frontier
                ax.scatter(latency, ndcg, s=22+8e-6*float(r["total_bytes"]), color=COLORS.get(method),
                           marker=MARKERS[method], alpha=.75, label=method if index == 0 else None)
                if on_front:
                    ax.annotate(f"{method} {r['k']}", (latency, ndcg), xytext=(3, 5), textcoords="offset points")
        ax.set(xlabel="Latență mediană (ms)", ylabel="nDCG@10",
               title="Frontiera Pareto și stocarea (aria markerului)")
        ax.legend()
        save(fig, path / "pareto")
    amortization = [r for r in read_csv(run / "processed/amortization.csv") if r["split"] == "test"]
    for mode in ("single", "batch"):
        subset = [r for r in amortization if r["mode"] == mode]
        if not subset:
            continue
        fig, ax = plt.subplots(layout="constrained")
        selected = []
        for method in ("EIG", "SVD"):
            choices = [r for r in subset if r["method"] == method]
            if choices:
                selected.append(min(choices, key=lambda r: int(r["queries_break_even"])
                                    if r["queries_break_even"] else float("inf")))
        horizon = max(1000, *(int(r["queries_break_even"] or 0)*2 for r in selected))
        queries = np.linspace(0, horizon, 100)
        first = subset[0]
        ax.plot(queries, float(first["preparation_original_s"]) + queries*float(first["query_original_s"]),
                color=COLORS["B1"], label="B1")
        for r in selected:
            method = r["method"]
            ax.plot(queries, float(r["preparation_reduced_s"]) + queries*float(r["query_reduced_s"]),
                    color=COLORS[method], label=f"{method}, K={r['k']}")
            if r["queries_break_even"]:
                ax.axvline(int(r["queries_break_even"]), color=COLORS[method], linestyle=":", alpha=.65)
        ax.set(title="Cost cumulat de căutare", xlabel="Interogări", ylabel="Timp total (s)")
        ax.legend()
        save(fig, path / f"amortization_{mode}")


def run_plots(run: Path) -> None:
    """Generate applicable PNG and PDF figures from a recorded run."""
    output = Path("figures") / run.name
    theory(output)
    _numerical(run, output)
    _semantic(run, output)
