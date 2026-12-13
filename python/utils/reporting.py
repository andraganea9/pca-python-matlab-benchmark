"""Generate article tables and a Markdown interpretation from measured records."""
import json
from pathlib import Path
from statistics import median

from python.utils.result_manager import read_csv, write_csv

KEYS = ("experiment", "n", "d", "k", "dtype", "kind", "condition", "threads", "example")


def paired(rows: list[dict]) -> list[dict]:
    """Pair EIG and SVD medians on identical inputs and runtimes."""
    groups = {}
    for row in rows:
        if row.get("status") != "ok" or row["method"] not in {"EIG", "SVD"}:
            continue
        key = tuple(row.get(field, "") for field in KEYS)
        groups.setdefault((row.get("runtime", "Python"), key), {})[row["method"]] = row
    result = []
    for (runtime, key), methods in groups.items():
        if len(methods) != 2:
            continue
        eig, svd = methods["EIG"], methods["SVD"]
        eig_s, svd_s = (float(row["fit_transform_s_median"]) for row in (eig, svd))
        errors = [float(row["eigen_abs_max"]) if row.get("eigen_abs_max") else None for row in (eig, svd)]
        winner = ("egal" if errors[0] == errors[1] else "EIG" if errors[0] < errors[1] else "SVD"
                  ) if all(value is not None for value in errors) else None
        result.append(dict(zip(KEYS, key), runtime=runtime, eig_s=eig_s, svd_s=svd_s,
                           speedup=svd_s/eig_s if eig_s else None,
                           faster="egal" if eig_s == svd_s else "EIG" if eig_s < svd_s else "SVD",
                           eig_rss_delta_bytes=eig.get("rss_delta_bytes"), svd_rss_delta_bytes=svd.get("rss_delta_bytes"),
                           smallest_eigen_error=winner))
    return result


def import_matlab(path: Path) -> list[dict]:
    """Aggregate MATLAB repetitions using the shared experiment identity."""
    raw = read_csv(path)
    required = {*KEYS, "method", "repetition", "fit_transform_s"}
    if not raw or not required.issubset(raw[0]):
        raise ValueError(f"MATLAB CSV must contain {', '.join(sorted(required))}")
    groups = {}
    for row in raw:
        if row["method"] not in {"EIG", "SVD"}:
            raise ValueError(f"Invalid MATLAB method {row['method']}")
        value = float(row["fit_transform_s"])
        if not 0 < value < float("inf"):
            raise ValueError("MATLAB times must be finite and positive")
        identity = tuple(row[key] for key in (*KEYS, "method"))
        repetitions = groups.setdefault(identity, {})
        index = int(row["repetition"])
        if index < 1 or index in repetitions:
            raise ValueError("Invalid or repeated MATLAB repetition index")
        repetitions[index] = value
    return [dict(zip((*KEYS, "method"), keys), runtime="MATLAB", status="ok",
                 fit_transform_s_median=median(values.values())) for keys, values in groups.items()]


def _cell(value) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", r"\|").replace("\n", " ")


def _table(rows: list[dict]) -> str:
    columns = list(rows[0])
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |",
                      *["| " + " | ".join(_cell(row.get(key)) for key in columns) + " |" for row in rows]])


def _write_table(run: Path, name: str, rows: list[dict], columns: tuple = ()) -> None:
    if not rows:
        return
    selected = [{key: row.get(key) for key in columns} for row in rows] if columns else rows
    path = run / "tables" / name
    write_csv(path.with_suffix(".csv"), selected)
    path.with_suffix(".md").write_text(_table(selected) + "\n", encoding="utf-8")


def _hp3() -> list[dict]:
    root = Path(__file__).resolve().parents[2]
    files = ("common.py", "pca_covariance.py", "pca_svd.py")
    rows = [dict(criteriu="Productivitate", indicator=f"Linii ne-goale în {file}",
                 valoare=sum(bool(line.strip()) for line in
                             (root / "python" / "algorithms" / file).read_text(encoding="utf-8").splitlines()))
            for file in files]
    rows.extend([
        dict(criteriu="Performanță", indicator="Timp, RSS, scalabilitate și precizie", valoare="Tabelele E2–E6 și E9 când există"),
        dict(criteriu="Portabilitate", indicator="Platformă verificată", valoare="Windows, CPU"),
        dict(criteriu="Portabilitate", indicator="Formate de interschimb", valoare="NPY, MAT v5, JSON și CSV"),
        dict(criteriu="Portabilitate", indicator="Licență comercială Python", valoare="Zero licențe necesare pentru rularea Python"),
        dict(criteriu="Productivitate", indicator="Dependențe directe numerice și testare",
             valoare="6 pentru execuție și 1 pentru testare: NumPy, SciPy, scikit-learn, Matplotlib, Psutil, Threadpoolctl și Pytest"),
        dict(criteriu="Productivitate", indicator="Dependențe directe semantice",
             valoare="4: PyTorch CPU, Sentence Transformers, Transformers și huggingface-hub"),
        dict(criteriu="Productivitate", indicator="Reutilizare", valoare="Interfață comună, CLI, profiluri JSON și Pytest"),
    ])
    return rows


def _numerical_observations(comparisons, rows) -> list[str]:
    observations = []
    for exp, axis in (("E2", "n"), ("E3", "d")):
        subset = sorted([row for row in comparisons if row["experiment"] == exp and
                         row["runtime"] == "Python" and int(row["n"]) >= int(row["d"])],
                         key=lambda row: int(row[axis]))
        if len(subset) >= 2:
            first, last = subset[0], subset[-1]
            observations.append(f"- {exp}: la variația {axis.upper()} de la {first[axis]} la {last[axis]}, "
                                f"mediana EIG a variat de la {first['eig_s']:.4g} la {last['eig_s']:.4g} s, "
                                f"iar SVD de la {first['svd_s']:.4g} la {last['svd_s']:.4g} s.")
            changes = [f"{a[axis]}→{b[axis]}" for a, b in zip(subset, subset[1:]) if a["faster"] != b["faster"]]
            if changes:
                observations.append(f"- {exp}: avantajul s-a schimbat între configurațiile {', '.join(changes)}.")
    e4 = [r for r in rows if r["experiment"] == "E4" and r["status"] == "ok"]
    for method in ("EIG", "SVD"):
        for n in sorted({int(row["n"]) for row in e4}):
            values = {row["dtype"]: row for row in e4 if row["method"] == method and int(row["n"]) == n}
            if values.keys() >= {"float32", "float64"}:
                a, b = values["float32"], values["float64"]
                observations.append(f"- E4, {method}, N={n}: mediane float32/float64 "
                                    f"{float(a['fit_transform_s_median']):.4g}/{float(b['fit_transform_s_median']):.4g} s, "
                                    f"erori absolute spectrale maxime {float(a['eigen_abs_max']):.3g}/{float(b['eigen_abs_max']):.3g}.")
    e5 = [r for r in rows if r["experiment"] == "E5" and r["status"] == "ok"]
    for method in ("EIG", "SVD"):
        subset = [r for r in e5 if r["method"] == method and r["dtype"] == "float32"
                  and r["k"] == r["d"]]
        if subset:
            low = min(subset, key=lambda row: float(row["condition"]))
            high = max(subset, key=lambda row: float(row["condition"]))
            observations.append(f"- E5, {method}, float32: între condiționările țintă "
                                f"{low['condition']} și {high['condition']}, eroarea absolută spectrală maximă "
                                f"a variat de la {float(low['eigen_abs_max']):.3g} la {float(high['eigen_abs_max']):.3g}, "
                                f"iar numărul de valori proprii negative de la {low['negatives']} la {high['negatives']}.")
    return observations


def report(run: Path, matlab: Path | None = None) -> Path:
    """Summarize measured results, candidate dimensions and missing experiments."""
    metadata = json.loads((run / "metadata" / "run.json").read_text(encoding="utf-8"))
    platform_rows = [dict(parametru=key, valoare=json.dumps(value, ensure_ascii=False))
                     for key, value in metadata.items() if key != "config"]
    backend_path = run / "metadata" / "backends.json"
    if backend_path.exists():
        platform_rows.append(dict(parametru="BLAS/LAPACK și thread-uri", valoare=backend_path.read_text(encoding="utf-8")))
    data = run / "processed"
    numerical = read_csv(data / "numerical.csv")
    comparison = paired(numerical + (import_matlab(matlab) if matlab else []))
    semantic = read_csv(data / "semantic.csv")
    single_test = [row for row in semantic if row["split"] == "test" and row["mode"] == "single"]
    amortization = read_csv(data / "amortization.csv")
    candidates = read_csv(data / "candidates.csv")
    e9 = [row for row in numerical if row["experiment"] == "E9" and row["status"] == "ok"]
    threading = []
    base_thread = {row["method"]: float(row["fit_transform_s_median"]) for row in e9 if row["threads"] == "1"}
    for row in e9:
        if row["method"] in base_thread:
            speed = base_thread[row["method"]] / float(row["fit_transform_s_median"])
            threading.append(dict(method=row["method"], threads=row["threads"], speedup=speed,
                                  efficiency=speed / int(row["threads"])))
    _write_table(run, "01_platforma", platform_rows)
    _write_table(run, "02_validare", [row for row in numerical if row["experiment"] == "E1" and row["status"] == "ok"],
                 ("example", "n", "d", "k", "method", "explained", "mse", "subspace", "orthogonality", "eigen_abs_max"))
    _write_table(run, "03_performanta", comparison)
    _write_table(run, "04_stabilitate", [row for row in numerical if row["experiment"] == "E5" and row["status"] == "ok"],
                 ("condition", "condition_effective", "condition_resolved", "dtype", "k", "method",
                  "eigen_abs_max", "eigen_rel_max", "tail_eigen_rel_max", "subspace", "negatives", "rank_numeric"))
    _write_table(run, "05_semantica", single_test,
                 ("case", "method", "k", "explained", "ndcg_at_10", "recall_at_10", "mrr_at_10",
                  "latency_median_s", "latency_p95_s", "throughput_qps", "total_bytes", "compression"))
    _write_table(run, "06_amortizare", [row for row in amortization if row["split"] == "test"])
    _write_table(run, "07_hp3", _hp3())
    _write_table(run, "08_candidati", candidates)
    _write_table(run, "09_threaduri", threading)
    if matlab:
        matlab_rows = import_matlab(matlab)
        combined = {}
        for row in numerical + matlab_rows:
            if row["status"] == "ok" and row["method"] in {"EIG", "SVD"}:
                key = tuple(row.get(field, "") for field in KEYS)
                combined.setdefault(key, {}).update({
                    f"{row['runtime']}_{row['method']}_median_s": row["fit_transform_s_median"]})
        _write_table(run, "10_python_matlab",
                     [dict(dict(zip(KEYS, key)), **values) for key, values in combined.items()])
    lines = [f"# Raportul rulării {run.name}", "", "## Observații măsurate", ""]
    if comparison:
        lines.extend(["Timpul și metoda mai rapidă pentru fiecare configurație apar în "
                      "[tabelul de performanță](tables/03_performanta.md). Speedup reprezintă raportul SVD/EIG.", "",
                      *_numerical_observations(comparison, numerical)])
    if single_test:
        base = next(row for row in single_test if row["case"] == "B1")
        lines.extend(["", f"- SciFact test, B1: nDCG@10 = {float(base['ndcg_at_10']):.5f}, "
                      f"latență mediană = {1000*float(base['latency_median_s']):.3f} ms, "
                      f"stocare = {base['total_bytes']} B.",
                      "- Relevanța, latența și stocarea sunt în [tabelul semantic](tables/05_semantica.md).",
                      "- Pragurile selectate pe splitul de calibrare sunt în [tabelul candidaților](tables/08_candidati.md).",
                      "- Pragurile de amortizare sunt în [tabelul amortizării](tables/06_amortizare.md). "
                      "O celulă goală indică lipsa amortizării pe termen lung."])
        baseline = float(base["ndcg_at_10"])
        if baseline > 0:
            for row in sorted(single_test, key=lambda item: (item["method"], -int(item["k"]))):
                if row["case"] != "reduced":
                    continue
                ndcg = float(row["ndcg_at_10"])
                loss = 100 * (baseline-ndcg) / baseline
                saved = 100 * (1-float(row["total_bytes"])/float(base["total_bytes"]))
                lines.append(f"- {row['method']}, K={row['k']}: nDCG@10 = {ndcg:.5f}, "
                             f"pierdere relativă = {loss:.2f}%, economie de stocare = {saved:.2f}%.")
        for row in candidates:
            selected = row["selected_k"] or "niciuna"
            lines.append(f"- {row['method']}, pierdere admisă {100*float(row['loss_threshold']):g}%: "
                         f"dimensionalitate aleasă {selected} pe {row['selection_split']}.")
        for method in ("EIG", "SVD"):
            rows = [r for r in amortization if r["split"] == "test" and r["mode"] == "single" and r["method"] == method]
            finite = [r for r in rows if r["queries_break_even"]]
            if finite:
                best = min(finite, key=lambda row: int(row["queries_break_even"]))
                lines.append(f"- {method}: cel mai mic prag pentru căutare individuală este "
                             f"{best['queries_break_even']} interogări la K={best['k']}.")
            elif rows:
                lines.append(f"- {method}: configurațiile reduse individuale nu au prag finit de amortizare.")
    measured = {row["experiment"] for row in numerical if row["status"] == "ok"}
    if semantic:
        measured |= {"E7", "E8"}
    missing = sorted({f"E{i}" for i in range(1, 10)} - measured)
    lines.extend(["", "## Disponibilitate", "",
                  f"- Experimente cu măsurători în această rulare: {', '.join(sorted(measured)) or 'niciunul'}.",
                  f"- Experimente fără măsurători în această rulare: {', '.join(missing) or 'niciunul'}."])
    for row in numerical:
        if row["status"] != "ok":
            lines.append(f"- {row['experiment']}, {row['method']}, {row['n']}×{row['d']}, K={row['k']}: "
                         f"{row['status']}. {row.get('reason', '')}")
    lines.extend(["", "## Interpretare teoretică", "",
                  "Covarianța poate amplifica efectul condiționării asupra cozii spectrului. "
                  "Timpul observat depinde de formele matricelor, de costul proiecției, de BLAS și de platformă. "
                  "Varianța explicată și relevanța cuantifică proprietăți diferite ale reprezentării. "
                  "Inferențele experimentale se referă la configurațiile rulate."])
    path = run / "report.md"
    path.write_text("\n".join(lines)+"\n", encoding="utf-8")
    return path
