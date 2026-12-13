"""Figures and results narrative for the controlled SciFact study."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from python.experiments.semantic_latency import LABELS, STAGES
from python.utils.result_manager import read_csv

RUNTIMES = ("Python", "MATLAB")
SOLVERS = ("EIG", "SVD")
FIGURES = ("latency", "stages", "rounds", "layout", "order", "amortization")


def figure(folder, name, panels, draw):
    fig, axes = plt.subplots(1, len(panels), figsize=(6.1 * len(panels), 4.3), layout="constrained")
    for ax, panel in zip(np.atleast_1d(axes), panels, strict=True):
        draw(ax, panel)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", dpi=300)
    plt.close(fig)


def pick(rows, **fields):
    return [row for row in rows if all(row.get(key) == value for key, value in fields.items())]


def publish(root, main, rounds, all_stages, comparisons, controls, positions, history):
    folder = root / "figures"
    folder.mkdir(exist_ok=True)
    x = np.arange(len(LABELS))

    def latency(ax, mode):
        for i, runtime in enumerate(RUNTIMES):
            rows = {r["representation"]: r for r in pick(main, mode=mode, runtime=runtime)}
            ax.bar(x + (i-.5)*.36, [1000*rows[label]["median"] for label in LABELS], .36, label=runtime)
        ax.set(title=mode, ylabel="Median latency (ms/query)", xticks=x, xticklabels=LABELS)
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend()

    def stages(ax, runtime):
        bottom = np.zeros(len(x))
        for stage in STAGES[:4]:
            rows = {r["representation"]: r for r in pick(
                all_stages, runtime=runtime, mode="single", stage=stage, unit="per_query")}
            values = np.array([1000*rows[label]["mean"] for label in LABELS])
            ax.bar(x, values, bottom=bottom, label=stage)
            bottom += values
        ax.set(title=runtime, ylabel="Mean measured stage time (ms/query)", xticks=x, xticklabels=LABELS)
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend()

    def variability(ax, runtime):
        for label in LABELS:
            rows = pick(rounds, runtime=runtime, mode="single", stage="total",
                        unit="per_query", representation=label)
            ax.plot([int(r["round"]) for r in rows], [1000*r["median"] for r in rows],
                    marker="o", label=label)
        ax.set(title=runtime, ylabel="Median latency (ms/query)", xlabel="Fresh process round", xticks=[1, 2, 3])
        ax.set_ylim(bottom=0)
        ax.legend(ncol=2)

    def layout(ax, mode):
        for i, name in enumerate(("native", "C", "F")):
            rows = {r["representation"]: r for r in pick(controls, runtime="Python", mode=mode, test=name, round=None)}
            ax.bar(x + (i-1)*.25, [1000*rows[label]["median"] for label in LABELS], .25, label=name)
        ax.set(title=mode, ylabel="Median product time (ms/call)", xticks=x, xticklabels=LABELS)
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend()

    position_rates = {}
    for runtime in RUNTIMES:
        for mode in ("single", "batch"):
            for label in LABELS:
                rows = pick(positions, runtime=runtime, representation=label, mode=mode)
                for round_id in {r["round"] for r in rows}:
                    same_round = pick(rows, round=round_id)
                    typical = np.median([r["median"] for r in same_round])
                    for r in same_round:
                        key = (runtime, mode, int(r["position"]))
                        position_rates.setdefault(key, []).append(r["median"]/typical)

    def order(ax, runtime):
        for mode in ("single", "batch"):
            medians = [np.median(position_rates[runtime, mode, i]) for i in range(1, 7)]
            ax.plot(range(1, 7), medians, "o-", label=mode)
        ax.axhline(1, color="gray", linewidth=1)
        ax.set(title=runtime, ylabel="Block median / representation median",
               xlabel="Position within block", xticks=range(1, 7))
        ax.set_ylim(bottom=0)
        ax.legend()

    def threshold(ax, mode):
        groups = [(runtime, solver) for runtime in RUNTIMES for solver in SOLVERS]
        for offset, source in enumerate(("preliminary", "final_E8", "E7-S")):
            for index, (runtime, solver) in enumerate(groups):
                rows = pick(history, source=source, mode=mode, runtime=runtime, method=solver,
                            aggregation="historical_mean")
                xs = index + (offset-1)*.24
                finite = [int(r["queries_break_even"]) for r in rows if r["queries_break_even"] not in (None, "")]
                if finite:
                    ax.scatter([xs]*len(finite), finite, color=f"C{offset}",
                               label=source if index == 0 else None)
                if len(finite) < len(rows):
                    ax.plot(xs, .97, marker="x", color=f"C{offset}", transform=ax.get_xaxis_transform())
        ax.set(title=mode, ylabel="Break-even (queries)", xticks=range(4),
               xticklabels=[f"{runtime}\n{solver}" for runtime, solver in groups])
        ax.set_ylim(bottom=0)
        ax.legend(title="× = no finite threshold")

    figure(folder, "latency", ("single", "batch"), latency)
    figure(folder, "stages", RUNTIMES, stages)
    figure(folder, "rounds", RUNTIMES, variability)
    figure(folder, "layout", ("single", "batch"), layout)
    figure(folder, "order", RUNTIMES, order)
    figure(folder, "amortization", ("single", "batch"), threshold)

    report = Path("docs/semantic_latency_controlled_study.md")
    existing = report.read_text(encoding="utf-8")
    audit = existing.split("\n## Protocol E7-S")[0].rstrip()
    link = f"../{root.as_posix()}"
    out = [audit, f"""
## Protocol E7-S

Rulare `{root.name}`. SciFact conține 5.183 documente și 1.109 interogări cu 384 de coloane Float32.
S-au verificat manifestul, SHA-256 pentru cache și payload, ordinea ID și separarea train/test (809/300).
K=128 a fost fixat înainte de măsurare. Au fost utilizate aceleași funcții PCA EIG și SVD ca în E7 și cutoff 100.
Cele trei runde pornesc fiecare un proces Python și un proces MATLAB. Mediile rulează secvențial și ordinea lor
este Python–MATLAB, MATLAB–Python, Python–MATLAB. Plafonul CPU raportat este un fir în fiecare backend.

```powershell
./.venv/Scripts/python.exe main.py supplement semantic-latency --pilot
./.venv/Scripts/python.exe main.py supplement semantic-latency
```

Pilotul cronometrează primele 32 de interogări și verifică relevanța pe toate cele 300. Estimarea
pentru rularea completă scalează conservator durata integrală a pilotului după numărul de interogări
și runde, inclusiv costurile fixe. CLI oprește lansarea dacă estimarea depășește 45 de minute și nu a
fost autorizată continuarea.

În fiecare rundă, cele șase reprezentări au trei blocuri de încălzire și cinci blocuri măsurate.
Schema rotește ciclic o permutare generată cu seed 42, în ordine inversă în celălalt mediu.
În cele 15 blocuri măsurate, fiecare reprezentare ocupă fiecare poziție de două sau trei ori per mediu.
Perechile de vecini rămân dependente de permutarea inițială.
Modurile individual și batch alternează ordinea între blocuri. Cele 300 ID-uri sunt fixe în fiecare bloc.
Batch are 32 de interogări, cu un ultim apel de 12. Pregătirea măsoară pasul de construire a corpusului
normalizat, inclusiv fit și transformare pentru PCA, și construirea apelabilului de proiecție.
Cele șase corpusuri din ultimul bloc de pregătire sunt păstrate pentru faza
de căutare, care are propriile încălziri. Timpul total este măsurat printr-un apel dedicat independent.
Urmează un al doilea apel cu instrumentare pe etape. Felierea, evaluarea calității, conversiile de
benchmark, pornirea, I/O și comunicarea între medii sunt excluse.

[Ordine]({link}/raw/execution_order.csv) · [Configurație]({link}/metadata/run.json) ·
[Sesiuni și backenduri]({link}/metadata/sessions.json) · [Manifest]({link}/metadata/embeddings.json)

## Latență și accelerare

Medianele sunt în ms per interogare. Pentru batch, fiecare durată este împărțită la numărul de interogări
din apel. Statisticile `per_call` pentru batch includ numai apelurile complete. Valorile centralizate
folosesc observațiile cumulate. Diferențele pereche folosesc aceeași rundă, repetare și aceleași ID-uri.
Cele trei procese pe mediu constituie replicile independente. Toate analizele sunt descriptive.
CSV-urile păstrează timpii în secunde și throughput-ul în interogări pe secundă.

| Mediu | Reprezentare | Individual | Batch |
|---|---|---:|---:|"""]
    for runtime in RUNTIMES:
        for label in LABELS:
            vals = [1000*pick(main, runtime=runtime, representation=label, mode=mode)[0]["median"]
                    for mode in ("single", "batch")]
            out.append(f"| {runtime} | {label} | {vals[0]:.4f} | {vals[1]:.4f} |")
    out.append("\n### Rezultate pe runde\n\n| Mediu | Reprezentare | Mod | R1 | R2 | R3 |\n|---|---|---|---:|---:|---:|")
    for runtime in RUNTIMES:
        for label in LABELS:
            for mode in ("single", "batch"):
                rows = pick(rounds, runtime=runtime, representation=label, mode=mode, stage="total", unit="per_query")
                vals = " | ".join(f"{r['median']*1000:.4f}" for r in rows)
                out.append(f"| {runtime} | {label} | {mode} | {vals} |")
    out.append("\n### Rapoarte ale medianelor\n\n| Mediu | Solver | Mod | B3/PCA128 în R1, R2, R3 | B1/PCA128 în R1, R2, R3 |\n|---|---|---|---|---|")
    for runtime in RUNTIMES:
        for solver in SOLVERS:
            for mode in ("single", "batch"):
                lines = []
                for base in (f"B3 {solver}", "B1"):
                    rows = pick(comparisons, runtime=runtime, left=base, right=f"PCA128 {solver}", mode=mode, stage="total")
                    lines.append(", ".join(f"{r['ratio_of_medians']:.3f}×" for r in rows))
                out.append(f"| {runtime} | {solver} | {mode} | {lines[0]} | {lines[1]} |")
    out.append(f"""
B1/PCA128 combină schimbarea reprezentării cu schimbarea dimensionalității.
B3/PCA128 menține solverul și protocolul. Schimbarea K poate afecta și scorurile care intră în sortare.
[Apeluri brute]({link}/raw/timings.csv) · [Statistici agregate]({link}/processed/latency_summary.csv) ·
[Statistici pe runde]({link}/processed/round_summary.csv) · [Diferențe pereche]({link}/processed/paired_comparisons.csv)

## Ordine, etape și memorie

Tabelul prezintă diferențele medii pereche B1 minus B3 în µs per interogare pentru căutarea individuală,
calculate în fiecare rundă și apoi mediate cu ponderi egale. Semnul pozitiv indică un timp mai mare pentru B1.

| Mediu | Solver | Proiecție | Normalizare | Similaritate | Sortare | Total independent |
|---|---|---:|---:|---:|---:|---:|""")
    for runtime in RUNTIMES:
        for solver in SOLVERS:
            values = [np.mean([r["mean"] for r in pick(comparisons, runtime=runtime, left="B1", right=f"B3 {solver}",
                                                       mode="single", stage=stage)])*1e6 for stage in STAGES[:5]]
            out.append(f"| {runtime} | {solver} | " + " | ".join(f"{value:.2f}" for value in values) + " |")
    out.append("""
Testul de layout convertește ambii operanzi păstrând valorile. Conversia corpusului este măsurată
separat (inclusiv cazul fără copie). Normalizarea și pregătirea transpunerii în Python au loc înaintea
produsului izolat. În MATLAB, produsul izolat păstrează expresia column-major `unit*C.'`.
Un vector NumPy cu un singur rând satisface ambele criterii de contiguitate. În acest caz, diferența
controlată de layout privește matricea corpusului.
Costul conversiei interogărilor este măsurat separat, în trei procese Python de control pe aceleași
intrări și blocuri. Măsurătorile includ cazurile în care conversia întoarce matricea fără copie.
Memoria raportată de `whos` descrie matricile publice. Buffer-ele BLAS, transpunerile interne
și alocările JIT nu sunt observate. Scorurile reale pentru sortare sunt calculate în afara timerului.
Controlul reutilizează scorurile B1 pentru toate reprezentările, iar ordinea real/control alternează.
Timpul unui timer gol este măsurat separat. Diferența dintre totalul instrumentat și cel independent
include instrumentarea și efectul ordinii celor două apeluri.

| Mediu | Mod | Raport median poziția 1 | Raport median poziția 6 |
|---|---|---:|---:|""")
    for runtime in RUNTIMES:
        for mode in ("single", "batch"):
            first, last = [np.median(position_rates[runtime, mode, position]) for position in (1, 6)]
            out.append(f"| {runtime} | {mode} | {first:.3f} | {last:.3f} |")
    out.append("\n### Produsul matricial izolat\n\nMedianele sunt în µs per apel individual.\n\n"
               "| Mediu | Reprezentare | Nativ | C | F |\n|---|---|---:|---:|---:|")
    for runtime in RUNTIMES:
        for label in LABELS[:4]:
            values = []
            for test in ("native", "C", "F"):
                samples = pick(controls, runtime=runtime, mode="single", representation=label, test=test, round=None)
                values.append(f"{samples[0]['median']*1e6:.2f}" if samples else "—")
            out.append(f"| {runtime} | {label} | " + " | ".join(values) + " |")
    out.append("\n### Sortarea scorurilor\n\nMedianele sunt în µs per apel individual.\n\n"
               "| Mediu | Reprezentare | Scoruri reale | Aceleași scoruri B1 |\n|---|---|---:|---:|")
    for runtime in RUNTIMES:
        for label in LABELS[:4]:
            values = [pick(controls, runtime=runtime, mode="single", representation=label,
                           test=test, round=None)[0]["median"]*1e6 for test in ("sort_real", "sort_shared")]
            out.append(f"| {runtime} | {label} | {values[0]:.2f} | {values[1]:.2f} |")
    out.append(f"""
Raportul din tabelul pozițiilor normalizează mediana blocului prin mediana blocurilor aceleiași
reprezentări, aceluiași mediu și aceluiași mod, în interiorul aceleiași runde.

[Etape]({link}/processed/stage_breakdown.csv) · [Layout]({link}/raw/memory_layout.csv) ·
[Microbenchmarkuri]({link}/processed/layout_comparison.csv) · [Ordine]({link}/processed/order_effect.csv) ·
[Conversia interogărilor]({link}/processed/query_layout_conversion.csv) ·
[Timer gol]({link}/processed/timer_overhead.csv)

## Validare semantică

Evaluarea folosește aceleași funcții de relevanță și overlap ca rularea E7 finală.
Comparația include toate cele 300 de interogări și verifică metricile per interogare.
O egalitate sintetică verifică ordinea stabilă a ID-urilor. Eroarea B2–B3 este maximul
diferenței absolute pentru toate perechile test–corpus și se compară cu pragul 2×10⁻⁵.

| Mediu | Reprezentare | nDCG@10 | Recall@10 | MRR@10 | Overlap cu B1 | B2 top-10 identic | Eroare max. față de B2 |
|---|---|---:|---:|---:|---:|---:|---:|""")
    quality = read_csv(root / "processed/semantic_validation.csv")
    for runtime in RUNTIMES:
        for label in LABELS:
            row = pick(quality, runtime=runtime, representation=label, round="1")[0]
            vals = " | ".join(f"{float(row[key]):.5f}" for key in
                              ("ndcg_at_10", "recall_at_10", "mrr_at_10", "overlap_original_at_10"))
            out.append(f"| {runtime} | {label} | {vals} | {row['exact_top10_vs_B2']}/300 | "
                       f"{float(row['max_cosine_error_vs_B2']):.3g} |")
    out.append(f"""
Metricile per interogare coincid cu E7 în toate rundele. Valorile din tabel sunt din runda 1.
Erorile sunt prezentate ca verificare de echivalență numai pentru B3.
[Validare semantică]({link}/processed/semantic_validation.csv)

## Amortizarea E8

Costurile de pregătire sunt mediane din cinci repetări. Formula folosește media neponderată a timpilor
per interogare, ca în E8. CSV-ul include și estimarea alternativă cu medianele timpilor de căutare.
Pragul se exprimă în interogări inclusiv pentru batch. „∞” indică lipsa unui prag finit. „—” indică
lipsa unei măsurători istorice pentru combinația respectivă. Tabelul folosește rularea comparativă
recuperată ca referință preliminară. CSV-ul include și rularea inițială exclusiv Python.

[Rularea preliminară comparativă](../results/20261205-220959-semantic-recovered-62410c/processed/amortization.csv) ·
[Rularea inițială Python](../results/20261205-152721-semantic-0ac9b7/processed/amortization.csv)

| Mediu | Solver | Mod | Preliminar | Final E8 | Controlat R1, R2, R3 |
|---|---|---|---:|---:|---|""")
    for runtime in RUNTIMES:
        for solver in SOLVERS:
            for mode in ("single", "batch"):
                labels = []
                for source in ("preliminary", "final_E8", "E7-S"):
                    sample = pick(history, source=source, runtime=runtime, method=solver, mode=mode,
                                  aggregation="historical_mean")
                    labels.append(", ".join(str(r["queries_break_even"]) if r["queries_break_even"] not in ("", None)
                                            else "∞" for r in sample) or "—")
                out.append(f"| {runtime} | {solver} | {mode} | " + " | ".join(labels) + " |")
    out.append(f"""
[Praguri și costuri]({link}/tables/amortization_comparison.csv) ·
[Pregătire brută]({link}/raw/preprocessing.csv)

## Grafice
""")
    for name in FIGURES:
        out.append(f"- {name} · [PDF]({link}/figures/{name}.pdf) · [PNG]({link}/figures/{name}.png)")
    contents = "\n".join(out) + "\n"
    standalone = contents.replace(f"{link}/", "").replace("../results/", "../../results/")
    (root / "report.md").write_text(standalone, encoding="utf-8")
    if "\n## Protocol E7-S" not in existing:
        report.write_text(contents, encoding="utf-8")
