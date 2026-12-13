"""Build the final audit from the completed sequential execution."""
import csv
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import math
import re
import sys

sys.path.insert(0, str(Path.cwd()))
from python.utils.result_manager import read_csv, write_csv, write_json
from python.utils.comparative_reporting import KEY, matched, report_comparative, plot_comparative

execution = Path("results/final_execution")
rss = Path("results/20261205-223216-fresh-rss-2f39aa")
stages = ("validation", "timing-rounds", "controlled-precision", "SciFact", "Full E1-E6", "Full E9")
journal = [json.loads(line) for line in (execution / "journal.jsonl").read_text(encoding="utf-8").splitlines()]
if not any(row["state"] == "sequence-ended" for row in journal):
    raise SystemExit("The approved sequence has not ended")
attempts = {stage: [row for row in journal if row.get("stage") == stage and row["state"] == "ended"]
            for stage in stages}
runs = {stage: Path("results") / entries[-1]["primary"] for stage, entries in attempts.items()
        if entries and entries[-1]["primary"]}
validation, timing, precision, semantic, full, e9 = (runs.get(stage) for stage in stages)
out = execution / "tables"
charts = Path("figures/final_experiments")

def read(run, name):
    return read_csv(run / name) if run else []

def meta(run, file):
    path = run / "metadata" / file if run else None
    return json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else {}

def source_runs(run):
    return [Path("results") / item for item in meta(run, "completion.json").get("sources", [])]

for run in dict.fromkeys([validation, semantic, full, e9, *source_runs(timing), *source_runs(precision)]):
    if run and (run / "metadata/run.json").is_file():
        print(f"Reporting {run.name}", flush=True)
        report_comparative(run)
        plot_comparative(run)

def table(cols, rows):
    return ["| "+" | ".join(cols)+" |", "| "+" | ".join(["---"]*len(cols))+" |",
            *["| "+" | ".join(str(entry).replace("|"," / ") for entry in row)+" |" for row in rows]]

def fmt(value, digits=5):
    return format(float(value), f".{digits}g") if value is not None and value != "" else "—"

def link(run, item, title):
    path = run / item if run else None
    return f"[{title}](../{path.as_posix()})" if path and path.exists() else f"{title} indisponibil"

def full_group(rows):
    for group in matched(rows):
        solvers = [row for row in group if row["method"] in {"EIG","SVD"}]
        if len(solvers) == 4:
            yield solvers

num = read(full,"processed/numerical.csv")
thread_rows = read(e9,"processed/numerical.csv")
quality = read(semantic,"processed/semantic.csv")
amortization = read(semantic,"processed/amortization.csv")
choices = read(semantic,"processed/candidates.csv")
pairs = read(semantic,"tables/paired_ndcg_bootstrap.csv")
cosine = read(semantic,"processed/full_cosine_validation.csv")
timing_rows = read(timing,"processed/rounds.csv")
ordering = read(timing,"processed/rank_stability.csv")
precision_rows = read(precision,"processed/precision.csv")
memory = read(rss,"processed/rss.csv")
thread_speeds = read(e9,"tables/thread_speedups.csv")
winners = []
for group in full_group(num+thread_rows):
    identity = {field: group[0].get(field) for field in KEY}
    for metric in ("fit_s_median","fit_transform_s_median","eigen_abs_max","tail_eigen_rel_max","rss_delta_bytes"):
        candidates = sorted((float(row[metric]),row["runtime"]+" "+row["method"],row) for row in group
                            if row.get(metric) and math.isfinite(float(row[metric])))
        if len(candidates) < 2:
            continue
        best, second = candidates[:2]
        prefix = metric.removesuffix("_median")
        winner_iqr = best[2].get(prefix+"_p75")
        next_iqr = second[2].get(prefix+"_p25")
        winners.append(dict(identity, metric=metric, winner=best[1], value=best[0],
                            runner_up=second[1], runner_up_value=second[0],
                            overlapping_iqr=(float(winner_iqr)>=float(next_iqr) if winner_iqr and next_iqr else None),
                            tied=best[0]==second[0], candidate_count=len(candidates)))
write_csv(out/"case_winners.csv",winners)

def solver(row):
    return row["runtime"] + " " + row["method"]

largest = []
for label, predicate in [
    ("E2 tall", lambda g:g[0]["experiment"]=="E2"),
    ("E3 tall", lambda g:g[0]["experiment"]=="E3" and int(g[0]["n"])>=int(g[0]["d"])),
    ("E3 wide", lambda g:g[0]["experiment"]=="E3" and int(g[0]["n"])<int(g[0]["d"])),
    ("E4 Float32", lambda g:g[0]["experiment"]=="E4" and g[0]["dtype"]=="float32"),
    ("E4 Float64", lambda g:g[0]["experiment"]=="E4" and g[0]["dtype"]=="float64")]:
    groups=[g for g in full_group(num) if predicate(g)]
    if groups:
        chosen=max(groups,key=lambda g:int(g[0]["n"])*int(g[0]["d"]))
        for r in sorted(chosen,key=lambda r:float(r["fit_transform_s_median"])):
            largest.append(dict(category=label, n=r["n"], d=r["d"], k=r["k"], solver=solver(r),
                                seconds=float(r["fit_transform_s_median"]),
                                iqr_seconds=float(r["fit_transform_s_iqr"]),
                                rss_delta_bytes=r.get("rss_delta_bytes")))
write_csv(out/"largest_cases.csv",largest)

coverage = []
for run in (validation,full,e9):
    raw = read(run,"raw/timings.csv")
    aggregates = read(run,"processed/numerical.csv")
    config = meta(run,"run.json").get("config",{})
    repetitions = config.get("repeats",0)
    by_case = defaultdict(list)
    keys = ("experiment","n","d","k","dtype","kind","condition","threads","example","runtime","method","run_id")
    for row in raw:
        by_case[tuple(row.get(key) for key in keys)].append(row)
    for row in aggregates:
        checks = by_case[tuple(row.get(key) for key in keys)]
        if row["status"]=="ok":
            observed = sorted(int(item["repetition"]) for item in checks)
            checksums = {value["matrix_sha256"] for value in checks}
            if observed != list(range(1,repetitions+1)) or checksums != {row["matrix_sha256"]}:
                raise ValueError(f"Repetition or sha mismatch in {run.name}: {row}")
        coverage.append(dict(container_run=run.name,experiment=row["experiment"],runtime=row["runtime"],
                             method=row["method"],status=row["status"],original_run=row["run_id"],
                             reused=bool(row.get("reused_in_run")), samples=len(checks),
                             rss_status=row.get("rss_status",""), note=row.get("reason","")))
write_csv(out/"coverage.csv",coverage)

wall_windows = {}
if full and len(attempts["Full E1-E6"]) == 1:
    manifest_path = full/"inputs/manifest.json"
    startup = full/"matlab_jobs/startup.json"
    if manifest_path.is_file() and startup.is_file():
        cases = json.loads(manifest_path.read_text(encoding="utf-8"))["cases"]
        ended = defaultdict(float)
        for path in (full/"checkpoints").glob("*.json.gz"):
            index = int(path.name.split("-",1)[0])
            exp = cases[index]["experiment"]
            ended[exp] = max(ended[exp],path.stat().st_mtime)
        previous = startup.stat().st_mtime
        for exp in ("E1","E2","E3","E4","E5","E6"):
            if ended[exp] >= previous:
                wall_windows[exp] = ended[exp]-previous
                previous = ended[exp]
        write_csv(out/"wall_windows.csv",[dict(experiment=exp, seconds=seconds,
                  definition="elapsed between last checkpoints of consecutive experiments; E1 starts at worker startup")
                  for exp,seconds in wall_windows.items()])

# Compare the exact input payloads recorded in the historical and final semantic runs.
old_embeddings = meta(Path("results/20261205-220959-semantic-recovered-62410c"),"embeddings.json")
final_embeddings = meta(semantic,"embeddings.json")
for key in ("matrix_sha256","query_matrix_sha256"):
    if final_embeddings and old_embeddings.get(key) != final_embeddings.get(key):
        raise ValueError(f"Final SciFact cache identity mismatch: {key}")

measured_seconds = defaultdict(float)
for run in (full,e9):
    for row in read(run,"raw/timings.csv"):
        measured_seconds[row["experiment"]] += sum(float(row[field]) for field in
                                                   ("fit_s","transform_s","inverse_s","fit_transform_s"))
for row in read(semantic,"raw/queries.csv"):
    if row.get("elapsed_s") or row.get("total_s"):
        measured_seconds["E7"] += float(row.get("elapsed_s") or row.get("total_s"))
for row in read(semantic,"raw/preprocessing.csv"):
    if row.get("preparation_s"):
        measured_seconds["E7"] += float(row["preparation_s"])

# Publication plots for supplementary results, kept out of the measured sessions.
from python.visualization.generate_figures import save
from matplotlib import pyplot as plt
styles = {("Python","EIG"):("tab:blue","o"),("Python","SVD"):("tab:blue","s"),
          ("MATLAB","EIG"):("tab:orange","o"),("MATLAB","SVD"):("tab:orange","s")}
if memory:
    fig,ax = plt.subplots(figsize=(8,4))
    shapes = list(dict.fromkeys((r["n"],r["d"]) for r in memory))
    for i, ((runtime,method),(color,marker)) in enumerate(styles.items()):
        selected = {(r["n"],r["d"]):r for r in memory if r["runtime"]==runtime and r["method"]==method}
        ax.bar([j+(i-1.5)*.19 for j in range(len(shapes))],
               [float(selected[shape]["rss_delta_bytes_median"])/2**20 for shape in shapes],
               width=.18,color=color,alpha=.55 if marker=="s" else 1,label=runtime+" "+method)
    ax.set_xticks(range(len(shapes)),[" × ".join(shape) for shape in shapes])
    ax.set(ylabel="Median sampled RSS delta (MiB)",xlabel="Input shape")
    ax.legend()
    save(fig,charts/"RSS_fresh")
if timing_rows:
    fields=sorted({(r["experiment"],r["dtype"]) for r in timing_rows})
    fig,axes = plt.subplots(2,2,figsize=(10,7),squeeze=False)
    for (experiment,dtype),ax in zip(fields,axes.flat):
        for (runtime,method),(color,marker) in styles.items():
            selected = sorted((r for r in timing_rows if (r["experiment"],r["dtype"],r["runtime"],r["method"]) ==
                               (experiment,dtype,runtime,method) and r["status"]=="ok"),key=lambda r:int(r["timing_round"]))
            if selected:
                xs=[int(r["timing_round"]) for r in selected]
                median=[float(r["fit_transform_s_median"])*1000 for r in selected]
                q25=[float(r["fit_transform_s_p25"])*1000 for r in selected]
                q75=[float(r["fit_transform_s_p75"])*1000 for r in selected]
                ax.plot(xs,median,color=color,marker=marker,label=runtime+" "+method)
                ax.fill_between(xs,q25,q75,color=color,alpha=.08)
        ax.set(title=f"{experiment}, {dtype}",xlabel="Independent round",ylabel="Fit + transform (ms)",xticks=[1,2,3])
    axes[0,0].legend(fontsize="small")
    fig.tight_layout()
    save(fig,charts/"Timing_rounds")
if precision_rows:
    fig,axes = plt.subplots(1,2,figsize=(10,4))
    for ax, metric in zip(axes,("fit_transform_s_median","eigen_abs_max")):
        for i,((runtime,method),(color,marker)) in enumerate(styles.items()):
            selected={r["precision_arm"]:r for r in precision_rows if r["runtime"]==runtime and r["method"]==method
                      and r["status"]=="ok"}
            if all(selected.get(arm,{}).get(metric) for arm in ("native","controlled")):
                ax.bar([j+(i-1.5)*.19 for j in range(2)],[float(selected[arm][metric])
                       for arm in ("native","controlled")],width=.18,color=color,alpha=.55 if marker=="s" else 1,
                       label=runtime+" "+method)
        ax.set_xticks([0,1],["Native","Controlled"])
        ax.set_ylabel("Fit + transform (s)" if metric.endswith("median") else "Max absolute eigenvalue error")
        ax.set_yscale("log")
    axes[0].legend(fontsize="small")
    fig.tight_layout()
    save(fig,charts/"Controlled_precision")
if thread_speeds:
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,("speedup","efficiency")):
        for (runtime,method),(color,marker) in styles.items():
            rows=sorted((r for r in thread_speeds if r["runtime"]==runtime and r["method"]==method),
                        key=lambda r:int(r["threads"]))
            ax.plot([int(r["threads"]) for r in rows],[float(r[metric]) for r in rows],
                    color=color,marker=marker,label=runtime+" "+method)
        ax.set(xlabel="Thread ceiling",ylabel=metric.capitalize(),xticks=(1,2,4,8))
        ax.legend(fontsize="small")
    fig.tight_layout()
    save(fig,charts/"E9_scaling")

# Build the human-facing report only from on-disk observations.
lines=["# Raport experimental final PCA Python–MATLAB","",
       "## Platformă și protocol","",
       "ASUS Vivobook S 14 S5406SA, Windows 11 Pro build 26200, Intel Core Ultra 7 258V, 8 nuclee fizice și 8 fire logice, "
       "32 GiB RAM instalați, SSD NVMe MTFDKBA1T0QGN-1BN1AABGA de aproximativ 1 TB. Intel Arc 140V cu driver 32.0.101.8132 face parte din platformă. "
       "Experimentele au folosit CPU. La preflight, sistemul a raportat 10.914.967.552 bytes RAM disponibili și 583.807.631.360 bytes liberi pe volumul proiectului.",
       ""]
m = meta(full or validation, "run.json")
matlab = meta(full or validation, "matlab.json")
if m:
    lines += [f"Mediul a folosit Python {m['python']} cu "+", ".join(f"{key} {value}" for key,value in m["packages"].items())+".",""]
if matlab:
    lines += [f"MATLAB {matlab['version']}. BLAS {matlab['blas'].strip()}. LAPACK {matlab['lapack'].strip()}.",""]
fingerprint = meta(full, "checkpoint_fingerprint.json")
python_blas = fingerprint.get("python",{}).get("backends",[])
if python_blas:
    lines += ["Backendurile Python înregistrate sunt "+", ".join(
        f"{Path(pool['filepath']).parent.name} {pool['internal_api']} {pool.get('version') or 'versiune neraportată'}"
        for pool in python_blas)+".",""]
lines += ["Datele de intrare sunt identificate prin SHA-256. Full folosește profilul numeric cu 3 warm-up și 20 de repetări, "
          "iar SciFact folosește 1 warm-up, 5 repetări și termen de 900 s per sarcină. "
          "RSS fresh folosește protocolul separat validat pre-Full. [Protocol și validare pre-Full](pre_full_validation.md)","",
          "## Rulări și starea execuției",""]
stage_rows=[]
for stage in stages:
    entries=attempts[stage]
    for entry in entries:
        status=entry["completion"]
        stage_rows.append((stage,entry["attempt"],entry["primary"] or "—",fmt(entry["elapsed_s"]),
                           status.get("total","—"),status.get("measured",status["total"]-status["failed"]
                               if "total" in status and "failed" in status else "—"),
                           status.get("failed","—"),status.get("reused","—"),entry["returncode"]))
lines+=table(("Etapă","Încercare","Run ID","Perete (s)","Plan","Măsurate","Eșuate","Reutilizate","Exit"),stage_rows)
lines+=["",f"RSS cu procese proaspete reutilizat din {rss.name}, 36/36 măsurători în 215,5 s. "
           "Acest set a fost colectat înaintea execuției finale și este analizat separat. "
           +link(execution,"fresh_rss_reuse.json","Verificarea provenienței RSS"),
        "",link(execution,"journal.jsonl","Jurnalul complet cu ID-urile tuturor rundelor și încercărilor"),
        "", "### Incidente și proveniență",""]
incidents = [entry for entries in attempts.values() for entry in entries if entry["returncode"] or
             entry["completion"].get("failed") or entry["completion"].get("rss_failed")]
if incidents:
    for entry in incidents:
        lines += [f"- {entry['stage']}, încercarea {entry['attempt']}, cod {entry['returncode']}. "
                  f"[Log](../{Path(entry['log']).as_posix()})"]
else:
    lines += ["Jurnalul secvenței finale consemnează zero ieșiri cu eroare și zero eșecuri raportate în cele șase etape."]
for run in runs.values():
    for item in ("metadata/sources.json","metadata/retry.json","processed/attempt_failures.csv","processed/failures.csv"):
        if (run/item).exists():
            lines += [f"- {run.name} · "+link(run,item,item)]
semantic_recovery = meta(semantic, "sources.json")
if semantic_recovery:
    lines += ["", f"Recuperarea semantică a completat {len(semantic_recovery.get('recovered_designs', []))} "
              "designuri. Rularea consolidată păstrează răspunsurile și timpii din sesiunile de origine."]
provenance = Counter(row["original_run"] for row in coverage if row["reused"])
if provenance:
    lines += ["", "Rândurile recuperate păstrează ID-ul originar. "+", ".join(f"{run}: {count}" for run,count in provenance.items())+"."]
lines += ["","## E1–E6 și E9 · acoperire numerică",""]
stats=[]
aggregates=num+thread_rows
for experiment in ("E1","E2","E3","E4","E5","E6","E9"):
    subset=[row for row in aggregates if row["experiment"]==experiment]
    equivalent=read(e9 if experiment=="E9" else full,"processed/equivalence.csv")
    equivalent=[row for row in equivalent if row["experiment"]==experiment]
    stats.append((experiment,len(subset),sum(r["status"]=="ok" for r in subset),
                  sum(r["status"]=="failed" for r in subset),sum(r["status"]=="skipped" for r in subset),
                  sum(bool(r.get("reused_in_run")) for r in subset),fmt(measured_seconds.get(experiment)),
                  fmt(wall_windows.get(experiment)),
                  f"{sum(r['passed']=='True' for r in equivalent)}/{len(equivalent)}"))
lines+=table(("Experiment","Plan","Măsurate","Eșuate","Omise","Reutilizate","Cronometre (s)",
              "Perete estimat (s)","Perechi în toleranță"),stats)
lines+=["","Suma cronometrelor însumează etapele înregistrate după warm-up. Durata de perete include și warm-up, I/O, "
        "procesarea și pornirea mediilor. Pentru E1–E6, coloana de perete folosește ferestrele dintre ultimele "
        "checkpointuri consecutive, pornind de la startup MATLAB pentru E1. Exportul inițial și verificările de după "
        "ultimul checkpoint intră în durata totală a rulării din tabelul etapelor.",
        "",link(execution,"tables/coverage.csv","Verificarea acoperirii, a repetărilor și provenienței"),
        "",link(full,"processed/equivalence.csv","Erori numerice și teste de echivalență Full"),
        "",link(e9,"processed/equivalence.csv","Echivalență numerică E9"),""]
test_data=meta(validation,"matlab_tests.json")
validation_log = (execution/"validation-1.log").read_text(encoding="utf-8", errors="replace")
pytest_counts = re.findall(r"(d+) passed",validation_log)
lines += ["### E1 · Validare numerică","",
          f"Pytest a trecut {pytest_counts[-1] if pytest_counts else '—'} teste. "
          f"MATLAB a trecut {test_data.get('passed','—')}/{test_data.get('tests','—')} teste. Rezultatul Pytest și "
          "logurile MATLAB sunt consemnate în artefactele validării. Ambiguitatea semnului este tratată prin "
          "proiectoare, iar perechile cu subspațiu neidentificabil sunt marcate separat.",
          "",link(execution,"validation-1.log","Testele Python și rezultatul validării"),""]
lines += ["### E2, E3, E4, E5 și E6 · alegeri condiționate de problemă",""]
by_exp=defaultdict(list)
for row in winners:
    if row["metric"]=="fit_transform_s_median" and row["experiment"] in {"E2","E3","E4","E5","E6"}:
        by_exp[row["experiment"]].append(row)
for exp,items in sorted(by_exp.items()):
    counts=Counter(r["winner"] for r in items if not r["tied"])
    lines += [f"- **{exp}** · "+", ".join(f"{key} {value}/{len(items)}" for key,value in counts.most_common())+
              f". În {sum(r['overlapping_iqr'] is True for r in items)} din {len(items)} cazuri, IQR-urile "
              "primelor două metode se suprapun. Criteriul este mediana fit + transform."]
lines+=["","Pentru intrări tall sau wide, decizia se ia pe forma concretă și pe memoria disponibilă. Pentru probleme "
        "condiționate, verifică mai întâi eroarea cozii spectrului și rangul numeric. CSV-ul păstrează clasificările "
        "pe fiecare criteriu, inclusiv egalitățile și suprapunerea IQR.",
        "",link(execution,"tables/case_winners.csv","Clasamente pe configurație și criteriu"),
        "",link(full,"tables/comparative_numerical.csv","Tabelul comparativ Full"),
        "",link(full,"tables/stability_reference.csv","Spectrul teoretic și referința double E5"),""]
if largest:
    lines += table(("Categorie","N × D, K","Mediană minimă","Timp (s)","IQR (s)"),
                   [(label,f"{r['n']} × {r['d']}, {r['k']}",r["solver"],fmt(r["seconds"]),fmt(r["iqr_seconds"]))
                    for label in dict.fromkeys(r["category"] for r in largest)
                    for r in [next(item for item in largest if item["category"]==label)]])
    lines += ["","Tabelul folosește cea mai mare matrice măsurată în fiecare regim și criteriul fit + transform. "
              "Acoperirea completă a comparațiilor rămâne în CSV. "
              +link(execution,"tables/largest_cases.csv","Toate metodele pentru cazurile din tabel"),""]
e5=[r for r in num if r["experiment"]=="E5" and r["dtype"]=="float32" and float(r["condition"])==1e8
    and r["status"]=="ok" and r["k"]==r["d"]]
if e5:
    lines+=table(("Solver","κ efectiv","Rang","Negative brute","Eroare abs. max."),
                 [(r["runtime"]+" "+r["method"],fmt(r.get("condition_effective")),r["rank_numeric"],
                   r["negatives"],fmt(r["eigen_abs_max"])) for r in e5])
    lines+=["","În cazul Float32 cu ținta 10⁸, rangul numeric scade și EIG poate produce valori proprii brute negative. "
            "Verificarea echivalenței la scara matricei și degradarea cozii spectrului descriu proprietăți distincte.",""]
latent = []
for k in ("4","8","12"):
    values = [r for r in num if r["experiment"]=="E6" and r["kind"]=="latent" and r["k"]==k and r["status"]=="ok"]
    if values:
        explained=[100*float(r["explained"]) for r in values]
        residual=[float(r["relative_error"]) for r in values]
        latent.append((k,fmt(min(explained)),fmt(max(explained)),fmt(min(residual)),fmt(max(residual))))
if latent:
    lines+=["Pentru matricea latentă E6, variația explicată și reziduul de reconstrucție se schimbă la trecerea "
            "de la K=4 la K=12. Tabelul arată extremitățile între cele patru implementări.","",
            *table(("K","Varianță min. (%)","Varianță max. (%)","Reziduu relativ min.","Reziduu relativ max."),latent),""]
largest_e2=[r for r in largest if r["category"]=="E2 tall" and r["rss_delta_bytes"]]
if largest_e2:
    lines+=["Delta RSS eșantionată la cea mai mare matrice E2, în protocolul principal, rămâne distinctă de RSS fresh.","",
            *table(("Solver","Delta RSS MiB"),[(r["solver"],fmt(float(r["rss_delta_bytes"])/2**20))
                                             for r in largest_e2]),""]
lines+=["### E7–E8 · relevanță și amortizare","",
        f"Pentru E7, suma cronometrelor de căutare și preprocesare disponibile este {fmt(measured_seconds.get('E7'))} s. "
        "E8 este calculat din aceste latențe și nu are o execuție separată.",""]
amort={(r["runtime"],r["method"],r["k"]):r for r in amortization if r["split"]=="test" and r["mode"]=="single"}
test=[r for r in quality if r["split"]=="test" and r["mode"]=="single"]
if test:
    lines+=table(("Mediu","Metodă","K","nDCG@10","Recall@10","MRR@10","Stocare Δ (%)","Mediană (ms)","Prag E8"),
                 [(r["runtime"],r["method"],r["k"],fmt(r["ndcg_at_10"]),fmt(r["recall_at_10"]),fmt(r["mrr_at_10"]),
                   fmt(r["storage_reduction_pct"]),fmt(float(r["latency_median_s"])*1000),
                   amort.get((r["runtime"],r["method"],r["k"]),{}).get("queries_break_even") or "—")
                  for r in sorted(test,key=lambda r:(r["runtime"],r["method"],-int(r["k"])))])
    lines+=[""]
    for k in sorted({r["selected_k"] for r in choices if r["selected_k"]},key=int,reverse=True):
        selected=[r for r in test if r["k"]==k and r["method"] in {"EIG","SVD"}]
        if selected:
            fastest=min(selected,key=lambda r:float(r["latency_median_s"]))
            lines += [f"- Pentru K={k}, cea mai scurtă mediană individuală observată a fost {solver(fastest)} "
                      f"cu {fmt(float(fastest['latency_median_s'])*1000)} ms și nDCG@10 "
                      f"{fmt(fastest['ndcg_at_10'])} pe test."]
    lines+=[""]
if choices:
    lines+=table(("Mediu","Metodă","Prag train","K ales","nDCG@10 test"),
                 [(r["runtime"],r["method"],r["loss_threshold"],r["selected_k"] or "—",fmt(r["test_ndcg_at_10"]))
                  for r in choices])
    lines+=[""]
if cosine:
    delta=max(float(r["full_cosine_max_error"]) for r in cosine)
    lines += [f"Eroarea maximă de similaritate B2–B3 este {delta:.3g}, cu "
              f"{sum(r['passed']=='True' for r in cosine)}/{len(cosine)} verificări în toleranță.",""]
if pairs:
    absolute=max(abs(float(r["difference"])) for r in pairs)
    lines += [f"Diferența medie pereche de nDCG@10 MATLAB − Python are magnitudinea maximă {absolute:.3g} "
              "în comparațiile bootstrap. Intervalele se referă la variația interogărilor observate.",""]
lines += ["Alege K din grila validată pe train în funcție de pragul de calitate. Stocarea, latența individuală și "
          "latența batch răspund unor constrângeri distincte. Un prag E8 gol indică lipsa amortizării pe termen lung.",
          "",link(semantic,"processed/semantic.csv","Tabelul semantic complet"),
          "",link(semantic,"processed/amortization.csv","Praguri individuale și batch"),
          "",link(semantic,"tables/paired_ndcg_bootstrap.csv","Bootstrap pereche"),""]
lines+=["### E9 · Scalabilitate pe fire",""]
if thread_speeds:
    e9_values=[]
    for runtime,method in styles:
        rows=[r for r in thread_speeds if r["runtime"]==runtime and r["method"]==method]
        if rows:
            best=max(rows,key=lambda r:float(r["speedup"]))
            e9_values.append((runtime,method,best["threads"],fmt(best["speedup"]),fmt(best["efficiency"])))
    lines+=table(("Mediu","Metodă","Cel mai rapid plafon","Speedup","Eficiență"),e9_values)
    lines+=["","Speedup este raportul între mediana fit + transform la un fir și mediana la plafonul ales. "
            "Plafonul nu este o măsurare a ocupării reale a nucleelor.",""]
lines += [link(e9,"tables/thread_speedups.csv","Scalarea completă la 1, 2, 4 și 8 fire"),"",
          "## Suplimente metodologice",""]
if ordering:
    lines += [f"Clasamentul complet a fost stabil în {sum(r['stable']=='True' for r in ordering)}/{len(ordering)} configurații "
              "finale ale studiului pe trei runde. Medianele, IQR și CV se păstrează per rundă.",""]
if precision_rows:
    lines += table(("Braț","Mediu","Metodă","Fit + transform (s)","Eroare spectrală absolută"),
                   [(r["precision_arm"],r["runtime"],r["method"],fmt(r.get("fit_transform_s_median")),
                     fmt(r.get("eigen_abs_max"))) for r in precision_rows])
    lines += [""]
if memory:
    large=[r for r in memory if r["n"]=="12000"]
    lines += ["RSS fresh pentru 12.000 × 384, K=128, păstrează mediana deltei în MiB din câte trei procese.",
              "",*table(("Mediu","Metodă","Delta RSS mediană MiB"),
                        [(r["runtime"],r["method"],fmt(float(r["rss_delta_bytes_median"])/2**20)) for r in large]),""]
lines += [link(timing,"processed/rounds.csv","Variabilitate pe runde"),"",
          link(precision,"processed/precision.csv","Precizie nativă și controlată"),"",
          link(rss,"processed/rss.csv","RSS fresh"),"",
          "## Limitări și concluzii","",
          "Rezultatele descriu această platformă Windows și aceste versiuni ale backendurilor. RSS măsoară maximul "
          "eșantionat. Reutilizarea sesiunii MATLAB, procesele proaspete Python și JIT pot afecta atât timpul "
          "cât și memoria. Dtype-ul public și precizia solverului pot diferi. Valorile extreme ale condiționării "
          "pot produce subspații neidentificabile sau erori relative mari în coada spectrului.","",
          "Rezultatele Full sunt păstrate separat de Quick. Alegerea unei implementări depinde de criteriul urmărit. "
          "Clasamentele pe matrice, erorile spectrale, intervalele descriptive de timp, pragurile semantice și "
          "speedup-ul pe fire permit alegerea în funcție de forma intrării și de obiectivul aplicației.",
          "", "[Inventarul tabelelor și figurilor pentru articol](final_article_inventory.md)"]
Path("docs/final_experimental_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

inventory=["# Inventar de tabele și grafice pentru articol","",
           "Selecția poate fi distribuită pe 4–6 pagini folosind un tabel sintetic și patru până la șase panouri. "
           "Fișierele PDF sunt pentru inserție vectorială, iar PNG-urile sunt la 300 DPI.",""]
items=[
    ("Scalabilitate tall E2 și wide E3",full,"E2_all","E3_wide"),
    ("Stabilitate E5 în Float32",full,*([p.stem for p in (Path("figures")/full.name).glob("E5_float32*.pdf")] if full else ())),
    ("SciFact, calitate și amortizare",semantic,"E7_SciFact","E8_single","E8_batch"),
    ("Scalare E9",e9,"E9_all"),
]
for title,run,*names in items:
    if run:
        inventory += [f"## {title}",""]
        for name in names:
            folder=Path("figures")/run.name
            inventory += [f"- {name} · "+link(folder,name+".pdf","PDF")+" · "+link(folder,name+".png","PNG")]
        inventory+=[""]
inventory += ["## Figuri metodologice",""]
for path in sorted(charts.glob("*.pdf")):
    inventory += [f"- {path.stem} · "+link(charts,path.name,"PDF")+" · "+link(charts,path.with_suffix(".png").name,"PNG")]
inventory+=["","## Tabele de bază","",
            "- "+link(full,"tables/comparative_numerical.csv","Timpi și erori E1–E6"),
            "- "+link(semantic,"processed/candidates.csv","K ales pe train și verificat pe test"),
            "- "+link(semantic,"processed/amortization.csv","Amortizare pe mod"),
            "- "+link(e9,"tables/thread_speedups.csv","Speedup și eficiență E9"),
            "- "+link(execution,"tables/case_winners.csv","Clasamente pe configurații"),
            "- "+link(rss,"processed/rss.csv","RSS fresh și dispersie")]
Path("docs/final_article_inventory.md").write_text("\n".join(inventory)+"\n",encoding="utf-8")
print("Final report and inventory written",flush=True)
