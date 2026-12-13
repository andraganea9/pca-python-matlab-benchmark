"""Run approved final PCA studies sequentially and retain their logs."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path("results/final_execution")
journal = root / "journal.jsonl"
plan = [
    ("validation", ["validate", "--environment", "both"], None),
    ("timing-rounds", ["supplement", "timing-rounds"], None),
    ("controlled-precision", ["supplement", "controlled-precision"], None),
    ("SciFact", ["semantic", "--environment", "both"], "--resume"),
    ("Full E1-E6", ["benchmark", "--environment", "both", "--profile", "full"], "--continue-from"),
    ("Full E9", ["benchmark", "--environment", "both", "--profile", "full", "--experiment", "E9"], "--continue-from"),
]

def note(**message):
    with journal.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(timestamp=datetime.now().astimezone().isoformat(), **message))+"\n")

def invoke(label, args, index):
    print(f"Starting {label}, attempt {index}", flush=True)
    before = set(Path("results").glob("*/metadata/run.json"))
    name = label.replace(" ", "_")
    log = root / f"{name}-{index}.log"
    note(stage=label, attempt=index, state="started", command=args, log=str(log))
    start = time.monotonic()
    with log.open("x", encoding="utf-8") as stream:
        process = subprocess.run([sys.executable, "-u", "main.py", *args], stdout=stream, stderr=subprocess.STDOUT)
    created = sorted(set(Path("results").glob("*/metadata/run.json"))-before, key=lambda p:p.stat().st_mtime)
    runs = [p.parent.parent for p in created]
    primary = next((p for p in reversed(runs)
                    if str(p) in log.read_text(encoding="utf-8", errors="replace").splitlines()), None)
    if primary is None and runs:
        primary = runs[-1]
    completion = primary / "metadata/completion.json" if primary else None
    status = json.loads(completion.read_text(encoding="utf-8")) if completion and completion.is_file() else {}
    note(stage=label, attempt=index, state="ended", returncode=process.returncode, elapsed_s=time.monotonic()-start,
         runs=[p.name for p in runs], primary=primary.name if primary else None, completion=status)
    print(f"{label}: exit={process.returncode}, primary={primary}, metrics={status}", flush=True)
    return process.returncode, primary, status

for label, args, recovery in plan:
    code, run, status = invoke(label,args,1)
    if code and recovery and run:
        code, run, status = invoke(label,[*args,recovery,run.name],2)
    if code:
        print(f"{label} needs review. Original log and results are retained.", flush=True)
        if label == "validation":
            sys.exit(code)
note(state="sequence-ended")
