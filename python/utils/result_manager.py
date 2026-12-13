"""Run directories, metadata and portable tabular results."""
import csv
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import platform
from uuid import uuid4

import psutil


def write_json(path: Path, value) -> None:
    """Write strict UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write heterogeneous rows preserving all fields."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read available experiment records as CSV strings."""
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def create_run(kind: str, config: dict, root: Path = Path("results")) -> Path:
    """Create an independent run and save platform provenance."""
    now = datetime.now().astimezone()
    run = root / f"{now:%Y%m%d-%H%M%S}-{kind}-{uuid4().hex[:6]}"
    version_names = ["numpy", "scipy", "scikit-learn", "threadpoolctl", "psutil"]
    write_json(run / "metadata" / "run.json", dict(
        run_id=run.name, timestamp=now.isoformat(), platform=platform.platform(),
        processor=platform.processor(), machine=platform.machine(),
        ram_bytes=psutil.virtual_memory().total, physical_cores=psutil.cpu_count(logical=False),
        logical_cores=psutil.cpu_count(), python=platform.python_version(),
        packages={name: importlib.metadata.version(name) for name in version_names}, config=config))
    return run


def select_run(run_id: str | None, root: Path = Path("results")) -> Path:
    """Resolve a run by name or select the latest completed or partial run."""
    runs = sorted(p.parent.parent for p in root.glob("*/metadata/run.json"))
    for run in reversed(runs):
        if run_id is None or run.name == run_id:
            return run
    raise ValueError(f"No matching run: {run_id or 'latest'}")
