"""Fetch the official BEIR SciFact archive and preserve its original IDs."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
from zipfile import ZipFile

from python.utils.result_manager import write_json

ROOT = Path("data/raw/scifact")
SOURCE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MD5 = "5f7d1de60b170fc8027bb7898e2efca1"
MEMBERS = ("corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv")


def digest(path: Path, algorithm: str = "sha256") -> str:
    """Hash a local artifact using a streaming reader."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def read_dataset(root: Path = ROOT) -> tuple[dict, dict, dict]:
    """Parse original documents, queries and official relevance judgments."""
    def read_rows(name: str) -> dict:
        with (root / name).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        result = {str(row["_id"]): row for row in rows}
        if len(result) != len(rows):
            raise ValueError(f"Duplicate IDs in {name}")
        return result

    corpus = read_rows("corpus.jsonl")
    queries = read_rows("queries.jsonl")
    qrels = {}
    for split in ("train", "dev", "test"):
        path = root / "qrels" / f"{split}.tsv"
        if not path.exists():
            continue
        judgments = qrels[split] = {}
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                query, document = row["query-id"], row["corpus-id"]
                if query not in queries or document not in corpus:
                    raise ValueError(f"Unmatched ID in {path}")
                judgments.setdefault(query, {})[document] = int(row["score"])
    if not corpus or not queries or not qrels.get("test"):
        raise ValueError("Incomplete SciFact corpus, queries or test judgments")
    if set(qrels.get("train", {})) & set(qrels["test"]):
        raise ValueError("Train and test query IDs overlap")
    return corpus, queries, qrels


def prepare(root: Path = ROOT) -> Path:
    """Download only if required and verify the checksum published by BEIR."""
    root.mkdir(parents=True, exist_ok=True)
    metadata_path = root / "dataset_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("archive_md5") == MD5 and all(
            (root / file).is_file() and digest(root / file) == metadata.get("files", {}).get(file)
            for file in MEMBERS
        ):
            return root
    archive = root.parent / "scifact.zip"
    if not archive.exists() or digest(archive, "md5") != MD5:
        partial = archive.with_suffix(".part")
        with urlopen(SOURCE, timeout=60) as response, partial.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        if digest(partial, "md5") != MD5:
            raise ValueError("SciFact archive does not match the BEIR checksum")
        partial.replace(archive)
    with ZipFile(archive) as source:
        for file in MEMBERS:
            destination = root / file
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open(f"scifact/{file}") as reader, destination.open("wb") as writer:
                shutil.copyfileobj(reader, writer)
    corpus, queries, qrels = read_dataset(root)
    write_json(metadata_path, dict(source=SOURCE, archive_md5=MD5, archive_sha256=digest(archive),
                                  license="CC BY-SA 4.0", license_source="https://huggingface.co/datasets/BeIR/scifact",
                                  documents=len(corpus), queries=len(queries),
                                  split_queries={name: len(rows) for name, rows in qrels.items()},
                                  files={file: digest(root / file) for file in MEMBERS}))
    return root
