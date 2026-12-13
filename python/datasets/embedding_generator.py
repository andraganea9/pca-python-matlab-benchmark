"""Cache unnormalized MiniLM embeddings for the original BEIR splits."""
import importlib.metadata
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np

from python.datasets.scifact_loader import ROOT, digest, prepare, read_dataset
from python.utils.result_manager import write_json

CACHE = Path("data/embeddings")
FILES = ("corpus_embeddings.npy", "query_embeddings.npy", "corpus_ids.json", "query_ids.json", "qrels.json")
PREPROCESSING = "strip title and text, join nonempty fields by one space; strip query text; mean pooling without L2"


def embeddings(config: dict, output: Path = CACHE, dataset: Path = ROOT) -> Path:
    """Load a verified embedding cache or encode SciFact locally on CPU."""
    prepare(dataset)
    metadata_path = output / "embedding_metadata.json"
    provenance = dict(model=config["model"], requested_revision=config["revision"],
                      dataset_metadata_sha256=digest(dataset / "dataset_metadata.json"),
                      preprocessing=PREPROCESSING)
    if metadata_path.exists():
        cached = json.loads(metadata_path.read_text(encoding="utf-8"))
        if all(cached.get(key) == value for key, value in provenance.items()) and all(
            (output / file).is_file() and digest(output / file) == cached.get("files", {}).get(file) for file in FILES
        ):
            return output

    import torch
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer, models

    if torch.version.cuda is not None:
        raise RuntimeError("Install the CPU-only PyTorch wheel for this experiment")
    torch.set_num_threads(config["torch_threads"])
    corpus, queries, qrels = read_dataset(dataset)
    corpus_ids, query_ids = sorted(corpus), sorted(queries)
    documents = [" ".join(part for field in ("title", "text")
                          if (part := (corpus[key].get(field) or "").strip())) for key in corpus_ids]
    questions = [queries[key]["text"].strip() for key in query_ids]
    snapshot = Path(snapshot_download(
        config["model"], revision=config["revision"], cache_dir=Path("data/model-cache"),
        allow_patterns=["*.json", "vocab.txt", "model.safetensors"], ignore_patterns=["onnx/*", "openvino/*"],
    ))
    model = SentenceTransformer(str(snapshot), device="cpu", local_files_only=True,
                                model_kwargs={"use_safetensors": True})
    removed = [name for name, layer in model.named_children() if isinstance(layer, models.Normalize)]
    for name in removed:
        delattr(model, name)
    limit = model.max_seq_length

    def encode(texts: list[str]) -> tuple[np.ndarray, int, float]:
        truncated = 0
        for start in range(0, len(texts), 128):
            lengths = model.tokenizer(texts[start:start + 128], truncation=False,
                                      return_length=True, verbose=False)["length"]
            truncated += sum(length > limit for length in lengths)
        start = perf_counter()
        vectors = model.encode(texts, batch_size=config["batch_size"], normalize_embeddings=False,
                               convert_to_numpy=True, show_progress_bar=False)
        return vectors, truncated, perf_counter() - start

    logging.info("Encoding %s documents on CPU", len(documents))
    x, truncated_docs, docs_seconds = encode(documents)
    logging.info("Encoding %s queries on CPU", len(questions))
    q, truncated_queries, queries_seconds = encode(questions)
    if x.shape != (len(documents), 384) or q.shape != (len(questions), 384):
        raise ValueError("Unexpected MiniLM embedding dimensions")
    if not np.isfinite(x).all() or not np.isfinite(q).all():
        raise ValueError("MiniLM returned non-finite embeddings")
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / FILES[0], x, allow_pickle=False)
    np.save(output / FILES[1], q, allow_pickle=False)
    for name, values in zip(FILES[2:], (corpus_ids, query_ids, qrels)):
        write_json(output / name, values)
    write_json(metadata_path, dict(
        provenance, revision=snapshot.name, model_license="Apache-2.0", dimensions=384,
        device="cpu", dtype=x.dtype.name, model_max_tokens=limit, removed_normalization_layers=removed,
        truncated_documents=truncated_docs, truncated_queries=truncated_queries,
        documents_seconds=docs_seconds, queries_seconds=queries_seconds,
        torch_threads=torch.get_num_threads(), batch_size=config["batch_size"],
        versions={name: importlib.metadata.version(name) for name in
                  ("torch", "sentence-transformers", "transformers", "huggingface-hub")},
        files={file: digest(output / file) for file in FILES}))
    return output
