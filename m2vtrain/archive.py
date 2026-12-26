"""Export the teacher embeddings of finished runs as plain parquet files (text, embedding), for reuse elsewhere.

The embedding store keys texts by digest only, so an export rebuilds the runs' tokenlearn pools (exactly as the
runs built them) to get the texts back and looks their vectors up in the store. Nothing is encoded here: texts the
store lacks are reported and left out.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Sequence

import numpy as np

from m2vtrain.config import RunConfig

logger = logging.getLogger(__name__)

EXPORT_FORMAT = 1


def _records(inputs) -> tuple[list[str], list[str], list[str]]:
    """Teacher texts of one run with their kind (document, term, wikipedia) and source document id."""
    pool = inputs.pool
    ids = inputs.train["id"].astype(str) if "id" in inputs.train else None
    wikipedia = set(inputs.wikipedia["text"]) if inputs.wikipedia is not None else set()
    first: dict[int, object] = {}
    term: dict[int, bool] = {}
    for example in pool.examples:
        first.setdefault(example.teacher_index, example.document)
        term.setdefault(example.teacher_index, not example.transform)
    kinds, documents = [], []
    for index, text in enumerate(pool.teacher_texts):
        document = first.get(index)
        if term.get(index):
            kinds.append("term")
        elif document is None and text in wikipedia:
            kinds.append("wikipedia")
        elif document is None:
            kinds.append("term")
        else:
            kinds.append("document")
        documents.append(str(ids.loc[document]) if ids is not None and document is not None else "")
    return list(pool.teacher_texts), kinds, documents


def export_embeddings(configs: Sequence[RunConfig], output: Path, shard_rows: int = 500_000) -> dict:
    """Write the teacher embeddings of `configs` (one teacher setup) to `output`/data as parquet shards.

    Each row holds `text`, `kind` (document text, keyword/entity term or Wikipedia lead), `document_id` (the
    record a text comes from; empty for terms of the keyword list and for Wikipedia) and `embedding` (the
    teacher vector as stored, float16 or float32). Texts several runs share are written once. `manifest.json`
    names the teacher setup, the runs and the counts.

    :raises ValueError: if the configs use no tokenlearn or different teacher setups.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from m2vtrain.plan import run_inputs
    from m2vtrain.targets import EmbeddingStore, store_dir, text_digests

    configs = [config for config in configs if config.tokenlearn.enabled]
    if not configs:
        raise ValueError("None of the configs uses tokenlearn; there are no teacher embeddings to export.")
    folders = {store_dir(Path(config.cache_dir) / "teacher", config.teacher) for config in configs}
    if len(folders) > 1:
        raise ValueError("The configs use different teacher setups; export them separately.")
    folder = folders.pop()

    texts: dict[str, tuple[str, str]] = {}
    for config in configs:
        logger.info("Rebuilding the tokenlearn texts of %s", config.name)
        for text, kind, document in zip(*_records(run_inputs(config, with_pairs=False))):
            texts.setdefault(text, (kind, document))
    ordered = list(texts)
    store = EmbeddingStore(folder, configs[0].teacher)
    found, part, row = store.lookup(text_digests(ordered))
    missing = int((~found).sum())
    if missing:
        logger.warning("%d of %d texts are not in the store and are left out", missing, len(ordered))

    output = Path(output)
    (output / "data").mkdir(parents=True, exist_ok=True)
    keep = np.flatnonzero(found)
    dim, dtype = store.dim, np.dtype(configs[0].teacher.cache_dtype)
    shards, counts = [], {}
    for number, start in enumerate(range(0, len(keep), shard_rows)):
        chosen = keep[start:start + shard_rows]
        vectors = np.empty((len(chosen), dim), dtype=dtype)
        store.gather(part[chosen], row[chosen], vectors)
        kinds = [texts[ordered[index]][0] for index in chosen]
        for kind in kinds:
            counts[kind] = counts.get(kind, 0) + 1
        table = pa.table(
            {
                "text": [ordered[index] for index in chosen],
                "kind": kinds,
                "document_id": [texts[ordered[index]][1] for index in chosen],
                "embedding": pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1)), dim),
            }
        )
        name = f"data/embeddings-{number:05d}.parquet"
        pq.write_table(table, output / name)
        shards.append(name)
        logger.info("Wrote %s (%d rows)", name, len(chosen))

    teacher = configs[0].teacher
    manifest = {
        "format": EXPORT_FORMAT,
        "teacher": teacher.model_name,
        "document_prefix": teacher.document_prefix,
        "query_prefix": teacher.query_prefix,
        "pooling": teacher.pooling,
        "max_seq_length": teacher.max_seq_length,
        "dtype": str(dtype),
        "dim": int(dim),
        "normalized": "as the teacher returns them (see the store's teacher.json)",
        "runs": [config.name for config in configs],
        "rows": int(len(keep)),
        "rows_per_kind": counts,
        "missing_from_store": missing,
        "store": folder.name,
        "shards": shards,
        "note": "Texts of the training split only: the held-out test documents were never embedded.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
