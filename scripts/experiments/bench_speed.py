"""CPU encode speed of one model in float32, float16 and int8 (and optionally vocabulary-quantized variants).

Usage (from the repository folder): python scripts/experiments/bench_speed.py <model_dir> [<extra_model_dir> ...]
Texts: 20,000 records of the synthetic dataset as short queries (keywords), documents (title + description)
and long texts (full-text chunks of up to 1,200 characters). Single process, best of 3 repetitions.
"""

import sys
import time

import numpy as np
from model2vec import StaticModel
from model2vec.model import quantize_model

from m2vtrain.sources import SyntheticOptions, chunk_text, load_synthetic


def texts():
    df = load_synthetic(SyntheticOptions(enabled=True, max_documents=20000))
    queries = [kw for kws in df["keywords"] for kw in kws][:20000]
    documents = [f"{t}. {d}" for t, d in zip(df["title"], df["description"])]
    long = [chunk_text(text, 1200)[0] for text in df["fulltext"] if text][:20000]
    return {"queries": queries, "documents": documents, "long texts": long}


def best_of(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def main(model_dirs):
    sets = texts()
    base = StaticModel.from_pretrained(model_dirs[0])
    variants = {
        "float32": quantize_model(base, quantize_to="float32"),
        "float16": quantize_model(base, quantize_to="float16"),
        "int8": quantize_model(base, quantize_to="int8"),
    }
    for extra in model_dirs[1:]:
        variants[extra.rstrip("/\\").split("\\")[-1].split("/")[-1]] = StaticModel.from_pretrained(extra)
    print(f"model: {model_dirs[0]}, {len(base.tokens):,} tokens, {base.dim} dims, weights: {base.weights is not None}")
    for name, items in sets.items():
        avg_chars = np.mean([len(t) for t in items])
        tok = best_of(lambda: base.tokenize(items))
        print(f"\n{name}: {len(items):,} texts, avg {avg_chars:.0f} chars; tokenization alone {len(items) / tok:,.0f} texts/s")
        for label, model in variants.items():
            model.encode(items[:1000], use_multiprocessing=False)  # warm-up
            seconds = best_of(lambda: model.encode(items, use_multiprocessing=False, show_progress_bar=False))
            print(f"  {label:<28} {len(items) / seconds:>9,.0f} texts/s   embedding dtype {model.embedding.dtype}")


if __name__ == "__main__":
    main(sys.argv[1:])
