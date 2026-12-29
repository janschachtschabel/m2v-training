"""Measure GPU memory and speed of tokenlearn-style training for large vocabularies, dense vs. sparse.

Usage (from the repository folder, on a free GPU):

    python scripts/experiments/sparse_memory.py --dims 512 --tokens 1000000 2000000 3000000 \
        --modes dense sparse sparse_cpu --device cuda:0

Builds a synthetic static model (random vectors, one word per token) and random texts whose tokens follow a
Zipf distribution like real text, then trains `--steps` steps with model2vec's trainer (dense) or the sparse
trainer of m2vtrain.sparse. Prints peak GPU memory (torch.cuda.max_memory_allocated), the estimate of
`m2vtrain memory` and steps per second. A mode that runs out of memory is reported as OOM and the next one
starts. Needs no data, teacher or network; takes a few minutes per size. On the CPU (`--device cpu`) it only
checks that everything runs.
"""

from __future__ import annotations

import argparse
import gc
import json
import time

import numpy as np
import torch
from model2vec import StaticModel
from model2vec.train import StaticModelForSimilarity
from tokenizers import Tokenizer, models, pre_tokenizers

from m2vtrain.sparse import SparseStaticModelForSimilarity, estimate_training_memory


def synthetic_model(tokens: int, dims: int, seed: int = 0) -> StaticModel:
    vocab = {"[UNK]": 0, **{f"t{i}": i + 1 for i in range(tokens - 1)}}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    vectors = np.random.default_rng(seed).standard_normal((tokens, dims), dtype=np.float32)
    return StaticModel(vectors=vectors, tokenizer=tokenizer, normalize=True)


def synthetic_texts(tokens: int, count: int, length: int, seed: int = 1) -> list[str]:
    """Texts of `length` tokens, drawn Zipf-like (rank r with probability ~ 1/r), as in natural language."""
    rng = np.random.default_rng(seed)
    ranks = np.minimum(rng.zipf(1.1, size=(count, length)), tokens - 1)
    return [" ".join(f"t{rank}" for rank in row) for row in ranks]


def measure(mode: str, tokens: int, dims: int, steps: int, batch_size: int, length: int, device: str) -> dict:
    model = synthetic_model(tokens, dims)
    count = steps * batch_size
    texts = synthetic_texts(tokens, count + 2 * batch_size, length)
    targets = np.random.default_rng(2).standard_normal((len(texts), dims), dtype=np.float32)
    trainer_class = StaticModelForSimilarity if mode == "dense" else SparseStaticModelForSimilarity
    trainer = trainer_class.from_static_model(model=model, n_layers=0, out_dim=dims, freeze_weights=False)
    trainer.optimizer_states_on_cpu = mode == "sparse_cpu"
    del model
    gc.collect()
    on_gpu = device.startswith("cuda")
    if on_gpu:
        torch.zeros(1, device=device)  # reset_peak_memory_stats fails on a device CUDA has not initialized yet
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    result = {"mode": mode, "tokens": tokens, "dims": dims, "estimate_gb": estimate_training_memory(tokens, dims, mode).gpu_gb}
    started = time.perf_counter()
    try:
        trainer.fit(
            texts, targets, max_epochs=1, batch_size=batch_size, early_stopping_patience=None, device=device,
            X_val=texts[:batch_size], y_val=targets[:batch_size],
        )
    except torch.cuda.OutOfMemoryError:
        result["peak_gb"] = "OOM"
    else:
        result["steps_per_second"] = round((len(texts) // batch_size) / (time.perf_counter() - started), 2)
        if on_gpu:
            result["peak_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    del trainer
    gc.collect()
    if on_gpu:
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dims", nargs="+", type=int, default=[512])
    parser.add_argument("--tokens", nargs="+", type=int, default=[1_000_000, 2_000_000])
    parser.add_argument("--modes", nargs="+", choices=["dense", "sparse", "sparse_cpu"], default=["dense", "sparse", "sparse_cpu"])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--length", type=int, default=67, help="tokens per text (default: mean of the arctic runs)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", help="also write the results to this JSON file")
    args = parser.parse_args()

    results = []
    for dims in args.dims:
        for tokens in args.tokens:
            for mode in args.modes:
                row = measure(mode, tokens, dims, args.steps, args.batch_size, args.length, args.device)
                print(json.dumps(row), flush=True)
                results.append(row)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)


if __name__ == "__main__":
    main()
