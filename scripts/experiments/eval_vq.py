"""Vocabulary quantization (k-means over token vectors) of finished runs, then int8, evaluated on the run's split.

Same procedure as model2vec's quantize_model(vocabulary_quantization=k): without per-token weights the vector
norms become the weights and the normalized vectors are clustered; each token then points to its cluster centre.
k-means runs on the GPU (Lloyd, random init) because scikit-learn's KMeans takes hours at these sizes.

Usage (from the repository folder): python scripts/experiments/eval_vq.py <run_dir> <k> [<k> ...]
Writes models/<model>-vq<k>-int8/ and runs/<run>/eval-vq<k>-int8.json.
"""

import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from model2vec import StaticModel
from model2vec.model import quantize_model

from m2vtrain.config import load_config
from m2vtrain.pipeline import _evaluate_all, load_corpus
from m2vtrain.split import split_train_test


def kmeans(x: np.ndarray, k: int, iterations: int = 30, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    data = torch.from_numpy(x.astype(np.float32)).cuda()
    centres = data[torch.randperm(len(data), generator=gen, device="cuda")[:k]].clone()
    for _ in range(iterations):
        half_norms = 0.5 * (centres * centres).sum(1)
        labels = torch.empty(len(data), dtype=torch.long, device="cuda")
        for start in range(0, len(data), 4096):  # argmin ||x - c||^2 == argmax x.c - ||c||^2 / 2
            labels[start : start + 4096] = (data[start : start + 4096] @ centres.T - half_norms).argmax(1)
        sums = torch.zeros_like(centres).index_add_(0, labels, data)
        counts = torch.bincount(labels, minlength=k).float()
        empty = counts == 0
        centres = torch.where(empty[:, None], centres, sums / counts.clamp(min=1)[:, None])
        if empty.any():  # re-seed empty clusters with random tokens
            centres[empty] = data[torch.randint(len(data), (int(empty.sum()),), generator=gen, device="cuda")]
    return centres.cpu().numpy(), labels.cpu().numpy().astype(np.int32)


def vocabulary_quantized(model: StaticModel, k: int) -> StaticModel:
    weights = model.weights
    embeddings = model.embedding.astype(np.float32)
    if weights is None:
        weights = np.linalg.norm(embeddings, axis=1) + 1e-32
        embeddings = embeddings / weights[:, None]
    centres, mapping = kmeans(embeddings, k)
    return type(model)(
        vectors=centres,
        tokenizer=model.tokenizer,
        config=model.config,
        weights=weights.astype(np.float32),
        token_mapping=mapping,
        normalize=model.normalize,
        base_model_name=model.base_model_name,
        language=model.language,
        max_length=model.max_length,
    )


def main(run: Path, ks: list[int]) -> None:
    config = dataclasses.replace(load_config(run / "config.json"), baseline_models=())
    model_dir = Path(json.loads((run / "status.json").read_text(encoding="utf-8"))["model_dir"])
    corpus = load_corpus(config)
    train_df, test_df = split_train_test(corpus.documents, config.test_fraction, config.seed)
    model = StaticModel.from_pretrained(str(model_dir))
    print(f"{run.name}: {len(model.tokens):,} tokens, {model.dim} dims")
    for k in ks:
        start = time.perf_counter()
        quantized = quantize_model(vocabulary_quantized(model, k), quantize_to="int8")
        seconds = time.perf_counter() - start
        out = model_dir.with_name(f"{model_dir.name}-vq{k}-int8")
        quantized.save_pretrained(str(out))
        reloaded = StaticModel.from_pretrained(str(out))
        results = _evaluate_all(config, reloaded, train_df, test_df, lambda *args, **kwargs: None)
        (run / f"eval-vq{k}-int8.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        size = sum(f.stat().st_size for f in out.iterdir() if f.suffix == ".safetensors") / 1e6
        raw = results["model"]["raw"]
        print(f"  k={k:>7,}  {size:6.1f} MB  k-means {seconds:5.0f} s  " + "  ".join(
            f"{key}={raw[key]:.3f}" for key in
            ("keyword_ndcg@10", "keyword_lower_ndcg@10", "title_mrr@10", "question_mrr@10", "subject_macro_f1")))


if __name__ == "__main__":
    main(Path(sys.argv[1]), [int(k) for k in sys.argv[2:]])
