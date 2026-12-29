"""Prepare runs without training: load and count their data, fill the teacher embedding store, estimate times.

`prepare` needs no GPU: it downloads the datasets (and with `tokenize` the teacher's tokenizer), builds exactly
the texts and pairs the runs will use, and reports their sizes, the expected model size and a time estimate.
`embed` computes the teacher embeddings of one or more runs in one pass (on all `teacher.devices`), so the runs
themselves start from a warm cache and can train side by side, one per GPU.
"""

from __future__ import annotations

import dataclasses
import logging
import random
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from m2vtrain.config import RunConfig
from m2vtrain.corpus import TokenlearnPool

logger = logging.getLogger(__name__)

BYTES_PER_VALUE = {"float32": 4, "float16": 2, "int8": 1}


@dataclass(frozen=True)
class Throughput:
    """Speeds the time estimate assumes; replace them with the values a first run logs.

    `teacher_tokens_per_second` is per GPU (the run log prints texts/s and chars/s for every teacher part); the
    default is an estimate for arctic-embed-l-v2.0 in float16 on an RTX 5060 Ti (6-10x Qwen3-Embedding-4B's
    measured 79 texts/s on two cards). Tokenlearn and pair rates are examples per second and epoch on one GPU at
    256 dimensions, measured on an RTX 5060 Ti (Nov 2026: 0.23 ms per example, 0.45 ms per pair); each doubling
    of the dimensions costs about `cost_per_dims_doubling` more. `*_epochs` are the expected epochs with early
    stopping (the configured `max_epochs` give the upper bound).
    """

    teacher_tokens_per_second: float = 35_000.0
    tokenlearn_examples_per_second: float = 4_350.0
    pairs_per_second: float = 2_220.0
    cost_per_dims_doubling: float = 0.2
    tokenlearn_epochs: float = 18.0
    pairs_epochs: float = 15.0
    distill_seconds: float = 600.0
    eval_seconds_per_encoder: float = 300.0

    def training_factor(self, dims: int) -> float:
        """Time factor of tokenlearn and pair training against 256 dimensions."""
        import math

        return 1.0 + self.cost_per_dims_doubling * max(math.log2(dims / 256), 0.0)


@dataclass
class RunInputs:
    """Everything a run trains on, built exactly as the pipeline builds it."""

    config: RunConfig
    documents: pd.DataFrame
    train: pd.DataFrame
    test: pd.DataFrame
    pool: TokenlearnPool | None
    keyword_terms: list[str] = field(default_factory=list)
    wikipedia: pd.DataFrame | None = None
    pairs: int = 0
    pairs_uncapped: int = 0
    facts: dict = field(default_factory=dict)


def run_inputs(config: RunConfig, with_pairs: bool = True) -> RunInputs:
    """Corpus, split (or all documents for cross-validation), tokenlearn pool and pair counts of a run."""
    from m2vtrain.pipeline import _all_pairs, build_pool, is_cross_validation, load_corpus
    from m2vtrain.split import split_train_test

    corpus = load_corpus(config)
    df = corpus.documents
    if is_cross_validation(config):
        train, test = df, df.iloc[0:0]
    else:
        train, test = split_train_test(df, config.test_fraction, config.seed)
    pool = build_pool(config, train, corpus.keyword_terms, corpus.wikipedia) if config.tokenlearn.enabled else None
    inputs = RunInputs(config, df, train, test, pool, corpus.keyword_terms, corpus.wikipedia, facts=dict(corpus.facts))
    if with_pairs and config.pairs.enabled:
        uncapped = dataclasses.replace(config, pairs=dataclasses.replace(config.pairs, max_pairs=None))
        anchors, _ = _all_pairs(uncapped, train, corpus.keyword_terms, corpus.wikipedia)
        inputs.pairs_uncapped = len(anchors)
        inputs.pairs = min(len(anchors), config.pairs.max_pairs or len(anchors))
    return inputs


def _token_stats(texts: Sequence[str], config: RunConfig, sample: int, seed: int) -> dict:
    """Mean teacher tokens per text (capped at max_seq_length, special tokens included) from a sample."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.teacher.model_name, trust_remote_code=config.teacher.trust_remote_code)
    chosen = list(texts) if len(texts) <= sample else random.Random(seed).sample(list(texts), sample)
    prefix = config.teacher.document_prefix
    lengths = np.array([len(ids) for ids in tokenizer([prefix + text for text in chosen])["input_ids"]])
    cap = config.teacher.max_seq_length or tokenizer.model_max_length
    capped = np.minimum(lengths, cap)
    return {
        "sampled_texts": len(chosen),
        "mean_tokens": float(capped.mean()),
        "median_tokens": float(np.median(capped)),
        "truncated_share": float((lengths > cap).mean()),
        "teacher_vocabulary": len(tokenizer),
    }


def _vocabulary_size(inputs: RunInputs) -> int:
    from m2vtrain.pipeline import _vocabulary_keywords, _vocabulary_texts
    from m2vtrain.vocab import build_vocabulary

    config = inputs.config
    terms = inputs.keyword_terms if config.keyword_lists.add_to_vocabulary else []
    vocabulary = build_vocabulary(
        _vocabulary_texts(config, inputs.train, inputs.wikipedia),
        _vocabulary_keywords(config, inputs.train),
        config.vocab,
        extra_keywords=terms,
    )
    return len(vocabulary)


def _store_coverage(texts: Sequence[str], config: RunConfig) -> int:
    """How many of `texts` the teacher embedding store already holds."""
    from m2vtrain.targets import EmbeddingStore, store_dir, text_digests

    store = EmbeddingStore(store_dir(Path(config.cache_dir) / "teacher", config.teacher), config.teacher)
    found, _, _ = store.lookup(text_digests(texts))
    return int(found.sum())


def _hours(seconds: float) -> float:
    return round(seconds / 3600, 2)


def estimate(report: dict, config: RunConfig, speed: Throughput, gpus_for_teacher: int) -> dict:
    """Hours per stage from the counts of `report` (see `prepare_run`) and the assumed `speed`."""
    teacher_tokens = report.get("teacher_texts_to_encode", 0) * report.get("tokens", {}).get("mean_tokens", 0.0)
    teacher = teacher_tokens / (speed.teacher_tokens_per_second * max(gpus_for_teacher, 1))
    examples = report.get("tokenlearn_examples", 0) * speed.training_factor(config.pca_dims)
    tokenlearn_epochs = min(speed.tokenlearn_epochs, config.tokenlearn.train.max_epochs or speed.tokenlearn_epochs)
    tokenlearn = examples * tokenlearn_epochs / speed.tokenlearn_examples_per_second
    tokenlearn_max = examples * (config.tokenlearn.train.max_epochs or tokenlearn_epochs) / speed.tokenlearn_examples_per_second
    pairs = report.get("pairs", 0) * speed.training_factor(config.pca_dims)
    pairs_epochs = min(speed.pairs_epochs, config.pairs.train.max_epochs or speed.pairs_epochs)
    pair_time = pairs * pairs_epochs / speed.pairs_per_second
    pair_max = pairs * (config.pairs.train.max_epochs or pairs_epochs) / speed.pairs_per_second
    encoders = 2 + len(config.baseline_models) + int(config.evaluate_teacher)  # model, tf-idf, baselines, teacher
    evaluation = encoders * len(config.eval_modes) * speed.eval_seconds_per_encoder
    stages = {
        "teacher_embeddings": _hours(teacher),
        "distillation": _hours(speed.distill_seconds),
        "tokenlearn": _hours(tokenlearn),
        "pair_training": _hours(pair_time),
        "evaluation": _hours(evaluation),
    }
    stages["total"] = round(sum(stages.values()), 2)
    stages["total_upper_bound"] = _hours(teacher + speed.distill_seconds + tokenlearn_max + pair_max + evaluation)
    return stages


def prepare_run(
    config: RunConfig,
    tokenize: bool = True,
    vocabulary: bool = True,
    token_sample: int = 100_000,
) -> tuple[dict, RunInputs]:
    """Counts of one run's data (no GPU, no training): documents, splits, tokenlearn texts, pairs, teacher
    tokens, cached share, vocabulary and model size."""
    started = time.perf_counter()
    inputs = run_inputs(config)
    docs = inputs.documents
    labels = docs["labels"] if "labels" in docs else pd.Series([{}] * len(docs))
    sectors = Counter(sector for item in labels for sector in (item.get("education_sector", ()) if isinstance(item, dict) else ()))
    report: dict = {
        "name": config.name,
        "documents": len(docs),
        "train_documents": len(inputs.train),
        "test_documents": len(inputs.test),
        "documents_per_sector": dict(sectors.most_common()),
        "keyword_list_terms": len(inputs.keyword_terms),
        "wikipedia_texts": inputs.facts.get("wikipedia_texts", 0),
        "per_document": {
            column: round(float(docs[column].map(len).mean()), 2)
            for column in ("keywords", "questions", "answers", "search_queries", "objectives", "entities")
            if column in docs and len(docs)
        },
        "pairs": inputs.pairs,
        "pairs_before_cap": inputs.pairs_uncapped,
    }
    if inputs.pool is not None:
        texts = inputs.pool.teacher_texts
        distinct = list(dict.fromkeys(texts))
        cached = _store_coverage(distinct, config)
        report.update(
            tokenlearn_examples=len(inputs.pool.examples),
            teacher_texts=len(texts),
            teacher_texts_distinct=len(distinct),
            teacher_texts_cached=cached,
            teacher_texts_to_encode=len(distinct) - cached,
            teacher_chars=int(sum(map(len, distinct))),
        )
        if tokenize:
            report["tokens"] = _token_stats(distinct, config, token_sample, config.seed)
    if vocabulary:
        added = _vocabulary_size(inputs)
        report["added_vocabulary"] = added
        base = report.get("tokens", {}).get("teacher_vocabulary")
        if base:
            tokens = base + added  # upper bound: model2vec skips entries the tokenizer already has
            report["model_tokens_upper_bound"] = tokens
            report["model_size_mb"] = round(tokens * config.pca_dims * BYTES_PER_VALUE[config.quantize_to] / 1e6, 1)
            report["training_gpu_gb"] = training_gpu_gb(config, tokens)
    report["prepare_seconds"] = round(time.perf_counter() - started, 1)
    return report, inputs


def training_gpu_gb(config: RunConfig, tokens: int) -> dict:
    """Estimated GPU memory of tokenlearn and pair training for `tokens` (see `m2vtrain memory`)."""
    from m2vtrain.sparse import estimate_training_memory, training_mode

    estimates = {}
    for stage, train in (("tokenlearn", config.tokenlearn.train), ("pairs", config.pairs.train)):
        mode = training_mode(train.sparse_embeddings, train.optimizer_states_on_cpu)
        estimates[stage] = {"mode": mode, "gb": estimate_training_memory(tokens, config.pca_dims, mode).gpu_gb}
    return estimates


def combined_teacher_work(configs: Sequence[RunConfig], digests: Sequence[np.ndarray]) -> dict:
    """Distinct teacher texts all runs need together (per teacher setup) and how many of them the store lacks:
    what `embed` encodes when it prepares several runs at once."""
    from m2vtrain.targets import EmbeddingStore, store_dir

    groups: dict[Path, list[int]] = {}
    for index, config in enumerate(configs):
        if config.tokenlearn.enabled:
            groups.setdefault(store_dir(Path(config.cache_dir) / "teacher", config.teacher), []).append(index)
    result = {}
    for folder, members in groups.items():
        union = np.unique(np.concatenate([digests[index] for index in members]))
        store = EmbeddingStore(folder, configs[members[0]].teacher)
        found, _, _ = store.lookup(union)
        result[folder.name] = {
            "runs": [configs[index].name for index in members],
            "distinct_texts": int(len(union)),
            "to_encode": int((~found).sum()),
        }
    return result


def union_texts(pools: Sequence[TokenlearnPool]) -> list[str]:
    """Distinct teacher texts of several runs, in first-seen order."""
    return list(dict.fromkeys(text for pool in pools for text in pool.teacher_texts))


def embed_runs(configs: Sequence[RunConfig]) -> dict:
    """Teacher embeddings for all tokenlearn texts of `configs`, one encoding pass per teacher setup.

    Runs with the same teacher setup share the store, so a text used by several runs is encoded once.

    :raises ValueError: if no config uses tokenlearn.
    """
    from m2vtrain.targets import encode_with_teacher, store_dir

    groups: dict[Path, list[RunConfig]] = {}
    for config in configs:
        if config.tokenlearn.enabled:
            groups.setdefault(store_dir(Path(config.cache_dir) / "teacher", config.teacher), []).append(config)
    if not groups:
        raise ValueError("None of the configs uses tokenlearn; there is nothing to embed.")
    summary = {}
    for folder, members in groups.items():
        pools = [run_inputs(config, with_pairs=False).pool for config in members]
        texts = union_texts(pools)
        started = time.perf_counter()
        logger.info("Embedding %d distinct texts for %s", len(texts), ", ".join(config.name for config in members))
        encode_with_teacher(texts, members[0].teacher, Path(members[0].cache_dir) / "teacher")
        summary[folder.name] = {
            "runs": [config.name for config in members],
            "texts": len(texts),
            "seconds": round(time.perf_counter() - started, 1),
        }
    return summary


def report_markdown(reports: Sequence[dict]) -> str:
    """A short Markdown summary of `prepare` reports."""
    lines = []
    for report in reports:
        lines.append(f"## {report['name']}")
        lines.append("")
        lines.append(
            f"- Documents: {report['documents']:,} ({report['train_documents']:,} train, {report['test_documents']:,} test)"
        )
        if report.get("documents_per_sector"):
            lines.append("- Per sector: " + ", ".join(f"{k} {v:,}" for k, v in report["documents_per_sector"].items()))
        if report.get("per_document"):
            lines.append("- Per document: " + ", ".join(f"{k} {v}" for k, v in report["per_document"].items()))
        if "tokenlearn_examples" in report:
            lines.append(
                f"- Tokenlearn: {report['tokenlearn_examples']:,} examples, {report['teacher_texts_distinct']:,} distinct "
                f"teacher texts ({report['teacher_texts_cached']:,} cached, {report['teacher_texts_to_encode']:,} to encode)"
            )
        tokens = report.get("tokens")
        if tokens:
            lines.append(
                f"- Teacher tokens per text: mean {tokens['mean_tokens']:.0f}, median {tokens['median_tokens']:.0f}, "
                f"truncated {tokens['truncated_share']:.1%}"
            )
        lines.append(f"- Pairs: {report['pairs']:,} (before cap {report['pairs_before_cap']:,})")
        if "added_vocabulary" in report:
            size = f", model about {report['model_size_mb']} MB" if "model_size_mb" in report else ""
            lines.append(f"- Added vocabulary: {report['added_vocabulary']:,}{size}")
        if "training_gpu_gb" in report:
            lines.append(
                "- Training GPU memory (estimate): "
                + ", ".join(f"{stage} {v['gb']} GB ({v['mode']})" for stage, v in report["training_gpu_gb"].items())
            )
        if "estimate_hours" in report:
            hours = report["estimate_hours"]
            lines.append(
                "- Estimate (hours): " + ", ".join(f"{k} {v}" for k, v in hours.items() if not k.startswith("total"))
                + f"; total {hours['total']} (upper bound {hours['total_upper_bound']})"
            )
        lines.append("")
    return "\n".join(lines)
