"""How well the pair sample covers the keywords, and whether keywords left out of it are found worse.

Pair training samples `pairs.max_pairs` of all possible pairs. A keyword that only a few documents carry can
then miss the sample entirely. This rebuilds the exact sample of a run (same data, split and seed, no teacher
needed), counts which keywords occur in it as an anchor, and measures for the teacher and the trained models how
well a keyword finds its own documents among a fixed set of training documents, split by

* whether the keyword was an anchor in the pair sample, and
* how many training documents carry it (1, 2-5, 6+).

Documents are embedded as "title. description" without keywords, as in the regular keyword evaluation. If the
gap between sampled and left-out keywords is much larger for the trained models than for the teacher, the
sample (not the data) is what the models miss.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from m2vtrain.corpus import document_text
from m2vtrain.evaluate import _rankings, ndcg_at_k, queries_of, recall_at_k

FREQUENCY_BUCKETS = (("1", 1, 1), ("2-5", 2, 5), ("6+", 6, None))


def frequency_bucket(count: int) -> str:
    for name, low, high in FREQUENCY_BUCKETS:
        if count >= low and (high is None or count <= high):
            return name
    return FREQUENCY_BUCKETS[0][0]


def coverage_stats(train_df: pd.DataFrame, anchors: Sequence[str], positives: Sequence[str]) -> dict:
    """Distinct keywords and keyword-document pairs of `train_df`, and how many of them the pair sample holds,
    per frequency bucket."""
    frequency = Counter(keyword for keywords in train_df["keywords"] for keyword in dict.fromkeys(keywords))
    anchor_set = set(anchors)
    sampled_pairs = set(zip(anchors, positives))
    keywords = {name: [0, 0] for name, _, _ in FREQUENCY_BUCKETS}
    pairs = {name: [0, 0] for name, _, _ in FREQUENCY_BUCKETS}
    for keyword, count in frequency.items():
        keywords[frequency_bucket(count)][0] += 1
        keywords[frequency_bucket(count)][1] += keyword in anchor_set
    for _, row in train_df.iterrows():
        document = document_text(row, with_keywords=False)
        for keyword in dict.fromkeys(row["keywords"]):
            bucket = frequency_bucket(frequency[keyword])
            pairs[bucket][0] += 1
            pairs[bucket][1] += (keyword, document) in sampled_pairs

    def table(counts):
        rows = {name: {"total": total, "in_sample": found, "share": found / total if total else None} for name, (total, found) in counts.items()}
        total = sum(total for total, _ in counts.values())
        found = sum(found for _, found in counts.values())
        rows["all"] = {"total": total, "in_sample": found, "share": found / total if total else None}
        return rows

    return {"sampled_pairs": len(anchors), "keywords": table(keywords), "keyword_document_pairs": table(pairs)}


def keyword_queries(
    train_df: pd.DataFrame, anchors: set[str], documents: int, max_per_bucket: int, seed: int
) -> tuple[list[str], list[dict]]:
    """A fixed sample of training documents (as "title. description") and the keyword queries over them, each
    with its relevant documents, frequency bucket and whether it was a pair anchor (at most `max_per_bucket` per
    combination)."""
    frequency = Counter(keyword for keywords in train_df["keywords"] for keyword in dict.fromkeys(keywords))
    rows = train_df if len(train_df) <= documents else train_df.sample(n=documents, random_state=seed)
    docs = [document_text(row, with_keywords=False) for _, row in rows.iterrows()]
    relevant: dict[str, set[int]] = {}
    for index, keywords in enumerate(rows["keywords"]):
        for keyword in keywords:
            relevant.setdefault(keyword, set()).add(index)
    groups: dict[tuple[bool, str], list[str]] = {}
    for keyword in sorted(relevant):
        groups.setdefault((keyword in anchors, frequency_bucket(frequency[keyword])), []).append(keyword)
    queries = []
    for (in_sample, bucket), keywords in sorted(groups.items()):
        if len(keywords) > max_per_bucket:
            keywords = sorted(random.Random(seed).sample(keywords, max_per_bucket))
        queries += [{"keyword": keyword, "relevant": relevant[keyword], "in_sample": in_sample, "bucket": bucket} for keyword in keywords]
    return docs, queries


def retrieval_by_group(encode: Callable, docs: Sequence[str], queries: Sequence[dict]) -> dict:
    """nDCG@10 and recall@10 per (in sample, frequency bucket) group and over each half."""
    doc_vectors = encode(list(docs))
    rankings = _rankings(queries_of(encode)([query["keyword"] for query in queries]), doc_vectors)
    scores: dict[str, list[tuple[float, float]]] = {}
    for ranking, query in zip(rankings, queries):
        values = (ndcg_at_k(ranking, query["relevant"]), recall_at_k(ranking, query["relevant"]))
        side = "in_sample" if query["in_sample"] else "left_out"
        for key in (f"{side}/{query['bucket']}", f"{side}/all"):
            scores.setdefault(key, []).append(values)
    return {
        key: {"queries": len(values), "ndcg@10": float(np.mean([v[0] for v in values])), "recall@10": float(np.mean([v[1] for v in values]))}
        for key, values in sorted(scores.items())
    }


def pair_coverage(
    config,
    models: Mapping[str, str],
    documents: int = 20000,
    max_per_bucket: int = 2000,
    device: str | None = None,
    progress=print,
) -> dict:
    """Rebuild the run's pair sample, count the keyword coverage and compare `models` (label -> Hub id or local
    folder) on keywords inside and outside the sample."""
    from m2vtrain.evaluate import load_baseline
    from m2vtrain.pipeline import _all_pairs, is_cross_validation, load_corpus
    from m2vtrain.split import split_train_test

    if is_cross_validation(config):
        raise ValueError("Pair coverage needs a run with a test split, not cross-validation.")
    progress("Loading the corpus and rebuilding the pair sample")
    corpus = load_corpus(config)
    train, _ = split_train_test(corpus.documents, config.test_fraction, config.seed)
    anchors, positives = _all_pairs(config, train, corpus.keyword_terms, corpus.wikipedia)
    result = {"config": config.name, "coverage": coverage_stats(train, anchors, positives)}
    docs, queries = keyword_queries(train, set(anchors), documents, max_per_bucket, config.seed)
    del anchors, positives
    result["documents"] = len(docs)
    result["models"] = {}
    for label, name in models.items():
        progress(f"Evaluating {label} ({name}) on {len(queries)} keyword queries")
        result["models"][label] = retrieval_by_group(load_baseline(name, device), docs, queries)
    return result


def coverage_markdown(result: dict) -> str:
    """The coverage counts and the per-group scores as Markdown tables."""
    lines = ["| Frequency (training docs) | Keywords | as pair anchor | Keyword-document pairs | in sample |", "|---|---|---|---|---|"]
    keywords, pairs = result["coverage"]["keywords"], result["coverage"]["keyword_document_pairs"]
    for bucket in [name for name, _, _ in FREQUENCY_BUCKETS] + ["all"]:
        k, p = keywords[bucket], pairs[bucket]
        share = lambda row: "–" if row["share"] is None else f"{row['share']:.1%}"  # noqa: E731
        lines.append(f"| {bucket} | {k['total']:,} | {k['in_sample']:,} ({share(k)}) | {p['total']:,} | {p['in_sample']:,} ({share(p)}) |")
    groups = sorted({key for scores in result["models"].values() for key in scores})
    if groups:
        lines += ["", "nDCG@10 of keyword -> own documents among " + f"{result['documents']:,} training documents:", ""]
        lines.append("| Model | " + " | ".join(groups) + " |")
        lines.append("|---|" + "---|" * len(groups))
        for label, scores in result["models"].items():
            cells = [f"{scores[g]['ndcg@10']:.3f} ({scores[g]['queries']})" if g in scores else "–" for g in groups]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
