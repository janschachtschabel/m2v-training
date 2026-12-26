"""Domain evaluation: keyword, entity, question and search-query -> resource retrieval, title -> description
retrieval and linear probes for the subject and other metadata classifications."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize

from m2vtrain.corpus import document_text
from m2vtrain.lemma import InputMode, transform_inputs
from m2vtrain.split import normalize_key
from m2vtrain.targets import load_sentence_transformer

Encoder = Callable[[list[str]], "np.ndarray | sparse.spmatrix"]
K = 10


def is_model2vec(name: str) -> bool:
    """Whether `name` (local folder or Hub id) is a Model2Vec model, judged by its config.json.

    Transformers configs always name their `model_type`; Model2Vec configs say "model2vec" or, from older
    versions, nothing.

    Called at the start of a run to check comparison model names, so a wrong one fails in seconds.

    :raises FileNotFoundError: if `name` looks like a local path that does not exist or holds no config.json.
    :raises OSError: if the Hub cannot be reached or has no such model.
    """
    path = Path(name).expanduser()
    if path.exists():
        config_file = path / "config.json"
        if not config_file.exists():  # both Model2Vec and transformers folders have one
            raise FileNotFoundError(f"Vergleichsmodell {name} ist kein Modellordner (config.json fehlt).")
    elif path.is_absolute() or name.startswith((".", "~")) or "\\" in name:
        raise FileNotFoundError(f"Vergleichsmodell {name} nicht gefunden.")
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import RemoteEntryNotFoundError

        try:
            config_file = Path(hf_hub_download(name, "config.json"))
        except RemoteEntryNotFoundError:  # not LocalEntryNotFoundError: offline or network trouble must not decide
            return False
    config = json.loads(config_file.read_text(encoding="utf-8"))
    return config.get("model_type", "model2vec") == "model2vec" or "StaticModel" in (config.get("architectures") or [])


class Prompted:
    """An encoder that embeds queries differently from documents (e.g. with "query: " / "passage: " prefixes).

    Calling it embeds documents; `queries` embeds search queries, keywords, titles used as queries and questions.
    Encoders without this distinction are plain callables (see `queries_of`).
    """

    def __init__(self, documents: Encoder, queries: Encoder):
        self.documents = documents
        self.queries = queries

    def __call__(self, texts):
        return self.documents(texts)


def queries_of(encode: Encoder) -> Encoder:
    """The query side of an encoder: `encode.queries` for a `Prompted` encoder, else `encode` itself."""
    return getattr(encode, "queries", encode)


# Query/document prefixes the models' cards ask for, by name prefix (Hub id or local folder name).
KNOWN_PROMPTS = (
    ("intfloat/multilingual-e5-", "query: ", "passage: "),
    ("intfloat/e5-", "query: ", "passage: "),
    ("Snowflake/snowflake-arctic-embed-", "query: ", ""),
)


def known_prompts(name: str) -> tuple[str, str]:
    """(query prefix, document prefix) for `name`, ("", "") for models that need none."""
    base = name.replace("\\", "/")
    for prefix, query, document in KNOWN_PROMPTS:
        if base.startswith(prefix) or Path(base).name.startswith(prefix.split("/")[1]):
            return query, document
    return "", ""


def prompted(encode: Encoder, query_prefix: str, document_prefix: str) -> Encoder:
    """`encode` with prefixes for queries and documents; `encode` itself if both are empty."""
    if not query_prefix and not document_prefix:
        return encode
    return Prompted(
        lambda texts: encode([document_prefix + text for text in texts]),
        lambda texts: encode([query_prefix + text for text in texts]),
    )


def load_baseline(name: str, device: str | None = None, batch_size: int = 64) -> Encoder:
    """Encoder for a comparison model: Model2Vec models directly, any other model with sentence-transformers.

    Transformer baselines get the query/passage prefixes their cards ask for (`KNOWN_PROMPTS`: e5 "query: " /
    "passage: ", arctic-embed "query: " for queries only).
    """
    if is_model2vec(name):
        from model2vec import StaticModel

        return StaticModel.from_pretrained(name).encode
    model = load_sentence_transformer(name, device)
    encode = lambda texts: model.encode(list(texts), batch_size=batch_size, normalize_embeddings=True)  # noqa: E731
    return prompted(encode, *known_prompts(name))


@dataclass(frozen=True)
class EvalOptions:
    max_queries: int = 1000
    min_relevant_docs: int = 2
    max_title_pairs: int = 5000
    max_probe_train: int = 20000
    min_examples_per_subject: int = 20
    # Inverse regularization of the subject probe. The default C=1 over-regularizes L2-normalized features and
    # compresses differences between runs; on the education data used so far macro-F1 saturates around C=10 (C=100 adds nothing).
    probe_c: float = 10.0
    max_question_queries: int = 2000
    max_search_queries: int = 2000
    max_entity_queries: int = 1000
    # Metadata fields (keys of the documents' `labels`) that get a linear probe like the subject, e.g.
    # "content_type", "education_sector", "educational_context", "level". Fields with fewer than two classes of
    # `min_examples_per_subject` single-label documents are skipped.
    probe_fields: tuple[str, ...] = ()
    seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(self, "probe_fields", tuple(str(field) for field in self.probe_fields))


def recall_at_k(ranking: Sequence[int], relevant: set[int], k: int = K) -> float:
    """Capped recall: found relevant documents / min(relevant, k), so 1.0 is reachable for frequent keywords."""
    return len(set(ranking[:k]) & relevant) / min(len(relevant), k)


def ndcg_at_k(ranking: Sequence[int], relevant: set[int], k: int = K) -> float:
    dcg = sum(1 / math.log2(rank + 2) for rank, doc in enumerate(ranking[:k]) if doc in relevant)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return dcg / ideal


def mrr_at_k(ranking: Sequence[int], target: int, k: int = K) -> float:
    for rank, doc in enumerate(ranking[:k]):
        if doc == target:
            return 1 / (rank + 1)
    return 0.0


def _normalized(vectors) -> np.ndarray | sparse.spmatrix:
    """L2-normalized rows (dense or sparse), so dot products are cosine similarities for any encoder."""
    return normalize(vectors if sparse.issparse(vectors) else np.asarray(vectors, dtype=np.float32))


def _rankings(query_vectors, doc_vectors, k: int = K) -> np.ndarray:
    """Top-k document indices per query by cosine similarity; ties go to the earlier document (deterministic)."""
    scores = _normalized(query_vectors) @ _normalized(doc_vectors).T
    if sparse.issparse(scores):
        scores = scores.toarray()
    return np.argsort(-scores, axis=1, kind="stable")[:, : min(k, scores.shape[1])]


def keyword_retrieval(encode: Encoder, test_df: pd.DataFrame, options: EvalOptions) -> dict[str, float]:
    """Each keyword is a query; relevant are the test documents tagged with it. Documents are embedded without
    their keywords, so the model has to recognise the concept in title and description. Queries are also run
    lowercased, as users type them."""
    docs = [document_text(row, with_keywords=False) for _, row in test_df.iterrows()]
    relevant: dict[str, set[int]] = {}
    spelling: dict[str, str] = {}
    for index, keywords in enumerate(test_df["keywords"]):
        for keyword in keywords:
            relevant.setdefault(keyword.lower(), set()).add(index)
            spelling.setdefault(keyword.lower(), keyword)
    keys = sorted(key for key, docs_ in relevant.items() if len(docs_) >= options.min_relevant_docs)
    if len(keys) > options.max_queries:
        keys = random.Random(options.seed).sample(keys, options.max_queries)
    if not keys:
        return {"keyword_queries": 0}

    result: dict[str, float] = {"keyword_queries": len(keys)}
    doc_vectors = encode(docs)
    for prefix, queries in (("keyword", [spelling[key] for key in keys]), ("keyword_lower", keys)):
        rankings = _rankings(queries_of(encode)(queries), doc_vectors)
        result[f"{prefix}_ndcg@10"] = float(np.mean([ndcg_at_k(r, relevant[key]) for r, key in zip(rankings, keys)]))
        result[f"{prefix}_recall@10"] = float(np.mean([recall_at_k(r, relevant[key]) for r, key in zip(rankings, keys)]))
    return result


def title_retrieval(encode: Encoder, test_df: pd.DataFrame, options: EvalOptions) -> dict[str, float]:
    """Find each document's description from its title.

    Rows whose normalized title or description occurs more than once are left out: identical queries with
    different targets (or identical targets) cap the reachable score and let tie order decide.
    """
    rows = test_df[test_df["description"] != ""]
    titles, descriptions = rows["title"].map(normalize_key), rows["description"].map(normalize_key)
    rows = rows[~titles.duplicated(keep=False) & ~descriptions.duplicated(keep=False)]
    if len(rows) > options.max_title_pairs:
        rows = rows.sample(options.max_title_pairs, random_state=options.seed)
    if rows.empty:
        return {"title_queries": 0}
    rankings = _rankings(queries_of(encode)(rows["title"].tolist()), encode(rows["description"].tolist()))
    return {
        "title_queries": len(rows),
        "title_mrr@10": float(np.mean([mrr_at_k(r, i) for i, r in enumerate(rankings)])),
        "title_recall@10": float(np.mean([recall_at_k(r, {i}) for i, r in enumerate(rankings)])),
    }


def _one_per_document(
    test_df: pd.DataFrame, column: str, limit: int, seed: int
) -> tuple[list[str], list[int]]:
    """One seeded entry of the list column `column` per document that has one, at most `limit` of them."""
    rng = random.Random(seed)
    queries, targets = [], []
    for index, items in enumerate(test_df[column]):
        items = [item for item in (items if items is not None else []) if item]
        if items:
            queries.append(rng.choice(items))
            targets.append(index)
    if len(queries) > limit:
        chosen = sorted(rng.sample(range(len(queries)), limit))
        queries, targets = [queries[i] for i in chosen], [targets[i] for i in chosen]
    return queries, targets


def _known_item_retrieval(encode: Encoder, test_df: pd.DataFrame, column: str, name: str, limit: int, seed: int) -> dict:
    """Find each document (title and description, no keywords) from one of its `column` entries as the query."""
    if column not in test_df:
        return {}
    queries, targets = _one_per_document(test_df, column, limit, seed)
    if not queries:
        return {}
    docs = [document_text(row, with_keywords=False) for _, row in test_df.iterrows()]
    rankings = _rankings(queries_of(encode)(queries), encode(docs))
    return {
        f"{name}_queries": len(queries),
        f"{name}_mrr@10": float(np.mean([mrr_at_k(r, t) for r, t in zip(rankings, targets)])),
        f"{name}_recall@10": float(np.mean([recall_at_k(r, {t}) for r, t in zip(rankings, targets)])),
    }


def question_retrieval(encode: Encoder, test_df: pd.DataFrame, options: EvalOptions) -> dict[str, float]:
    """Find a document (title and description, no keywords) from one of its questions, as a search query.

    Only for documents that carry questions (the synthetic dataset); one seeded question per document.
    """
    return _known_item_retrieval(encode, test_df, "questions", "question", options.max_question_queries, options.seed)


def search_retrieval(encode: Encoder, test_df: pd.DataFrame, options: EvalOptions) -> dict[str, float]:
    """Find a document from one of its search queries (short queries as typed into a search box, from the
    synthetic datasets); one seeded query per document. The closest task to real search."""
    return _known_item_retrieval(encode, test_df, "search_queries", "search", options.max_search_queries, options.seed)


def entity_retrieval(encode: Encoder, test_df: pd.DataFrame, options: EvalOptions) -> dict[str, float]:
    """Like `keyword_retrieval` for named entities and key terms: each entity named by at least
    `min_relevant_docs` test documents is a query, relevant are those documents (embedded without keywords)."""
    if "entities" not in test_df:
        return {}
    relevant: dict[str, set[int]] = {}
    spelling: dict[str, str] = {}
    for index, names in enumerate(test_df["entities"]):
        for name in names if names is not None else []:
            relevant.setdefault(name.lower(), set()).add(index)
            spelling.setdefault(name.lower(), name)
    keys = sorted(key for key, docs_ in relevant.items() if len(docs_) >= options.min_relevant_docs)
    if len(keys) > options.max_entity_queries:
        keys = random.Random(options.seed).sample(keys, options.max_entity_queries)
    if not keys:
        return {}
    docs = [document_text(row, with_keywords=False) for _, row in test_df.iterrows()]
    doc_vectors = encode(docs)
    result: dict[str, float] = {"entity_queries": len(keys)}
    for prefix, queries in (("entity", [spelling[key] for key in keys]), ("entity_lower", keys)):
        rankings = _rankings(queries_of(encode)(queries), doc_vectors)
        result[f"{prefix}_ndcg@10"] = float(np.mean([ndcg_at_k(r, relevant[key]) for r, key in zip(rankings, keys)]))
        result[f"{prefix}_recall@10"] = float(np.mean([recall_at_k(r, relevant[key]) for r, key in zip(rankings, keys)]))
    return result


def _single_label(df: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
    single = values.map(lambda items: len(items) == 1 if items is not None else False)
    return df[single].assign(label=values[single].map(lambda items: items[0]))


def _probe(
    encode: Encoder, train: pd.DataFrame, test: pd.DataFrame, options: EvalOptions, name: str
) -> dict[str, float]:
    """Logistic-regression probe on frozen embeddings for single-label documents (`label` column)."""
    counts = train["label"].value_counts()
    classes = set(counts[counts >= options.min_examples_per_subject].index)
    train = train[train["label"].isin(classes)]
    if len(train) > options.max_probe_train:
        train = train.sample(options.max_probe_train, random_state=options.seed)
    test = test[test["label"].isin(classes)]
    if len(classes) < 2 or test.empty or train["label"].nunique() < 2:
        return {f"{name}_classes": len(classes)}

    def texts(frame: pd.DataFrame) -> list[str]:
        return [document_text(row, with_keywords=False) for _, row in frame.iterrows()]

    features = _normalized(encode(texts(train)))
    # saga is ~15x faster than lbfgs on high-dimensional sparse TF-IDF features; lbfgs suits dense embeddings.
    probe = LogisticRegression(C=options.probe_c, max_iter=2000, solver="saga" if sparse.issparse(features) else "lbfgs")
    probe.fit(features, train["label"])
    predicted = probe.predict(_normalized(encode(texts(test))))
    return {
        f"{name}_classes": len(classes),
        f"{name}_test_docs": len(test),
        f"{name}_macro_f1": float(
            f1_score(test["label"], predicted, average="macro", labels=sorted(set(test["label"])), zero_division=0)
        ),
    }


def subject_probe(
    encode: Encoder, train_df: pd.DataFrame, test_df: pd.DataFrame, options: EvalOptions
) -> dict[str, float]:
    """Logistic-regression probe on frozen embeddings, trained on train-split documents with exactly one subject.

    Classes need `min_examples_per_subject` documents in the whole train split; macro-F1 averages over the
    subjects present in the test split, so every run is scored on the same label set. Few documents carry a
    single hochschulfaechersystematik subject, so this mainly probes the school discipline vocabulary.
    """
    train = _single_label(train_df, train_df["subjects"])
    test = _single_label(test_df, test_df["subjects"])
    return _probe(encode, train, test, options, "subject")


def label_probes(
    encode: Encoder, train_df: pd.DataFrame, test_df: pd.DataFrame, options: EvalOptions
) -> dict[str, float]:
    """One probe per `options.probe_fields` metadata field (e.g. content type, education sector), like the
    subject probe; metrics are named `<field>_macro_f1`."""
    if not options.probe_fields or "labels" not in train_df:
        return {}

    def values(df: pd.DataFrame, field: str) -> pd.Series:
        return df["labels"].map(lambda labels: list(labels.get(field, ())) if isinstance(labels, dict) else [])

    result: dict[str, float] = {}
    for field in options.probe_fields:
        train = _single_label(train_df, values(train_df, field))
        test = _single_label(test_df, values(test_df, field))
        result.update(_probe(encode, train, test, options, field))
    return result


class _Memo:
    """Remembers an encoder's results for repeated identical inputs (the test documents are embedded by several
    tasks), up to `size` inputs each; keeps the `queries` side of a `Prompted` encoder separate."""

    def __init__(self, encode: Encoder, size: int = 6):
        self._encode = encode
        self._size = size
        self._results: dict[str, object] = {}
        if hasattr(encode, "queries"):
            self.queries = _Memo(encode.queries, size)

    def __call__(self, texts):
        key = hashlib.sha256("\x00".join(texts).encode("utf-8")).hexdigest() + str(len(texts))
        if key not in self._results:
            if len(self._results) >= self._size:
                self._results.pop(next(iter(self._results)))
            self._results[key] = self._encode(texts)
        return self._results[key]


def evaluate(
    encode: Encoder, train_df: pd.DataFrame, test_df: pd.DataFrame, options: EvalOptions
) -> dict[str, float]:
    """All domain tasks for one encoder."""
    encode = _Memo(encode)
    return {
        **keyword_retrieval(encode, test_df, options),
        **title_retrieval(encode, test_df, options),
        **question_retrieval(encode, test_df, options),
        **search_retrieval(encode, test_df, options),
        **entity_retrieval(encode, test_df, options),
        **subject_probe(encode, train_df, test_df, options),
        **label_probes(encode, train_df, test_df, options),
    }


def with_input_mode(encode: Encoder, mode: InputMode) -> Encoder:
    """Wrap an encoder so queries and documents go through the same input transform (raw or noun-lemma)."""
    mode = InputMode(mode)
    if mode is InputMode.MIXED:
        raise ValueError("Evaluation uses a fixed input mode: raw or lemma.")
    documents = lambda texts: encode(transform_inputs(texts, mode))  # noqa: E731
    if hasattr(encode, "queries"):
        return Prompted(documents, lambda texts: encode.queries(transform_inputs(texts, mode)))
    return documents


def tfidf_encoder(fit_texts: Sequence[str]) -> Encoder:
    """Lexical TF-IDF baseline fitted on the training corpus."""
    vectorizer = TfidfVectorizer(sublinear_tf=True)
    vectorizer.fit(fit_texts)
    return lambda texts: vectorizer.transform(texts)
