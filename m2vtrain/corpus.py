"""Turn prepared documents (and keyword lists) into tokenlearn texts and contrastive pairs."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field

import pandas as pd

from m2vtrain.lemma import to_lemma_text


_SENTENCE_END = (".", "!", "?", ":")


def document_text(row: pd.Series, with_keywords: bool) -> str:
    """'Title. Description[. kw1, kw2]' with empty parts left out and no doubled punctuation."""
    parts = [part for part in (row["title"], row["description"]) if part]
    if with_keywords and len(row["keywords"]):
        parts.append(", ".join(row["keywords"]))
    text = ""
    for part in parts:
        if text:
            text += " " if text.endswith(_SENTENCE_END) else ". "
        text += part
    return text


def _sample(items: list, limit: int | None, seed: int) -> list:
    if limit is None or limit >= len(items):
        return items
    return random.Random(seed).sample(items, limit)


def _list(row, column: str) -> list:
    value = row.get(column) if hasattr(row, "get") else None
    return list(value) if value is not None and not isinstance(value, str) else []


def document_texts(
    row,
    chunk_chars: int | None = None,
    questions: bool = True,
    metadata: bool = False,
    search_queries: bool = False,
    objectives: bool = True,
) -> list[str]:
    """All tokenlearn texts of one document: 'title. description. keywords' first, then structured metadata
    (if `metadata`), full-text chunks (if `chunk_chars` is set), questions (if `questions`), answers, search
    queries (if `search_queries`) and learning objectives (if `objectives`), where the document has them."""
    from m2vtrain.sources import chunk_text  # local import: sources imports this module's neighbours

    texts = [document_text(row, with_keywords=True)]
    if metadata:
        meta = row.get("metadata") if hasattr(row, "get") else ""
        if meta:
            texts.append(str(meta))
    fulltext = row.get("fulltext") if hasattr(row, "get") else ""
    if fulltext and chunk_chars:
        texts += chunk_text(fulltext, chunk_chars)
    texts += [text for text in (_list(row, "questions") if questions else []) + _list(row, "answers") if text]
    if search_queries:
        texts += [text for text in _list(row, "search_queries") if text]
    if objectives:
        texts += [text for text in _list(row, "objectives") if text]
    return texts


def training_texts(df: pd.DataFrame, max_texts: int | None, seed: int) -> list[str]:
    """Texts (with keywords) whose teacher embeddings become the tokenlearn targets."""
    texts = [document_text(row, with_keywords=True) for _, row in df.iterrows()]
    return _sample(texts, max_texts, seed)


@dataclass(frozen=True)
class Example:
    """One tokenlearn example: the static model's input and which teacher text gives its target.

    `document` is the row label of the source document, or None for keyword-list terms (training data of every
    fold). `transform` says whether the run's input mode (raw/lemma/mixed) still applies to `text`; explicit
    spelling variants of keyword terms are used as they are.
    """

    teacher_index: int
    text: str
    document: object = None
    transform: bool = True


@dataclass
class TokenlearnPool:
    teacher_texts: list[str] = field(default_factory=list)
    examples: list[Example] = field(default_factory=list)

    def select(self, documents: set | None) -> list[Example]:
        """Examples of the given documents (row labels) plus all keyword-list examples; None selects all."""
        if documents is None:
            return list(self.examples)
        return [example for example in self.examples if example.document is None or example.document in documents]


def keyword_variants(term: str, lowercase: bool, lemma: bool) -> list[str]:
    """Spellings of a keyword term that should map to its teacher embedding: the term, its lowercase form and
    its noun base forms (each only if different)."""
    variants = [term]
    if lowercase:
        variants.append(term.lower())
    if lemma:
        variants.append(to_lemma_text(term))
    return list(dict.fromkeys(variant for variant in variants if variant))


@dataclass(frozen=True)
class EntityTerm:
    """A named entity or key term used by `documents` records; `forms` are its other spellings in the texts."""

    name: str
    document: object
    documents: int
    forms: tuple[str, ...] = ()


def entity_terms(df: pd.DataFrame, min_docs: int = 1, max_terms: int | None = None) -> list[EntityTerm]:
    """Entity names of `df` used by at least `min_docs` records (case-insensitive), the most frequent first.

    Each term keeps the most frequent spelling, the row label of the first record that names it (so a
    cross-validation fold uses only terms of its training records) and the surface forms seen in the texts.
    """
    counts: dict[str, int] = {}
    spellings: dict[str, dict[str, int]] = {}
    first: dict[str, object] = {}
    forms: dict[str, dict[str, None]] = {}
    has_forms = "entity_forms" in df
    for label, names, entity_forms in zip(df.index, df["entities"], df["entity_forms"] if has_forms else [()] * len(df)):
        for name in names if names is not None else ():
            key = name.lower()
            counts[key] = counts.get(key, 0) + 1
            spelling = spellings.setdefault(key, {})
            spelling[name] = spelling.get(name, 0) + 1
            first.setdefault(key, label)
        for name, surface in entity_forms if entity_forms is not None else ():
            forms.setdefault(name.lower(), {})[surface] = None
    keys = sorted((key for key, count in counts.items() if count >= min_docs), key=lambda key: (-counts[key], key))
    if max_terms is not None:
        keys = keys[:max_terms]
    terms = []
    for key in keys:
        name = max(spellings[key].items(), key=lambda item: item[1])[0]
        terms.append(EntityTerm(name, first[key], counts[key], tuple(form for form in forms.get(key, {}) if form != name)))
    return terms


def _sample_units(units: list[tuple[object, str, bool]], max_texts: int | None, seed: int) -> list[tuple[object, str]]:
    """Sample (label, text, is_document_text) units to `max_texts`.

    Without extra texts this is exactly `_sample` (cached teacher embeddings of earlier runs stay valid). With
    extras, every document's own text is kept first and the remaining budget is sampled from the extras, so a
    cap never drops whole documents.
    """
    if max_texts is None or max_texts >= len(units) or all(primary for _, _, primary in units):
        return [(label, text) for label, text, _ in _sample(units, max_texts, seed)]
    primary = [(label, text) for label, text, is_primary in units if is_primary]
    if len(primary) >= max_texts:
        return _sample(primary, max_texts, seed)
    extras = [(label, text) for label, text, is_primary in units if not is_primary]
    return primary + _sample(extras, max_texts - len(primary), seed)


def build_tokenlearn_pool(
    df: pd.DataFrame,
    max_texts: int | None,
    seed: int,
    chunk_chars: int | None = None,
    questions: bool = True,
    keyword_terms: Sequence[str] = (),
    lowercase_variants: bool = True,
    lemma_variants: bool = True,
    metadata: bool = False,
    search_queries: bool = False,
    objectives: bool = True,
    entities: Sequence[EntityTerm] = (),
    extra_texts: Sequence[str] = (),
) -> TokenlearnPool:
    """Teacher texts and examples for tokenlearn.

    Document texts come first, in row order, sampled to `max_texts` (for frames without full texts, questions
    or keyword lists this is exactly `training_texts`, so cached teacher embeddings stay valid; with extra texts
    every document keeps its own text). Keyword terms follow, each with its spelling variants as extra examples,
    then entity terms (not already keyword terms), each attributed to the first document that names it, with its
    variants and surface forms. `extra_texts` (e.g. Wikipedia leads) come last; like keyword terms they belong to
    no document and are used in every fold.
    """
    units = [
        (label, text, index == 0)
        for label, row in df.iterrows()
        for index, text in enumerate(document_texts(row, chunk_chars, questions, metadata, search_queries, objectives))
    ]
    pool = TokenlearnPool()
    for label, text in _sample_units(units, max_texts, seed):
        pool.examples.append(Example(len(pool.teacher_texts), text, label, True))
        pool.teacher_texts.append(text)
    known = set()
    for term in dict.fromkeys(keyword_terms):
        known.add(term.lower())
        index = len(pool.teacher_texts)
        pool.teacher_texts.append(term)
        pool.examples += [Example(index, variant, None, False) for variant in keyword_variants(term, lowercase_variants, lemma_variants)]
    for entity in entities:
        if entity.name.lower() in known:
            continue
        known.add(entity.name.lower())
        index = len(pool.teacher_texts)
        pool.teacher_texts.append(entity.name)
        variants = keyword_variants(entity.name, lowercase_variants, lemma_variants) + list(entity.forms)
        pool.examples += [Example(index, variant, entity.document, False) for variant in dict.fromkeys(variants)]
    for text in dict.fromkeys(extra_texts):
        pool.examples.append(Example(len(pool.teacher_texts), text, None, True))
        pool.teacher_texts.append(text)
    return pool


def build_pairs(
    df: pd.DataFrame,
    max_pairs: int | None,
    seed: int,
    questions: bool = True,
    answers: bool = False,
    search_queries: bool = False,
    objectives: bool = True,
    entities: bool = False,
    metadata: bool = False,
) -> tuple[list[str], list[str]]:
    """Contrastive pairs: each keyword -> its document (without keywords), title -> description and, where the
    document has them, each question -> its document and (with `answers`) each question -> its answer; with the
    other flags also search query -> document, learning objective -> document, entity name -> document and
    metadata text -> document."""
    pairs: list[tuple[str, str]] = []
    for _, row in df.iterrows():
        document = document_text(row, with_keywords=False)
        pairs.extend((keyword, document) for keyword in row["keywords"])
        if row["description"]:
            pairs.append((row["title"], row["description"]))
        if questions:
            pairs.extend((question, document) for question in _list(row, "questions") if question)
        if answers:
            pairs.extend(
                (question, answer)
                for question, answer in zip(_list(row, "questions"), _list(row, "answers"))
                if question and answer
            )
        if search_queries:
            pairs.extend((query, document) for query in _list(row, "search_queries") if query)
        if objectives:
            pairs.extend((objective, document) for objective in _list(row, "objectives") if objective)
        if entities:
            pairs.extend((name, document) for name in _list(row, "entities") if name)
        if metadata:
            meta = row.get("metadata") if hasattr(row, "get") else ""
            if meta:
                pairs.append((str(meta), document))
    pairs = _sample(pairs, max_pairs, seed)
    return [anchor for anchor, _ in pairs], [positive for _, positive in pairs]


def keyword_list_pairs(
    df: pd.DataFrame, keyword_terms: Sequence[str], max_docs_per_keyword: int, seed: int
) -> tuple[list[str], list[str]]:
    """Pairs keyword term -> document (without keywords) for documents whose title, description or full text
    mention the term as whole words."""
    from m2vtrain.sources import keyword_mentions

    rows = list(df.iterrows())
    search_texts = [
        " ".join([row["title"], row["description"], str(row.get("fulltext") or "")]) for _, row in rows
    ]
    mentions = keyword_mentions(keyword_terms, search_texts, max_docs_per_keyword, seed)
    anchors, positives = [], []
    for term, indices in mentions.items():
        for index in indices:
            anchors.append(term)
            positives.append(document_text(rows[index][1], with_keywords=False))
    return anchors, positives
