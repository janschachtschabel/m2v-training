"""Openly licensed data sources: the synthetic German education datasets, German Wikipedia leads and plain
keyword lists.

All produce data that can be documented and published alongside a model:

- `load_synthetic` reads one or more of the `JanSchachtschabel/synthetic-german-educational-materials-*`
  datasets (CC BY 4.0, LLM-written texts; all share one column schema) from the Hugging Face Hub or local copies
  and maps them to the internal document layout, including search queries, learning objectives, named entities
  and the metadata classifications.
- `load_wikipedia` reads `JanSchachtschabel/wikipedia-de-einleitungen` (CC BY-SA 4.0, lead sections of German
  Wikipedia articles) as extra general-language texts for tokenlearn and title -> lead pairs; they never enter
  the evaluation.
- `load_keyword_lists` reads plain term lists (one keyword per line). Such a list holds only terms, no
  documents; `extract_keyword_list` builds one from local metadata exports.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from m2vtrain.data import PREPARED_COLUMNS
from m2vtrain.keywords import clean_keyword_list, load_stoplist

logger = logging.getLogger(__name__)

SYNTHETIC_DATASET = "JanSchachtschabel/synthetic-german-educational-materials-50k"
SYNTHETIC_LICENSE = "cc-by-4.0"
WIKIPEDIA_DATASET = "JanSchachtschabel/wikipedia-de-einleitungen"
WIKIPEDIA_LICENSE = "cc-by-sa-4.0"
# Optional document columns besides PREPARED_COLUMNS; WLO rows get empty values.
# `entities`: names of the record's (non-fictional) named entities and key terms; `entity_forms`: (name, surface
# form) pairs where the full text spells an entity differently (inflected, abbreviated); `labels`: metadata
# classifications per field (lists of strings), e.g. {"content_type": ["Arbeitsblatt"]}, for the label probes.
LIST_COLUMNS = ("questions", "answers", "search_queries", "objectives", "entities", "entity_forms")
EXTRA_COLUMNS = (
    "fulltext", "questions", "answers", "search_queries", "objectives", "entities", "entity_forms", "metadata",
    "labels", "group", "source",
)
DOCUMENT_COLUMNS = [*PREPARED_COLUMNS, *EXTRA_COLUMNS]
# Metadata fields of the synthetic datasets, with the German label used in the metadata training text. The first
# six keep the order of earlier versions; fields a record leaves empty are skipped.
METADATA_FIELDS = (
    ("subject", "Fach"),
    ("topic", "Thema"),
    ("target_group", "Zielgruppe"),
    ("level", "Bildungsstufe"),
    ("content_type", "Materialart"),
    ("educational_context", "Bildungskontext"),
    ("education_sector", "Bildungsbereich"),
    ("discipline", "Fachgebiet"),
    ("curriculum", "Lehrplan"),
    ("occupation", "Beruf"),
    ("competence", "Kompetenz"),
    ("teaching_level", "Anspruchsniveau"),
    ("text_type", "Textsorte"),
    ("media_form", "Medienform"),
    ("didactic_function", "Didaktische Funktion"),
    ("cognitive_level", "Kognitive Stufe"),
    ("social_form", "Sozialform"),
    ("learning_venue", "Lernort"),
    ("programme_area", "Programmbereich"),
    ("event_format", "Veranstaltungsformat"),
    ("early_childhood_area", "Bildungsbereich Kita"),
    ("cross_cutting_topic", "Querschnittsthema"),
    ("digcomp_competence", "DigComp-Kompetenz"),
)
SECTOR_NAMES = {
    "school": "Schule",
    "higher_education": "Hochschule",
    "vocational": "Berufliche Bildung",
    "adult_education": "Erwachsenenbildung",
    "early_childhood": "Frühkindliche Bildung",
}
_MARKDOWN = re.compile(r"(^|\s)[#>*_`|-]+(?=\s)|[*_`]{1,3}(?=\S)|(?<=\S)[*_`]{1,3}", re.MULTILINE)
_SPACES = re.compile(r"[ \t]+")
_HUB_ID = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")


@dataclass(frozen=True)
class SyntheticOptions:
    """How the synthetic dataset is read.

    `dataset` is a Hub dataset id, a local folder with parquet files or a single parquet file; `datasets` lists
    several of them (same column schema, e.g. the per-sector datasets) and then replaces `dataset`. All splits
    are read by default; train/test separation is done by `m2vtrain` itself (grouped by topic), so every record
    can serve for training in k-fold cross-validation. With `deduplicate`, records whose id or normalized title
    and description already occurred in an earlier dataset are dropped (the sector datasets may extend the 50k
    dataset).

    `use_search_queries`, `use_learning_objectives` and `use_entities` add those fields as tokenlearn texts and
    query -> document pairs. Fictional entities (invented names in the generated texts) are left out unless
    `include_fictional_entities`; `max_entities_per_doc` caps them per record (null: all). Entity names used by
    at least `entity_min_docs` records also become tokenlearn terms (with their surface forms in the texts as
    spelling variants), at most `max_entity_terms` of them, the most frequent first.
    """

    enabled: bool = False
    dataset: str = SYNTHETIC_DATASET
    datasets: tuple[str, ...] = ()
    revision: str | None = None
    splits: tuple[str, ...] = ("train", "validation", "test")
    use_fulltext: bool = True
    fulltext_chunk_chars: int = 1200
    use_questions: bool = True
    max_questions_per_doc: int | None = 3
    use_answers: bool = False
    # One extra training text per document from subject, topic, target group, level and material type.
    use_metadata: bool = False
    # One pair per document: metadata text -> document (with use_metadata), for faceted queries.
    metadata_pairs: bool = False
    use_search_queries: bool = False
    use_learning_objectives: bool = False
    use_entities: bool = False
    include_fictional_entities: bool = False
    max_entities_per_doc: int | None = None
    entity_min_docs: int = 2
    max_entity_terms: int | None = None
    deduplicate: bool = True
    max_documents: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "splits", tuple(self.splits))
        object.__setattr__(self, "datasets", tuple(str(item) for item in self.datasets))
        if self.max_entities_per_doc is not None and self.max_entities_per_doc < 1:
            raise ValueError("synthetic.max_entities_per_doc must be at least 1 (or null for all).")
        if self.max_entity_terms is not None and self.max_entity_terms < 1:
            raise ValueError("synthetic.max_entity_terms must be at least 1 (or null for all).")
        if self.entity_min_docs < 1:
            raise ValueError("synthetic.entity_min_docs must be at least 1.")
        if self.fulltext_chunk_chars < 200:
            raise ValueError(f"synthetic.fulltext_chunk_chars must be at least 200, got {self.fulltext_chunk_chars}.")
        if self.max_questions_per_doc is not None and self.max_questions_per_doc < 1:
            raise ValueError("synthetic.max_questions_per_doc must be at least 1 (or null for all).")
        if self.max_documents is not None and self.max_documents < 1:
            raise ValueError("synthetic.max_documents must be at least 1 (or null for all).")

    @property
    def dataset_names(self) -> tuple[str, ...]:
        """The datasets to read: `datasets` if given, else `dataset`."""
        return self.datasets or (self.dataset,)


@dataclass(frozen=True)
class WikipediaOptions:
    """Lead sections of German Wikipedia articles as extra general-language training data.

    `field` is "excerpt" (at most 600 characters, cut at a sentence end) or "text" (the cleaned lead, up to
    5,000 characters, split into chunks of `chunk_chars`). `max_articles` articles are sampled (seeded); texts
    shorter than `min_chars` are skipped. The texts become tokenlearn examples (`tokenlearn`) and title -> text
    pairs (`pairs`); `add_to_vocabulary` also counts their words for the vocabulary (off by default: the many
    proper names would push education words out of a capped vocabulary). Wikipedia texts are training data of
    every fold and never part of the evaluation.
    """

    enabled: bool = False
    dataset: str = WIKIPEDIA_DATASET
    revision: str | None = None
    field: str = "excerpt"
    max_articles: int | None = 300_000
    chunk_chars: int = 1200
    min_chars: int = 80
    tokenlearn: bool = True
    pairs: bool = True
    add_to_vocabulary: bool = False

    def __post_init__(self) -> None:
        if self.field not in ("excerpt", "text"):
            raise ValueError(f"wikipedia.field must be 'excerpt' or 'text', got {self.field!r}.")
        if self.max_articles is not None and self.max_articles < 1:
            raise ValueError("wikipedia.max_articles must be at least 1 (or null for all).")
        if self.chunk_chars < 200:
            raise ValueError(f"wikipedia.chunk_chars must be at least 200, got {self.chunk_chars}.")


@dataclass(frozen=True)
class KeywordListOptions:
    """Extra keyword lists (plain text, one term per line, optional `<tab>count`).

    The terms are used without any documents: as vocabulary entries, as tokenlearn texts (the static model learns
    the teacher embedding of each term, also from its lowercase and noun-base-form spelling), and as queries for
    keyword -> document pairs with documents of the corpus that mention the term.
    """

    files: tuple[str, ...] = ()
    min_count: int = 1
    max_keywords: int | None = None
    add_to_vocabulary: bool = True
    tokenlearn: bool = True
    lowercase_inputs: bool = True
    lemma_inputs: bool = True
    pairs: bool = True
    max_docs_per_keyword: int = 3

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", tuple(str(item) for item in self.files))
        if self.min_count < 1:
            raise ValueError("keyword_lists.min_count must be at least 1.")
        if self.max_keywords is not None and self.max_keywords < 1:
            raise ValueError("keyword_lists.max_keywords must be at least 1 (or null for all).")
        if self.max_docs_per_keyword < 1:
            raise ValueError("keyword_lists.max_docs_per_keyword must be at least 1.")


# --- synthetic dataset -------------------------------------------------------------------------------------------


def _split_of(path: Path) -> str:
    """'train' for 'train-00000-of-00001.parquet' or 'train.parquet'."""
    return path.name.split("-")[0].split(".")[0]


def parquet_files(dataset: str, splits: Sequence[str], revision: str | None = None) -> list[Path]:
    """Parquet files of the selected splits of `dataset` (Hub id, local folder or single file), downloaded from
    the Hub when `dataset` is no local path.

    :raises FileNotFoundError: if no parquet file of the selected splits is found.
    """
    local = Path(dataset).expanduser()
    if local.is_file():
        files = [local]
    elif local.is_dir():
        files = sorted(local.rglob("*.parquet"))
    elif not _HUB_ID.fullmatch(dataset):
        raise FileNotFoundError(f"Dataset not found: {dataset}")
    else:
        from huggingface_hub import HfApi, hf_hub_download

        names = [
            name
            for name in HfApi().list_repo_files(dataset, repo_type="dataset", revision=revision)
            if name.endswith(".parquet")
        ]
        names = [name for name in names if _split_of(Path(name)) in splits]
        files = [Path(hf_hub_download(dataset, name, repo_type="dataset", revision=revision)) for name in sorted(names)]
    if not local.is_file():  # a single file given explicitly is read whatever its name
        order = {split: index for index, split in enumerate(splits)}
        files = sorted((path for path in files if _split_of(path) in order), key=lambda path: (order[_split_of(path)], path.name))
    if not files:
        raise FileNotFoundError(f"No parquet files for splits {list(splits)} in {dataset}")
    return files


def synthetic_files(options: SyntheticOptions, dataset: str | None = None) -> list[Path]:
    """Parquet files of the selected splits of one synthetic dataset (default: `options.dataset`).

    :raises FileNotFoundError: if no parquet file of the selected splits is found.
    """
    return parquet_files(dataset or options.dataset, options.splits, options.revision)


def _as_list(value) -> list:
    """Parquet list cells arrive as numpy arrays, lists or None."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    try:
        return list(value)
    except TypeError:
        return []


def _qa_pairs(pairs, doc_id: str, limit: int | None) -> list[dict]:
    """The record's question-answer pairs, at most `limit` of them in a sample seeded by the record id (the
    dataset lists them by question type, so the first ones would all be of one type)."""
    import random

    items = [pair for pair in _as_list(pairs) if isinstance(pair, dict) and pair.get("question")]
    if limit is not None and len(items) > limit:
        chosen = sorted(random.Random(doc_id).sample(range(len(items)), limit))
        items = [items[i] for i in chosen]
    return items


def _qa_field(pairs: list[dict], key: str) -> list[str]:
    return [str(pair.get(key) or "").strip() for pair in pairs if pair.get(key)]


def strip_markdown(text: str) -> str:
    """Plain text from the dataset's Markdown full texts: no heading, list or emphasis markers."""
    lines = (_SPACES.sub(" ", _MARKDOWN.sub(r"\1", line)).strip() for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split a plain text into chunks of whole paragraphs (whole sentences for overlong paragraphs)."""
    chunks: list[str] = []
    current = ""
    pieces: list[str] = []
    for paragraph in text.split("\n"):
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
        else:
            pieces += re.split(r"(?<=[.!?])\s+", paragraph)
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        if current and len(current) + 1 + len(piece) > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current} {piece}".strip() if current else piece[:max_chars]
    if current:
        chunks.append(current)
    return chunks


def _clean_text(value) -> str:
    """A stripped string, empty for null-like parquet values."""
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "<na>"} else text


def _strings(value) -> list[str]:
    """A metadata cell (string, list, array or null) as a list of non-empty strings."""
    return [text for text in (_clean_text(item) for item in _as_list(value)) if text]


def _labels(row: Mapping) -> dict[str, list[str]]:
    """The record's metadata classifications per METADATA_FIELDS name; empty fields are left out.

    `education_sector` is stored with its German name (e.g. "Hochschule"); `discipline` is left out where it only
    repeats `subject`.
    """
    labels: dict[str, list[str]] = {}
    for name, _ in METADATA_FIELDS:
        values = _strings(row.get(name))
        if name == "education_sector":
            values = [SECTOR_NAMES.get(value, value) for value in values]
        if name == "discipline" and values == labels.get("subject"):
            continue
        if values:
            labels[name] = list(dict.fromkeys(values))
    return labels


def metadata_text(labels: Mapping[str, Sequence[str]]) -> str:
    """Metadata classifications as one training text: 'Fach: Mathematik. Thema: Bruch. Materialart: ...'."""
    return ". ".join(
        f"{label}: {', '.join(labels[name])}" for name, label in METADATA_FIELDS if labels.get(name)
    )


def _questions_of(items) -> list[str]:
    return [text for text in (_clean_text(item) for item in _as_list(items)) if text]


def _objectives(items) -> list[str]:
    objectives = []
    for item in _as_list(items):
        text = _clean_text(item.get("objective") if isinstance(item, Mapping) else item)
        if text:
            objectives.append(text)
    return objectives


def _entities(items, include_fictional: bool, limit: int | None) -> tuple[list[str], list[tuple[str, str]]]:
    """Entity names (case-insensitively unique, in order) and (name, surface form) pairs for differing forms."""
    names: dict[str, str] = {}
    forms: list[tuple[str, str]] = []
    for item in _as_list(items):
        if not isinstance(item, Mapping):
            continue
        name = _clean_text(item.get("name"))
        if not name or (item.get("fictional") is True and not include_fictional):
            continue
        if name.lower() not in names:
            if limit is not None and len(names) >= limit:
                continue
            names[name.lower()] = name
        surface = _clean_text(item.get("text"))
        name = names[name.lower()]
        if surface and surface != name and (name, surface) not in forms:
            forms.append((name, surface))
    return list(names.values()), forms


def _read_dataset(options: SyntheticOptions, dataset: str) -> pd.DataFrame:
    files = synthetic_files(options, dataset)
    logger.info("Reading synthetic dataset %s: %s", dataset, ", ".join(path.name for path in files))
    return pd.concat([pd.read_parquet(path) for path in files], ignore_index=True)


def _deduplicate(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop records whose id, or normalized title plus description, occurred in an earlier row."""
    from m2vtrain.split import normalize_key

    ids = frame["id"].fillna("").astype(str) if "id" in frame else pd.Series([""] * len(frame), index=frame.index)
    texts = (
        frame.get("title", pd.Series([""] * len(frame), index=frame.index)).fillna("").astype(str).map(normalize_key)
        + "\t"
        + frame.get("description", pd.Series([""] * len(frame), index=frame.index)).fillna("").astype(str).map(normalize_key)
    )
    duplicate = (ids.duplicated() & (ids != "")) | texts.duplicated()
    if duplicate.any():
        logger.info("Dropped %d duplicate records across the synthetic datasets", int(duplicate.sum()))
    return frame[~duplicate]


def load_synthetic(options: SyntheticOptions, stoplist: set[str] | None = None) -> pd.DataFrame:
    """The synthetic dataset(s) in the internal document layout (DOCUMENT_COLUMNS).

    `group` is the record's topic: records about the same topic always land on the same side of a split, also
    across datasets. `subjects` holds the subject labels, `labels` all metadata classifications, `fulltext` the
    Markdown-free full text. `questions` are always loaded (the evaluation uses those of held-out records), and so
    are `search_queries` and `entities` (also used by the evaluation); the `use_*` options decide what training
    uses.
    """
    frames = [_read_dataset(options, dataset) for dataset in options.dataset_names]
    frame = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    if options.deduplicate and len(frames) > 1:
        frame = _deduplicate(frame).reset_index(drop=True)
    if options.max_documents is not None and len(frame) > options.max_documents:
        frame = frame.sample(options.max_documents, random_state=0).sort_index()
    stoplist = load_stoplist() if stoplist is None else stoplist

    def column(name: str, default="") -> pd.Series:
        return frame[name] if name in frame else pd.Series([default] * len(frame), index=frame.index)

    topic = column("topic").fillna("").astype(str).str.strip()
    topic_uri = column("topic_uri").fillna("").astype(str)
    ids = column("id").fillna("").astype(str)
    subjects = [[str(item) for item in _as_list(value)] for value in column("subject", None)]
    label_columns = [name for name, _ in METADATA_FIELDS if name in frame]
    records = frame[label_columns].to_dict("records") if label_columns else [{} for _ in range(len(frame))]
    labels = [_labels(record) for record in records]
    qa = [_qa_pairs(pairs, doc_id, options.max_questions_per_doc) for pairs, doc_id in zip(column("qa_pairs", None), ids)]
    entities = [
        _entities(items, options.include_fictional_entities, options.max_entities_per_doc)
        for items in column("entities", None)
    ]
    documents = pd.DataFrame(
        {
            "id": ids,
            "title": column("title").fillna("").astype(str).str.strip(),
            "description": column("description").fillna("").astype(str).str.strip(),
            "keywords": [clean_keyword_list(_as_list(value), stoplist) for value in column("keywords", None)],
            "language": column("language", "de").fillna("de").astype(str),
            "subjects": subjects,
            "fulltext": [strip_markdown(str(text or "")) if options.use_fulltext else "" for text in column("fulltext")],
            "questions": [_qa_field(pairs, "question") for pairs in qa],  # always kept for the evaluation
            "answers": [_qa_field(pairs, "answer") if options.use_answers else [] for pairs in qa],
            "search_queries": [_questions_of(items) for items in column("search_queries", None)],
            "objectives": [_objectives(items) if options.use_learning_objectives else [] for items in column("learning_objectives", None)],
            "entities": [names for names, _ in entities],
            "entity_forms": [forms for _, forms in entities],
            "metadata": [metadata_text(item) if options.use_metadata else "" for item in labels],
            "labels": labels,
            "group": [uri or name for uri, name in zip(topic_uri, topic)],
            "source": "synthetic",
        }
    )
    documents = documents[documents["title"] != ""]
    return documents[DOCUMENT_COLUMNS].reset_index(drop=True)


def with_document_columns(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Add the optional DOCUMENT_COLUMNS (empty) to prepared export rows."""
    df = df.copy()
    for name in ("fulltext", "metadata", "group"):
        if name not in df:
            df[name] = ""
    for name in LIST_COLUMNS:
        if name not in df:
            df[name] = [[] for _ in range(len(df))]
    if "labels" not in df:
        df["labels"] = [{} for _ in range(len(df))]
    df["source"] = source
    return df[DOCUMENT_COLUMNS]


# --- Wikipedia ---------------------------------------------------------------------------------------------------


def load_wikipedia(options: WikipediaOptions, seed: int = 42) -> pd.DataFrame:
    """Sampled Wikipedia articles as rows (title, text); with field "text" one row per chunk of the lead.

    :raises FileNotFoundError: if the dataset has no parquet files.
    """
    files = parquet_files(options.dataset, ("train",), options.revision)
    logger.info("Reading Wikipedia leads: %s", ", ".join(path.name for path in files))
    frame = pd.concat([pd.read_parquet(path, columns=["title", options.field]) for path in files], ignore_index=True)
    frame = frame.rename(columns={options.field: "text"})
    frame["title"] = frame["title"].fillna("").astype(str).str.strip()
    frame["text"] = frame["text"].fillna("").astype(str).str.strip()
    frame = frame[(frame["title"] != "") & (frame["text"].str.len() >= options.min_chars)]
    if options.max_articles is not None and len(frame) > options.max_articles:
        frame = frame.sample(options.max_articles, random_state=seed).sort_index()
    if options.field == "text":
        rows = [(title, chunk) for title, text in zip(frame["title"], frame["text"]) for chunk in chunk_text(text, options.chunk_chars)]
        frame = pd.DataFrame(rows, columns=["title", "text"])
    return frame.reset_index(drop=True)


# --- keyword lists -----------------------------------------------------------------------------------------------


def read_keyword_file(path: Path) -> list[tuple[str, int]]:
    """(keyword, count) per line of a keyword file; lines are `term` or `term<TAB>count`, '#' starts a comment."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        term, _, count = line.partition("\t")
        term = term.strip()
        if term:
            entries.append((term, int(count) if count.strip().isdigit() else 1))
    return entries


def load_keyword_lists(options: KeywordListOptions, stoplist: set[str] | None = None) -> list[str]:
    """All terms of the configured keyword files, cleaned and deduplicated case-insensitively (first spelling
    wins), most frequent first.

    :raises FileNotFoundError: if a configured file is missing.
    """
    stoplist = load_stoplist() if stoplist is None else stoplist
    counts: Counter[str] = Counter()
    spelling: dict[str, str] = {}
    for name in options.files:
        path = Path(name)
        if not path.is_file():
            raise FileNotFoundError(f"Keyword list not found: {name}")
        for term, count in read_keyword_file(path):
            cleaned = clean_keyword_list([term], stoplist)
            if not cleaned:
                continue
            key = cleaned[0].lower()
            spelling.setdefault(key, cleaned[0])
            counts[key] += count
    keys = [key for key, count in counts.most_common() if count >= options.min_count]
    if options.max_keywords is not None:
        keys = keys[: options.max_keywords]
    return [spelling[key] for key in keys]


def keyword_document_frequencies(keyword_lists: Iterable[Sequence[str]]) -> Counter[str]:
    """Number of documents per keyword, grouped case-insensitively under the most frequent spelling."""
    docs: Counter[str] = Counter()
    spellings: dict[str, Counter[str]] = {}
    for keywords in keyword_lists:
        for keyword in {keyword.lower(): keyword for keyword in keywords}.values():
            docs[keyword.lower()] += 1
            spellings.setdefault(keyword.lower(), Counter())[keyword] += 1
    return Counter({spellings[key].most_common(1)[0][0]: count for key, count in docs.items()})


def write_keyword_list(path: Path, frequencies: Counter[str], min_docs: int, with_counts: bool = False) -> int:
    """Write the keywords used by at least `min_docs` documents, most frequent first. Returns the number written.

    Without `with_counts` the file holds only the terms, which says nothing about the size of the source data.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = [(term, count) for term, count in frequencies.most_common() if count >= min_docs]
    kept.sort(key=lambda item: (-item[1], item[0].lower()))
    lines = [f"{term}\t{count}" if with_counts else term for term, count in kept]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(kept)


# --- keyword -> document pairs -----------------------------------------------------------------------------------

_TOKEN = re.compile(r"[^\W_]+(?:-[^\W_]+)*")
_MAX_KEYWORD_WORDS = 4  # longer keywords are rare and would multiply the n-grams per text


def _ngrams(words: list[str], max_n: int) -> set[str]:
    grams = set()
    for n in range(1, max_n + 1):
        grams.update(" ".join(words[i : i + n]) for i in range(len(words) - n + 1))
    return grams


def keyword_mentions(keywords: Sequence[str], texts: Sequence[str], max_docs: int, seed: int = 0) -> dict[str, list[int]]:
    """For each keyword, up to `max_docs` indices of texts that mention it as whole words (case-insensitive).

    Matching runs over word n-grams of the texts against a set of keywords, so it scales to large keyword lists.
    Among more than `max_docs` mentioning texts the earliest are taken in a seeded shuffle of the text order.
    """
    import random

    wanted: dict[str, str] = {}
    for keyword in keywords:
        normalized = " ".join(_TOKEN.findall(keyword.lower()))
        if normalized:
            wanted.setdefault(normalized, keyword)
    if not wanted:
        return {}
    max_n = min(max(len(key.split(" ")) for key in wanted), _MAX_KEYWORD_WORDS)
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    found: dict[str, list[int]] = {}
    for index in order:
        words = _TOKEN.findall(texts[index].lower())
        for gram in wanted.keys() & _ngrams(words, max_n):
            hits = found.setdefault(wanted[gram], [])
            if len(hits) < max_docs:
                hits.append(index)
    return found
