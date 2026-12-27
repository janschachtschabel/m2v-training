"""Model card for a finished model, in the Hugging Face Hub format (YAML front matter + Markdown)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from m2vtrain.config import RunConfig
from m2vtrain.sources import SYNTHETIC_DATASET, WIKIPEDIA_DATASET

MODEL_ID_PLACEHOLDER = "<user>/<model>"
_HUB_NAME = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+")
# Metrics shown in the card's tables, in this order; eval.json keeps everything.
CARD_METRICS = (
    "keyword_ndcg@10",
    "keyword_recall@10",
    "keyword_lower_ndcg@10",
    "title_mrr@10",
    "title_recall@10",
    "question_mrr@10",
    "search_mrr@10",
    "entity_ndcg@10",
    "subject_macro_f1",
)
# Public synthetic datasets of the same family (same schema, CC BY 4.0) with the titles their cards use.
SYNTHETIC_FAMILY = "JanSchachtschabel/synthetic-german-educational-materials-"
SYNTHETIC_TITLES = {
    SYNTHETIC_DATASET: "Synthetic German Educational Materials (50k)",
    SYNTHETIC_FAMILY + "school-180k": "Synthetic German Educational Materials: School (180k)",
    SYNTHETIC_FAMILY + "university-100k": "Synthetic German Educational Materials: Higher Education (100k)",
    SYNTHETIC_FAMILY + "vocational-50k": "Synthetic German Educational Materials: Vocational (50k)",
    SYNTHETIC_FAMILY + "adult-education-19k": "Synthetic German Educational Materials: Adult Education (19k)",
    SYNTHETIC_FAMILY + "early-childhood-5k": "Synthetic German Educational Materials: Early Childhood (5k)",
}
PRIVATE_FILE = "<local file>"


def _is_hub_name(name: str) -> bool:
    """'org/model' names can be linked as base_model; local paths (also Windows ones) cannot."""
    return bool(_HUB_NAME.fullmatch(name)) and not Path(name).exists()


def _public_name(name: str) -> str:
    """Hub names as they are, local paths reduced to their last part (no local paths in published files)."""
    return name if _is_hub_name(name) else Path(name.replace("\\", "/")).name


def public_config(config: RunConfig) -> dict:
    """The run config without local paths or names of local data files, for publishing next to the model."""
    raw = config.to_dict()
    for key in ("runs_dir", "models_dir", "cache_dir"):
        raw.pop(key)
    raw["data_files"] = [PRIVATE_FILE for _ in config.data_files]
    raw["keyword_lists"]["files"] = [PRIVATE_FILE for _ in config.keyword_lists.files]
    if not _is_hub_name(config.synthetic.dataset):
        raw["synthetic"]["dataset"] = _public_name(config.synthetic.dataset)
    raw["synthetic"]["datasets"] = [_public_name(name) for name in config.synthetic.datasets]
    raw["wikipedia"]["dataset"] = _public_name(config.wikipedia.dataset)
    raw["baseline_models"] = [_public_name(name) for name in config.baseline_models]
    raw["teacher"]["model_name"] = _public_name(config.teacher.model_name)
    if config.data.stoplist_path is not None:
        raw["data"]["stoplist_path"] = _public_name(str(config.data.stoplist_path))
    return raw


def public_results(results: Mapping, show_data_facts: bool = False) -> dict:
    """Results for publishing: baseline names without local paths; without `show_data_facts` no document counts."""
    public = {**results, "baselines": {_public_name(name): by_mode for name, by_mode in results.get("baselines", {}).items()}}
    if "cv" in public:
        cv = public["cv"]
        public["cv"] = {
            **cv,
            "std": {**cv["std"], "baselines": {_public_name(n): v for n, v in cv["std"].get("baselines", {}).items()}},
            "values": {**cv["values"], "baselines": {_public_name(n): v for n, v in cv["values"].get("baselines", {}).items()}},
        }
    if not show_data_facts:
        public.pop("facts", None)
        if "test_split" in public:
            public["test_split"] = {"fingerprint": public["test_split"].get("fingerprint", "")}
    return public


def data_description(config: RunConfig) -> str:
    """The card's text about the training data: only openly licensed sources are named, local exports never."""
    if config.card.data_description:
        return config.card.data_description
    parts = []
    if config.synthetic.enabled:
        public = [name for name in config.synthetic.dataset_names if _is_public_synthetic(name)]
        others = [name for name in config.synthetic.dataset_names if not _is_public_synthetic(name)]
        if public:
            links = ", ".join(f"[{name}](https://huggingface.co/datasets/{name})" for name in public)
            noun = "dataset" if len(public) == 1 else "datasets"
            parts.append(f"the synthetic {noun} {links} (CC BY 4.0; LLM-written German education texts)")
        for name in others:
            parts.append(f"the synthetic dataset `{_public_name(name)}`")
    if config.wikipedia.enabled:
        if config.wikipedia.dataset == WIKIPEDIA_DATASET:
            parts.append(
                f"lead sections of German Wikipedia articles from [{WIKIPEDIA_DATASET}]"
                f"(https://huggingface.co/datasets/{WIKIPEDIA_DATASET}) (CC BY-SA 4.0)"
            )
        else:
            parts.append("lead sections of German Wikipedia articles (CC BY-SA 4.0)")
    if config.keyword_lists.files:
        parts.append("a keyword list (single terms, no texts from its source)")
    if config.data_files:
        parts.append("further German educational texts")
    if not parts:
        return ""
    return "Training data: " + "; ".join(parts) + "."


# Attribution the dataset card ("Sources and licenses") asks to pass on for its metadata and topics.
SYNTHETIC_SOURCE_ATTRIBUTIONS = (
    "OpenEduHub metadata vocabularies (CC0 1.0), including the higher-education subject classification "
    "(Quelle: Statistisches Bundesamt (Destatis)) and KldB 2010 (Quelle: Statistik der Bundesagentur für Arbeit)",
    "Gemeinsame Normdatei (GND) via lobid-gnd, hbz union catalogue via lobid-resources (CC0 1.0)",
    "OpenAlex topics (CC0 1.0)",
    "ESCO classification (Quelle: ESCO, Europäische Kommission; reuse under Commission Decision 2011/833/EU)",
    "Volkshochschul-Statistik, DIE: Echarti, Huntemann, Lux, Reichart (2022), DOI 10.3278/70681 (CC BY 4.0)",
)
# Further sources named by the sector datasets' cards.
SECTOR_SOURCE_ATTRIBUTIONS = (
    "Regensburger Verbundklassifikation (RVK) (CC0 1.0)",
    "DigComp 3.0, European Commission, Joint Research Centre (CC BY 4.0)",
    "Topics abstracted from WirLernenOnline (topics only, no contents)",
)


def _is_public_synthetic(name: str) -> bool:
    return name == SYNTHETIC_DATASET or (name.startswith(SYNTHETIC_FAMILY) and _is_hub_name(name))


FACT_LABELS = {
    "synthetic_documents": "synthetic dataset records",
    "export_documents": "export documents",
    "keyword_list_terms": "keyword-list terms",
    "train_documents": "training documents",
    "test_documents": "held-out test documents",
    "documents": "documents",
    "folds": "folds",
    "added_vocabulary": "added vocabulary entries",
    "tokens": "tokens in the final vocabulary",
    "tokenlearn_texts": "tokenlearn examples",
    "pairs": "training pairs",
}


def _count(value: int | None, fallback: str = "all") -> str:
    return fallback if value is None else f"{value:,}"


def _join(items: Sequence[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def training_data_section(config: RunConfig) -> str:
    """The card's "Training data" section: which parts of the data went into which training step."""
    synthetic, keywords, vocab = config.synthetic, config.keyword_lists, config.vocab
    use_tokenlearn, use_pairs = config.tokenlearn.enabled, config.pairs.enabled
    dash = "–"
    rows = [
        (
            "Titles and descriptions",
            "words",
            'one text per document: "title. description. keywords"' if use_tokenlearn else dash,
            "title -> description" if use_pairs else dash,
        ),
        (
            "Keywords of the documents",
            f"keywords used by at least {vocab.keyword_min_docs} documents" if vocab.include_keywords else dash,
            "inside the document text" if use_tokenlearn else dash,
            "keyword -> its document (title and description, without keywords)" if use_pairs else dash,
        ),
    ]
    if synthetic.enabled and synthetic.use_fulltext:
        rows.append((
            "Full texts",
            "words",
            f"Markdown removed, split into chunks of up to {synthetic.fulltext_chunk_chars:,} characters"
            if use_tokenlearn else dash,
            "searched for keyword-list terms" if use_pairs and keywords.files and keywords.pairs else dash,
        ))
    if synthetic.enabled and synthetic.use_metadata:
        rows.append((
            "Metadata labels",
            "words",
            "one text per document from its metadata classifications (subject, topic, education sector, target "
            "group, level, content type, educational context and the sector-specific fields)"
            if use_tokenlearn else dash,
            "metadata text -> its document" if use_pairs and synthetic.metadata_pairs else dash,
        ))
    if synthetic.enabled and synthetic.use_questions:
        limit = synthetic.max_questions_per_doc
        rows.append((
            f"Questions ({'all' if limit is None else f'up to {limit}'} per document)",
            dash,
            "one text per question" if use_tokenlearn else dash,
            "question -> its document (title and description)" if use_pairs else dash,
        ))
    if synthetic.enabled and synthetic.use_answers:
        rows.append((
            "Answers",
            dash,
            "one text per answer" if use_tokenlearn else dash,
            "question -> its answer" if use_pairs else dash,
        ))
    if synthetic.enabled and synthetic.use_search_queries:
        rows.append((
            "Search queries",
            "words",
            "one text per query" if use_tokenlearn else dash,
            "query -> its document (title and description)" if use_pairs else dash,
        ))
    if synthetic.enabled and synthetic.use_learning_objectives:
        rows.append((
            "Learning objectives",
            "words",
            "one text per objective" if use_tokenlearn else dash,
            "objective -> its document (title and description)" if use_pairs else dash,
        ))
    if synthetic.enabled and synthetic.use_entities:
        limit = synthetic.max_entities_per_doc
        rows.append((
            "Named entities and key terms"
            + ("" if synthetic.include_fictional_entities else ", without fictional ones")
            + (f" (up to {limit} per document)" if limit is not None else ""),
            f"names used by at least {vocab.keyword_min_docs} documents" if vocab.include_entities and vocab.include_keywords else dash,
            f"names used by at least {synthetic.entity_min_docs} documents, with their spellings in the texts"
            if use_tokenlearn else dash,
            "name -> its document (title and description)" if use_pairs else dash,
        ))
    if keywords.files:
        spellings = ["as written"] + (["lowercase"] if keywords.lowercase_inputs else []) + (
            ["as noun base forms"] if keywords.lemma_inputs else []
        )
        rows.append((
            "Keyword list",
            "every term" if keywords.add_to_vocabulary else dash,
            f"every term, {', '.join(spellings)}" if use_tokenlearn and keywords.tokenlearn else dash,
            f"term -> up to {keywords.max_docs_per_keyword} documents that mention it"
            if use_pairs and keywords.pairs else dash,
        ))
    wikipedia = config.wikipedia
    if wikipedia.enabled:
        part = "lead section" if wikipedia.field == "excerpt" else f"article text in chunks of up to {wikipedia.chunk_chars:,} characters"
        articles = "all" if wikipedia.max_articles is None else _count(wikipedia.max_articles)
        rows.append((
            f"German Wikipedia ({articles} articles)",
            "words" if wikipedia.add_to_vocabulary else dash,
            f"one text per {part}" if use_tokenlearn and wikipedia.tokenlearn else dash,
            "title -> its text" if use_pairs and wikipedia.pairs else dash,
        ))
    table = "\n".join(
        ["| Data | Vocabulary | Tokenlearn (teacher embeddings as targets) | Pair fine-tuning |", "|---|---|---|---|"]
        + [f"| {' | '.join(row)} |" for row in rows]
    )

    forms = ["base forms" if vocab.add_lemmas else "", "lowercase variants" if vocab.add_lowercase_variants else ""]
    notes = [
        f"- **Split:** {config.test_fraction:.0%} of the documents were held out for the evaluation; their texts "
        "were used in no training step. Records of one topic and near-duplicate titles or descriptions are always "
        "on the same side."
        if not config.cross_validation.folds else
        f"- **Split:** {config.cross_validation.folds}-fold cross-validation; records of one topic and near-duplicates "
        "always share a fold.",
        f"- **Vocabulary:** words that occur at least {vocab.min_word_count} times"
        + (f", plus their {' and '.join(form for form in forms if form)}" if any(forms) else "")
        + f"; at most {_count(vocab.max_vocab_size)} entries are added to the teacher's tokenizer.",
    ]
    if use_tokenlearn:
        extras = (
            (["the keyword-list terms"] if keywords.files and keywords.tokenlearn else [])
            + (["the entity names"] if synthetic.enabled and synthetic.use_entities else [])
            + (["the Wikipedia texts"] if wikipedia.enabled and wikipedia.tokenlearn else [])
        )
        notes.append(
            f"- **Tokenlearn:** {_count(config.tokenlearn.max_texts)} document texts (randomly sampled from the "
            "texts above)" + (f" plus {_join(extras)}" if extras else "")
            + ". The targets are the teacher's embeddings of the original texts; " + (
                f"{config.lemma_share:.0%} of the inputs were reduced to noun base forms, so the model works on "
                "both spellings." if config.input_mode == "mixed" else f"inputs: {_input_mode_note(config)}."
            )
        )
    if use_pairs:
        notes.append(
            f"- **Pair fine-tuning:** {_count(config.pairs.max_pairs)} pairs, randomly sampled from all pairs above, "
            "contrastive with in-batch negatives."
        )
    if synthetic.enabled and all(_is_public_synthetic(name) for name in synthetic.dataset_names):
        unused = (
            ([] if synthetic.use_metadata else ["the metadata classifications"])
            + ([] if synthetic.use_fulltext else ["the full texts"])
            + ([] if synthetic.use_questions else ["the questions"])
            + ([] if synthetic.use_answers else ["the answers"])
            + ([] if synthetic.use_search_queries else ["the search queries"])
            + ([] if synthetic.use_learning_objectives else ["the learning objectives"])
            + (["the entities"] if not synthetic.use_entities else [] if synthetic.include_fictional_entities else ["fictional entities"])
            + [
                "the URIs of the classifications (the topic URI only groups the split)",
                "working time",
                "the special-needs and plain-language flags",
                "the question types",
                "operators and levels of the learning objectives",
                "entity types and positions",
                "the other DigComp fields and RVK notations",
                "the generator, earlier-version and correction fields",
            ]
        )
        notes.append(f"- **Not used:** {_join(unused)}.")
    return "## Training data\n\nHow each part of the data was used:\n\n" + table + "\n\n" + "\n".join(notes) + "\n"


def _fact_lines(facts: Mapping[str, object]) -> str:
    return "\n".join(
        f"- {FACT_LABELS.get(key, key)}: {f'{value:,}' if isinstance(value, int) else value}" for key, value in facts.items()
    )


def _synthetic_fields(config: RunConfig) -> list[str]:
    synthetic = config.synthetic
    fields = ["titles", "descriptions", "keywords"]
    if synthetic.use_fulltext:
        fields.append("full texts")
    if synthetic.use_questions:
        fields.append("questions")
    if synthetic.use_answers:
        fields.append("answers")
    if synthetic.use_search_queries:
        fields.append("search queries")
    if synthetic.use_learning_objectives:
        fields.append("learning objectives")
    if synthetic.use_entities:
        fields.append("named entities and key terms")
    if synthetic.use_metadata:
        from m2vtrain.sources import METADATA_FIELDS

        names = ", ".join(name.replace("_", " ") for name, _ in METADATA_FIELDS)
        fields.append(f"metadata labels ({names})")
    return fields


def _wikipedia_attribution(config: RunConfig) -> str:
    if not config.wikipedia.enabled:
        return ""
    source = (
        f"[{WIKIPEDIA_DATASET}](https://huggingface.co/datasets/{WIKIPEDIA_DATASET})"
        if config.wikipedia.dataset == WIKIPEDIA_DATASET
        else "a copy of German Wikipedia"
    )
    return f"""
Further training texts: lead sections of articles of the German Wikipedia (https://de.wikipedia.org; authors
listed in each article's version history), taken from {source}, licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes: a sample of the leads was shortened,
split into chunks, partly reduced to noun base forms and embedded with the teacher model; titles were paired with
their leads. The model holds token vectors learned from this data, not the texts themselves.
"""


def attribution_section(config: RunConfig) -> str:
    """The card's "Training data and attribution" section for the public synthetic datasets (CC BY 4.0) and
    Wikipedia (CC BY-SA 4.0), else ''."""
    public = [name for name in config.synthetic.dataset_names if _is_public_synthetic(name)] if config.synthetic.enabled else []
    wikipedia = _wikipedia_attribution(config)
    if not public:
        return f"## Training data and attribution\n{wikipedia}" if wikipedia else ""
    owner = public[0].split("/")[0]
    titles = ", ".join(
        f"[{SYNTHETIC_TITLES.get(name, name.split('/')[1])}](https://huggingface.co/datasets/{name})" for name in public
    )
    attributions = SYNTHETIC_SOURCE_ATTRIBUTIONS
    if any(name != SYNTHETIC_DATASET for name in public):
        attributions += SECTOR_SOURCE_ATTRIBUTIONS
    sources = "\n".join(f"- {source}" for source in attributions)
    return f"""## Training data and attribution

This model was trained on {titles}
by [{owner}](https://huggingface.co/{owner}), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used fields: {", ".join(_synthetic_fields(config))}.

Changes: the texts were cleaned of Markdown, split into chunks, partly reduced to noun base forms and embedded with
the teacher model; words and keywords of the texts were added to the vocabulary. The model holds token vectors
learned from this data, not the texts themselves.

The datasets' metadata and topics come from these sources, whose attribution is passed on here:

{sources}
{wikipedia}"""


def _front_matter(config: RunConfig) -> str:
    from huggingface_hub import ModelCardData

    datasets = [name for name in config.synthetic.dataset_names if _is_hub_name(name)] if config.synthetic.enabled else []
    if config.wikipedia.enabled and _is_hub_name(config.wikipedia.dataset):
        datasets.append(config.wikipedia.dataset)
    datasets = datasets or None
    data = ModelCardData(
        library_name="model2vec",
        license=config.license,
        language=list(config.data.languages),
        datasets=datasets,
        base_model=config.teacher.model_name if _is_hub_name(config.teacher.model_name) else None,
        tags=["embeddings", "static-embeddings", "sentence-transformers", "model2vec", "education"],
        pipeline_tag="sentence-similarity",
    )
    return f"---\n{data.to_yaml()}\n---"


def _format(value, std=None) -> str:
    if isinstance(value, float):
        return f"{value:.3f} ± {std:.3f}" if isinstance(std, float) else f"{value:.3f}"
    return "–" if value is None else str(value)


def metrics_table(results: Mapping, series: Mapping[str, Mapping] | None = None) -> str:
    """One row per (encoder, input mode); columns are the CARD_METRICS the results have. Cross-validated results
    show mean ± standard deviation over the folds. `series` adds the models of the same series (name -> their
    `model` results by input mode) right after this model."""
    std = results.get("cv", {}).get("std", {})
    rows = [("this model", mode, metrics, std.get("model", {}).get(mode, {})) for mode, metrics in results.get("model", {}).items()]
    for name, by_mode in (series or {}).items():
        rows += [(name, mode, metrics, {}) for mode, metrics in by_mode.items()]
    for name, by_mode in results.get("baselines", {}).items():
        rows += [(name, mode, metrics, std.get("baselines", {}).get(name, {}).get(mode, {})) for mode, metrics in by_mode.items()]
    probes = sorted(
        {metric for _, _, metrics, _ in rows for metric in metrics if metric.endswith("_macro_f1")} - set(CARD_METRICS)
    )
    present = [metric for metric in (*CARD_METRICS, *probes) if any(metric in metrics for _, _, metrics, _ in rows)]
    present = present or list(CARD_METRICS)
    header = "| Model | Input | " + " | ".join(present) + " |"
    separator = "|---|---|" + "---|" * len(present)
    body = [
        f"| {name} | {mode} | " + " | ".join(_format(metrics.get(metric), stds.get(metric)) for metric in present) + " |"
        for name, mode, metrics, stds in rows
    ]
    return "\n".join([header, separator, *body])


def _usage_section(config: RunConfig) -> str:
    """What the model is for, how to use it, and its limits."""
    return f"""## What it is for

A small, fast embedding model for German texts about learning and teaching: material titles and descriptions,
keywords, learner and teacher search queries, curricula topics. It runs on a plain CPU (no GPU, no transformer at
inference), so it suits search boxes, catalogues and batch jobs over large collections.

- **Semantic search** over educational resources (OER portals, library and course catalogues): queries such as
  "Bruchrechnung Klasse 6 Arbeitsblatt" or a question find matching materials even without exact word overlap
- **Keyword and tag search**: a single subject term or keyword finds the materials about it
- **Similar materials / recommendations**: nearest neighbours of a resource
- **Duplicate detection, clustering, topic maps** of collections
- **Features for classification**, e.g. subject, education sector or content type with a linear classifier
- **First-stage retrieval** for RAG or a reranker, where a transformer would be too slow or too expensive

## Usage

```python
import numpy as np
from model2vec import StaticModel

model = StaticModel.from_pretrained("{MODEL_ID_PLACEHOLDER}")
docs = ["Arbeitsblatt: Brüche kürzen und erweitern", "Experiment zur Photosynthese mit Wasserpflanzen", "Bewerbungstraining für Azubis"]
doc_vectors = model.encode(docs)
query_vector = model.encode(["Bruchrechnung 6. Klasse"])[0]

# cosine similarity, best match first
scores = doc_vectors @ query_vector / (np.linalg.norm(doc_vectors, axis=1) * np.linalg.norm(query_vector))
print([docs[i] for i in scores.argsort()[::-1]])
```

No prefixes are needed: queries and documents are embedded the same way. Short texts work best (titles,
descriptions, queries, passages up to a few hundred words); split long documents into passages.

**Limits.** A static model looks words up instead of reading them in context: it does not see word order,
negation or sentence structure and is below its transformer teacher on hard semantic matching (see the
benchmarks). It was trained for German; other languages work only as far as the teacher's vocabulary carries
them. Most training texts are synthetic, so check results on your own data before relying on them."""


def _vocabulary_note(config: RunConfig) -> str:
    vocab = config.vocab
    forms = ["inflected forms"]
    if vocab.add_lemmas:
        forms.append("base forms")
    if vocab.add_lowercase_variants:
        forms.append("lowercase variants")
    sources = "corpus words and keywords" if vocab.include_keywords else "corpus words"
    note = f"The added vocabulary holds {', '.join(forms)} of {sources}."
    if vocab.add_lemmas:
        note += ' The model can be used on raw text and on noun/base-form input (e.g. "Brüche kürzen" -> "Bruch").'
    return note


def _input_mode_note(config: RunConfig) -> str:
    if config.input_mode == "mixed":
        return f"mixed (share of noun/base-form texts: {config.lemma_share})"
    return {"raw": "raw text", "lemma": "noun base forms"}[config.input_mode]


def series_results(results: Mapping, siblings: Sequence[tuple[str, Mapping]]) -> dict[str, Mapping]:
    """The `model` results of sibling runs (name, eval results) evaluated on the same test split as `results`.

    :raises ValueError: if a sibling was evaluated on another test split (its numbers would not be comparable).
    """
    fingerprint = results.get("test_split", {}).get("fingerprint")
    series = {}
    for name, other in siblings:
        if other.get("test_split", {}).get("fingerprint") != fingerprint:
            raise ValueError(f"{name} was evaluated on another test split; its results are not comparable.")
        series[name] = other.get("model", {})
    return series


def _author_line(config: RunConfig) -> str:
    author = config.card.author.strip()
    if not author:
        return ""
    year = f" ({config.card.year})" if config.card.year else ""
    return f"\nCreated by **{author}**{year}.\n"


def _citation(config: RunConfig) -> str:
    """A BibTeX entry for the model, when the card names an author."""
    author = config.card.author.strip()
    if not author:
        return ""
    year = config.card.year
    key = re.sub(r"[^a-z0-9]+", "", author.split()[-1].lower()) + (str(year) if year else "") + re.sub(r"[^a-z0-9]+", "", config.name.lower())
    lines = [f"@misc{{{key},", f"  author = {{{author}}},", f"  title = {{{config.name}: a Model2Vec static embedding model for German education content}},"]
    if year:
        lines.append(f"  year = {{{year}}},")
    lines += [f"  url = {{https://huggingface.co/{MODEL_ID_PLACEHOLDER}}},", "}"]
    body = "\n".join(lines)
    return f"\n## Citation\n\n```bibtex\n{body}\n```\n"


KNOWN_LICENSES = {
    "Snowflake/snowflake-arctic-embed-l-v2.0": ("Snowflake", "Apache 2.0"),
    "intfloat/multilingual-e5-small": ("Microsoft (Wang et al.)", "MIT"),
    "sentence-transformers/all-MiniLM-L6-v2": ("Sentence Transformers", "Apache 2.0"),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ("Sentence Transformers", "Apache 2.0"),
    "ibm-granite/granite-embedding-97m-multilingual-r2": ("IBM", "Apache 2.0"),
    "minishlab/potion-multilingual-128M": ("MinishLab", "MIT"),
}
TEACHER_BASES = {
    "Snowflake/snowflake-arctic-embed-l-v2.0": "built on [BAAI/bge-m3-retromae](https://huggingface.co/BAAI/bge-m3-retromae) "
    "and [XLM-RoBERTa](https://huggingface.co/FacebookAI/xlm-roberta-large), whose tokenizer this model uses",
}


def _model_credit(name: str) -> str:
    link = f"[{name}](https://huggingface.co/{name})" if _is_hub_name(name) else f"`{name}`"
    known = KNOWN_LICENSES.get(name)
    return f"{link} by {known[0]} ({known[1]})" if known else link


def _credits(config: RunConfig) -> str:
    """Credits for the data, the teacher and its base models, the software and the comparison models."""
    teacher = _public_name(config.teacher.model_name)
    lines = []
    teacher_line = f"- Teacher: {_model_credit(teacher)}"
    if teacher in TEACHER_BASES:
        teacher_line += f", {TEACHER_BASES[teacher]}"
    lines.append(teacher_line)
    if config.synthetic.enabled:
        datasets = [name for name in config.synthetic.dataset_names if _is_hub_name(name)]
        if datasets:
            linked = ", ".join(f"[{SYNTHETIC_TITLES.get(name, name)}](https://huggingface.co/datasets/{name})" for name in datasets)
            lines.append(f"- Training data: {linked} by JanSchachtschabel (CC BY 4.0), with the vocabularies and "
                         "classifications they build on (see *Training data and attribution*)")
    if config.wikipedia.enabled:
        lines.append("- Training data: lead sections of the German Wikipedia, its authors (CC BY-SA 4.0), via "
                     f"[{config.wikipedia.dataset}](https://huggingface.co/datasets/{config.wikipedia.dataset})")
    lines += [
        "- [Model2Vec](https://github.com/MinishLab/model2vec) by MinishLab (MIT): distillation, tokenlearn and "
        "contrastive training of static embeddings",
        "- [simplemma](https://github.com/adbar/simplemma) by Adrien Barbaresi (MIT): German base forms for the "
        "noun/base-form input",
        "- [Sentence Transformers](https://www.sbert.net) (Apache 2.0): teacher and transformer baselines",
        "- [MTEB](https://github.com/embeddings-benchmark/mteb) (Apache 2.0) and the authors of its German task "
        "datasets (licenses in the benchmark table), where the card shows benchmarks",
    ]
    baselines = [_public_name(name) for name in config.baseline_models]
    if baselines:
        lines.append("- Comparison models: " + ", ".join(_model_credit(name) for name in baselines))
    return "## Credits\n\n" + "\n".join(lines) + "\n"


def _settings_section(config: RunConfig) -> str:
    """All training settings (the public run config) as a collapsible JSON block."""
    settings = json.dumps(public_config(config), indent=2, ensure_ascii=False)
    return f"""## Full training settings

The complete run configuration (also in `training_config.json`); reproduce with `python -m m2vtrain run <config>`
from [m2v-training](https://github.com/janschachtschabel/m2v-training).

<details>
<summary>training_config.json</summary>

```json
{settings}
```

</details>
"""


def benchmark_section(model_dir: Path, config: RunConfig, benchmark, series: Sequence[str]) -> str:
    """German MTEB results (chart written to `model_dir`/benchmark_de.png, summary and per-task tables) and, when
    measured, the CPU speed comparison (speed_cpu.png and a table)."""
    model_dir = Path(model_dir)
    (model_dir / "benchmark_results.json").write_text(
        json.dumps(benchmark.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    parts = []
    if benchmark.scores.get(config.name):
        parts.append(_mteb_section(model_dir, config, benchmark, series))
    if benchmark.info.get("speed", {}).get("models", {}).get(config.name):
        parts.append(_speed_section(model_dir, config, benchmark, series))
    return "\n".join(parts)


def _mteb_section(model_dir: Path, config: RunConfig, benchmark, series: Sequence[str]) -> str:
    from m2vtrain.benchmark import BENCHMARK, markdown_tables, panel_chart

    name = config.name
    sizes = {model["label"]: model.get("size_mb") for model in benchmark.models}
    size_line = " · ".join(
        f"{label} {size:,.0f} MB" for label, size in sizes.items() if size is not None and label in benchmark.scores
    )
    panel_chart(
        benchmark, model_dir / "benchmark_de.png", f"German benchmarks (MTEB) · {name}",
        f"Same mteb pipeline for every model, higher is better in every panel. Size: {size_line}" if size_line else
        "Same mteb pipeline for every model, higher is better in every panel.",
        highlight=name, series=series,
    )
    version = benchmark.info.get("mteb_version", "?")
    return f"""## German benchmarks (MTEB)

Standard German tasks, run with [mteb](https://github.com/embeddings-benchmark/mteb) {version}, so the numbers
are comparable with the [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard): the full {BENCHMARK}
benchmark plus WebFAQ (German), MIRACL German with hard negatives and German government services. Comparison
models run through mteb's reference implementations with the prompts their authors documented (e5
`query: ` / `passage: `, arctic `query: `), in the precision those load; this model and the other Model2Vec models run as they
are (no prompts, this one in {config.quantize_to or "float32"}). None of these tasks' data was used in training,
but the Wikipedia leads used in training overlap in domain with GermanQuAD, GermanDPR and MIRACL.

![German MTEB benchmarks](benchmark_de.png)

{markdown_tables(benchmark, highlight=name, series=series)}
"""


def _speed_section(model_dir: Path, config: RunConfig, benchmark, series: Sequence[str]) -> str:
    from m2vtrain.speed import speed_chart, speed_table

    name = config.name
    speed = benchmark.info["speed"]
    options, machine = speed["options"], speed.get("machine", {})
    speed_chart(benchmark, model_dir / "speed_cpu.png", f"CPU speed · {name}", highlight=name, series=series)
    cores = f", {machine['logical_cores']} logical cores" if machine.get("logical_cores") else ""
    return f"""## Speed on the CPU

Static embeddings need no transformer at inference: a text is tokenized and its token vectors are averaged. On
a plain CPU this makes the model many times faster than transformer embedders (numbers below), which matters where many
texts are embedded or many embedding models run side by side without a GPU.

Measured on {machine.get("cpu", "one machine")}{cores}, all models on the same German texts (sentences of the
German STS benchmark, {options["mean_short_chars"]:.0f} characters on average; passages = {options["passage_sentences"]}
sentences each), CPU only, batch size {options["batch_size"]}, {" and ".join(map(str, options["threads"]))} threads.
Transformers run in float32 through Sentence Transformers, Model2Vec models through `model2vec`. Query latency =
one text at a time. Each measurement ran for at most {options["max_seconds"]:.0f} seconds; nothing else ran on
the machine.

![CPU speed](speed_cpu.png)

{speed_table(benchmark, highlight=name, series=series)}
"""


def write_model_card(
    model_dir: Path,
    config: RunConfig,
    results: Mapping,
    facts: Mapping[str, object],
    series: Mapping[str, Mapping] | None = None,
    benchmark=None,
) -> Path:
    """Write README.md (replacing model2vec's generic card) plus the run config and the raw evaluation results.

    `benchmark` (a `m2vtrain.benchmark.BenchmarkResults` with this model under its config name) adds the German
    MTEB section with a panel chart (benchmark_de.png) and benchmark_results.json.

    `facts` are run statistics shown under "Training", e.g. document and vocabulary counts. `series` (name ->
    `model` results by input mode, see `series_results`) adds the other models of the same series to the
    evaluation table.
    """
    model_dir = Path(model_dir)
    results = public_results(results, config.card.show_data_facts)
    teacher = _public_name(config.teacher.model_name)
    facts = facts if config.card.show_data_facts else {}
    fact_lines = _fact_lines(facts)
    cv = results.get("cv")
    if cv:
        evaluation_note = (
            f"{cv['folds']}-fold cross-validation: {cv['folds']} models were trained with the same recipe, each "
            "evaluated on the fold it did not see (records of one topic and near-duplicates always share a fold). "
            "Values are mean ± standard deviation over the folds. The published model was then trained on all data."
        )
    else:
        evaluation_note = "Held-out test split, documents kept apart from training by title and description."
    card = f"""{_front_matter(config)}

# {config.name}

A [Model2Vec](https://github.com/MinishLab/model2vec) static embedding model for German education content,
distilled from `{teacher}` and fine-tuned on German education texts.
{_author_line(config)}
{data_description(config)}

{_usage_section(config)}

{_vocabulary_note(config)}

{training_data_section(config)}
## Training

- Teacher: `{teacher}`
- Dimensions: {config.pca_dims}, quantization: {config.quantize_to}
- Training input mode: {_input_mode_note(config)}
- Tokenlearn: {"yes" if config.tokenlearn.enabled else "no"}, pair fine-tuning: {"yes" if config.pairs.enabled else "no"}
{fact_lines}

## Evaluation

{evaluation_note} "raw" feeds texts unchanged, "lemma" reduces queries and documents to noun base forms first.

{metrics_table(results, series)}

- keyword_*: each keyword is a query, relevant are the documents tagged with it (documents without keywords)
- title_*: find a document's description from its title
- question_*: find a document from a question about it (where the data has questions)
- search_*: find a document from one of its short search queries (where the data has them)
- entity_*: each named entity or key term is a query, relevant are the documents that name it
- subject_macro_f1: logistic-regression probe on the embeddings, single-subject documents; other *_macro_f1:
  the same probe for further metadata classifications (e.g. content type, education sector)
"""
    if series:
        card += "\nRows named after other models (" + ", ".join(f"`{name}`" for name in series) + ") are the other models of the same series, evaluated on the same test split.\n"
    if benchmark is not None:
        card += "\n" + benchmark_section(model_dir, config, benchmark, list(series or ()))
    attribution = attribution_section(config)
    if attribution:
        card += "\n" + attribution
    card += "\n" + _settings_section(config) + "\n" + _credits(config) + _citation(config)
    path = model_dir / "README.md"
    path.write_text(card, encoding="utf-8")
    (model_dir / "training_config.json").write_text(
        json.dumps(public_config(config), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (model_dir / "eval_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def upload_model(model_dir: Path, repo_id: str, private: bool = True, token: str | None = None, api=None) -> str:
    """Upload a finished model directory as it is (model card included) to the Hugging Face Hub.

    model2vec's `push_to_hub` re-saves the model and would replace the card, so the folder is uploaded instead.
    The token defaults to `HF_TOKEN` or a `hf auth login` session. An existing repository keeps its visibility.
    Returns the model's Hub URL.

    :raises FileNotFoundError: if `model_dir` holds no model.safetensors.
    """
    model_dir = Path(model_dir)
    if not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError(f"No model.safetensors in {model_dir}")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    message = f"Upload {model_dir.name}"
    api.upload_folder(
        folder_path=str(model_dir), repo_id=repo_id, repo_type="model", commit_message=message, ignore_patterns=["README.md"]
    )
    readme = model_dir / "README.md"
    if readme.is_file():
        # The repo id goes only into the uploaded card; the stored one keeps its placeholder for later uploads.
        card = readme.read_text(encoding="utf-8").replace(MODEL_ID_PLACEHOLDER, repo_id)
        api.upload_file(
            path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md", repo_id=repo_id, repo_type="model", commit_message=message
        )
    return f"https://huggingface.co/{repo_id}"
