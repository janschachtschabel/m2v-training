"""Model card for a finished model, in the Hugging Face Hub format (YAML front matter + Markdown)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

from m2vtrain.config import RunConfig
from m2vtrain.sources import SYNTHETIC_DATASET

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
    "subject_macro_f1",
)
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
        name = config.synthetic.dataset
        if name == SYNTHETIC_DATASET:
            parts.append(
                f"the synthetic dataset [{name}](https://huggingface.co/datasets/{name}) "
                "(CC BY 4.0; LLM-written German education texts)"
            )
        else:
            parts.append(f"the synthetic dataset `{_public_name(name)}`")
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
            "one text per document from subject, topic, target group, level, content type and educational context"
            if use_tokenlearn else dash,
            dash,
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
        notes.append(
            f"- **Tokenlearn:** {_count(config.tokenlearn.max_texts)} document texts (randomly sampled from the "
            "texts above) plus the keyword-list terms. The targets are the teacher's embeddings of the original "
            "texts; " + (
                f"{config.lemma_share:.0%} of the inputs were reduced to noun base forms, so the model works on "
                "both spellings." if config.input_mode == "mixed" else f"inputs: {_input_mode_note(config)}."
            )
        )
    if use_pairs:
        notes.append(
            f"- **Pair fine-tuning:** {_count(config.pairs.max_pairs)} pairs, randomly sampled from all pairs above, "
            "contrastive with in-batch negatives."
        )
    if synthetic.enabled and synthetic.dataset == SYNTHETIC_DATASET:
        notes.append(
            "- **Not used:** education sector, text type, media form, didactic function, working time and the "
            "question types."
        )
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
    if synthetic.use_metadata:
        fields.append("metadata labels (subject, topic, target group, level, content type, educational context)")
    return fields


def attribution_section(config: RunConfig) -> str:
    """The card's "Training data and attribution" section for the public synthetic dataset (CC BY 4.0), else ''."""
    if not config.synthetic.enabled or config.synthetic.dataset != SYNTHETIC_DATASET:
        return ""
    name = SYNTHETIC_DATASET
    owner = name.split("/")[0]
    sources = "\n".join(f"- {source}" for source in SYNTHETIC_SOURCE_ATTRIBUTIONS)
    return f"""## Training data and attribution

This model was trained on [Synthetic German Educational Materials (50k)](https://huggingface.co/datasets/{name})
by [{owner}](https://huggingface.co/{owner}), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Used fields: {", ".join(_synthetic_fields(config))}.

Changes: the texts were cleaned of Markdown, split into chunks, partly reduced to noun base forms and embedded with
the teacher model; words and keywords of the texts were added to the vocabulary. The model holds token vectors
learned from this data, not the texts themselves.

The dataset's metadata and topics come from these sources, whose attribution is passed on here:

{sources}
"""


def _front_matter(config: RunConfig) -> str:
    from huggingface_hub import ModelCardData

    datasets = [config.synthetic.dataset] if config.synthetic.enabled and _is_hub_name(config.synthetic.dataset) else None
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


def metrics_table(results: Mapping) -> str:
    """One row per (encoder, input mode); columns are the CARD_METRICS the results have. Cross-validated results
    show mean ± standard deviation over the folds."""
    std = results.get("cv", {}).get("std", {})
    rows = [("this model", mode, metrics, std.get("model", {}).get(mode, {})) for mode, metrics in results.get("model", {}).items()]
    for name, by_mode in results.get("baselines", {}).items():
        rows += [(name, mode, metrics, std.get("baselines", {}).get(name, {}).get(mode, {})) for mode, metrics in by_mode.items()]
    present = [metric for metric in CARD_METRICS if any(metric in metrics for _, _, metrics, _ in rows)] or list(CARD_METRICS)
    header = "| Model | Input | " + " | ".join(present) + " |"
    separator = "|---|---|" + "---|" * len(present)
    body = [
        f"| {name} | {mode} | " + " | ".join(_format(metrics.get(metric), stds.get(metric)) for metric in present) + " |"
        for name, mode, metrics, stds in rows
    ]
    return "\n".join([header, separator, *body])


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


def write_model_card(model_dir: Path, config: RunConfig, results: Mapping, facts: Mapping[str, object]) -> Path:
    """Write README.md (replacing model2vec's generic card) plus the run config and the raw evaluation results.

    `facts` are run statistics shown under "Training", e.g. document and vocabulary counts.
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

{data_description(config)}

## Usage

```python
from model2vec import StaticModel

model = StaticModel.from_pretrained("{MODEL_ID_PLACEHOLDER}")
embeddings = model.encode(["Bruchrechnung für die 6. Klasse", "Photosynthese"])
```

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

{metrics_table(results)}

- keyword_*: each keyword is a query, relevant are the documents tagged with it (documents without keywords)
- title_*: find a document's description from its title
- question_*: find a document from a question about it (where the data has questions)
- subject_macro_f1: logistic-regression probe on the embeddings, single-subject documents
"""
    attribution = attribution_section(config)
    if attribution:
        card += "\n" + attribution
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
