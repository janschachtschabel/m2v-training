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
        parts.append("a list of German education keywords (terms only, no documents)")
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
        fields.append("metadata labels (subject, topic, target group, level, content type, educational context)")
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


def _credits(config: RunConfig) -> str:
    """Credits for the software, the teacher and the comparison models."""
    teacher = _public_name(config.teacher.model_name)
    lines = [
        "- [Model2Vec](https://github.com/MinishLab/model2vec) by MinishLab (MIT): distillation, tokenlearn and "
        "contrastive training of static embeddings",
        f"- Teacher: [{teacher}](https://huggingface.co/{teacher})" if _is_hub_name(teacher) else f"- Teacher: `{teacher}`",
        "- [simplemma](https://github.com/adbar/simplemma) (MIT): German base forms for the noun/base-form input",
        "- [Sentence Transformers](https://www.sbert.net) (Apache 2.0): teacher and transformer baselines",
    ]
    baselines = [_public_name(name) for name in config.baseline_models]
    if baselines:
        linked = ", ".join(f"[{name}](https://huggingface.co/{name})" if _is_hub_name(name) else f"`{name}`" for name in baselines)
        lines.append(f"- Comparison models: {linked}")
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


def write_model_card(
    model_dir: Path,
    config: RunConfig,
    results: Mapping,
    facts: Mapping[str, object],
    series: Mapping[str, Mapping] | None = None,
) -> Path:
    """Write README.md (replacing model2vec's generic card) plus the run config and the raw evaluation results.

    `facts` are run statistics shown under "Training", e.g. document and vocabulary counts. `series` (name ->
    `model` results by input mode, see `series_results`) adds the other models of the same series to the
    evaluation table.
    """
    model_dir = Path(model_dir)
    results = public_results(results, config.card.show_data_facts)
    teacher = _public_name(config.teacher.model_name)
    facts = facts if config.card.show_data_facts else {}
    fact_lines = "\n".join(f"- {key}: {value}" for key, value in facts.items())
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
    attribution = attribution_section(config)
    if attribution:
        card += "\n" + attribution
    card += "\n" + _settings_section(config) + "\n" + _credits(config)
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
