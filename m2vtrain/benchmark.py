"""Standard German benchmarks (MTEB) for trained models and comparison models, plus a panel chart for the card.

Runs the leaderboard benchmark MTEB(deu, v1) and a few German tasks outside it (WebFAQ, MIRACL with hard
negatives, German government services) through the `mteb` package, so the scores are comparable with the MTEB
leaderboard. Model2Vec models (local folders or Hub ids) are wrapped directly; every other model goes through
`mteb.get_model`, i.e. its reference implementation with the prompts its authors documented.

Needs the optional dependencies: `pip install -e .[bench]` (mteb, matplotlib).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

BENCHMARK = "MTEB(deu, v1)"
# German tasks outside MTEB(deu, v1), as (task, languages); None keeps the task's own subsets.
EXTRA_TASKS: tuple[tuple[str, tuple[str, ...] | None], ...] = (
    ("WebFAQRetrieval", ("deu",)),
    ("MIRACLRetrievalHardNegatives", ("deu",)),
    ("GermanGovServiceRetrieval", None),
)
# Tasks shown in the chart (closest to search in education resources), with their panel titles.
PANEL_TASKS: tuple[tuple[str, str], ...] = (
    ("GermanQuAD-Retrieval", "GermanQuAD · question → passage"),
    ("GermanDPR", "GermanDPR · open-domain questions"),
    ("MIRACLRetrievalHardNegatives", "MIRACL · German Wikipedia"),
    ("WebFAQRetrieval", "WebFAQ · German web questions"),
    ("GermanGovServiceRetrieval", "GermanGovService · public services"),
    ("MIRACLReranking", "MIRACL · German reranking"),
    ("GermanSTSBenchmark", "GermanSTS · sentence similarity"),
    ("MassiveIntentClassification", "MASSIVE · German intents"),
    ("TenKGnadClusteringS2S", "10kGNAD · news title clustering"),
)
METRIC_NAMES = {
    "ndcg_at_10": "nDCG@10",
    "ndcg_at_5": "nDCG@5",
    "mrr_at_5": "MRR@5",
    "map_at_1000": "MAP",
    "cosine_spearman": "Spearman",
    "accuracy": "accuracy",
    "v_measure": "V-measure",
    "max_ap": "AP",
}


@dataclass
class BenchmarkModel:
    """One model of the comparison: `label` as shown, `name` a Hub id or local folder, `size_mb` as reported."""

    label: str
    name: str
    size_mb: float | None = None
    group: str = "baseline"  # "this" (the card's model), "series" (its siblings) or "baseline"


@dataclass
class BenchmarkResults:
    """Main score per model label and task, the task metadata, and how the run was made."""

    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    tasks: dict[str, dict[str, Any]] = field(default_factory=dict)
    models: list[dict] = field(default_factory=list)
    info: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"scores": self.scores, "tasks": self.tasks, "models": self.models, "info": self.info}

    @classmethod
    def from_json(cls, data: dict) -> "BenchmarkResults":
        return cls(data.get("scores", {}), data.get("tasks", {}), data.get("models", []), data.get("info", {}))


def model_size_mb(name: str) -> float | None:
    """Size of the model weights in MB: the safetensors/bin files of a local folder or a Hub repo (None if
    unknown)."""
    path = Path(name)
    patterns = ("*.safetensors", "pytorch_model*.bin")
    if path.is_dir():
        files = [file for pattern in patterns for file in path.glob(pattern)]
        return round(sum(file.stat().st_size for file in files) / 1e6, 1) if files else None
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(name, files_metadata=True)
        weights = [item.size or 0 for item in info.siblings if "/" not in item.rfilename and item.rfilename.endswith(".safetensors")]
        if not weights:
            weights = [item.size or 0 for item in info.siblings if "/" not in item.rfilename and item.rfilename.endswith(".bin")]
        return round(sum(weights) / 1e6, 1) if weights else None
    except Exception:  # noqa: BLE001 - size is informational only
        return None


def is_model2vec_folder(name: str) -> bool:
    path = Path(name)
    return path.is_dir() and (path / "model.safetensors").is_file() and (path / "tokenizer.json").is_file() and not (
        path / "modules.json"
    ).is_file()


def _static_encoder_class():
    """StaticEncoder, built on mteb's AbsEncoder (imported lazily: mteb is an optional dependency)."""
    from mteb.models.abs_encoder import AbsEncoder

    class StaticEncoder(AbsEncoder):
        """A Model2Vec model for mteb; static models embed queries and documents alike (no prompts), scored by
        cosine similarity."""

        def __init__(self, name: str, label: str):
            from model2vec import StaticModel
            from mteb.models.model_meta import ModelMeta

            self.model = StaticModel.from_pretrained(name)
            self.mteb_model_meta = ModelMeta.create_empty(
                overwrites={"name": f"local/{label}", "revision": "local", "framework": ["NumPy"], "embed_dim": self.model.dim}
            )

        def encode(self, inputs, *, task_metadata=None, hf_split=None, hf_subset=None, prompt_type=None, **kwargs):
            texts = [text for batch in inputs for text in batch["text"]]
            return np.asarray(self.model.encode(texts, show_progress_bar=False), dtype=np.float32)

    return StaticEncoder


def _is_static(name: str) -> bool:
    if is_model2vec_folder(name):
        return True
    from m2vtrain.evaluate import is_model2vec

    try:
        return is_model2vec(name)
    except Exception:  # noqa: BLE001 - unknown names are left to mteb, which reports them
        return False


def load_encoder(model: BenchmarkModel):
    import mteb

    if _is_static(model.name):
        return _static_encoder_class()(model.name, model.label)
    return mteb.get_model(model.name)


def german_tasks(names: Sequence[str] | None = None, extra: bool = True) -> list:
    """The tasks of MTEB(deu, v1) plus EXTRA_TASKS, or only the named ones."""
    import mteb

    tasks = list(mteb.get_benchmark(BENCHMARK).tasks)
    if extra:
        tasks += [mteb.get_task(task, languages=list(languages) if languages else None) for task, languages in EXTRA_TASKS]
    if names:
        wanted = set(names)
        tasks = [task for task in tasks if task.metadata.name in wanted]
        missing = wanted - {task.metadata.name for task in tasks}
        if missing:
            raise ValueError(f"Unknown or non-German tasks: {', '.join(sorted(missing))}")
    return tasks


def _task_info(task) -> dict:
    meta = task.metadata
    return {
        "type": meta.type,
        "main_score": meta.main_score,
        "metric": METRIC_NAMES.get(meta.main_score, meta.main_score),
        "in_benchmark": None,
        "license": str(meta.license) if meta.license else None,
        "reference": getattr(meta, "reference", None),
    }


def run_benchmark(
    models: Sequence[BenchmarkModel],
    output: Path,
    task_names: Sequence[str] | None = None,
    extra: bool = True,
    batch_size: int = 64,
) -> BenchmarkResults:
    """Evaluate every model on the German tasks; results go to `output`/results.json (and mteb's cache below
    `output`/mteb, so an interrupted run resumes)."""
    import mteb

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tasks = german_tasks(task_names, extra)
    in_benchmark = {task.metadata.name for task in mteb.get_benchmark(BENCHMARK).tasks}
    results = _load(output)
    for task in tasks:
        info = _task_info(task)
        info["in_benchmark"] = task.metadata.name in in_benchmark
        results.tasks[task.metadata.name] = info
    results.models = [model.__dict__ for model in models]
    results.info = {"benchmark": BENCHMARK, "mteb_version": mteb.__version__, "batch_size": batch_size}
    cache = mteb.ResultCache(cache_path=str(output / "mteb"))
    for model in models:
        started = time.perf_counter()
        logger.info("Benchmarking %s (%s) on %d tasks", model.label, model.name, len(tasks))
        encoder = load_encoder(model)
        outcome = mteb.evaluate(encoder, tasks, cache=cache, encode_kwargs={"batch_size": batch_size}, raise_error=False)
        scores = results.scores.setdefault(model.label, {})
        for task_result in outcome.task_results:
            try:
                scores[task_result.task_name] = float(task_result.get_score())
            except Exception as error:  # noqa: BLE001 - a task without a score is reported, not fatal
                logger.warning("No score for %s on %s: %s", model.label, task_result.task_name, error)
        logger.info("%s done in %.0f s", model.label, time.perf_counter() - started)
        _save(output, results)
        del encoder
    return results


def _load(output: Path) -> BenchmarkResults:
    path = Path(output) / "results.json"
    return BenchmarkResults.from_json(json.loads(path.read_text(encoding="utf-8"))) if path.is_file() else BenchmarkResults()


def _save(output: Path, results: BenchmarkResults) -> None:
    (Path(output) / "results.json").write_text(json.dumps(results.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def averages(results: BenchmarkResults) -> dict[str, dict[str, float | None]]:
    """Per model: mean over the MTEB(deu, v1) tasks, mean over their task-type means (as the leaderboard), and
    the mean per task type. None where a model lacks any task of the benchmark."""
    benchmark = [name for name, info in results.tasks.items() if info.get("in_benchmark")]
    types = sorted({results.tasks[name]["type"] for name in benchmark})
    out: dict[str, dict[str, float | None]] = {}
    for label, scores in results.scores.items():
        row: dict[str, float | None] = {}
        complete = all(name in scores for name in benchmark) and bool(benchmark)
        row["mean_task"] = float(np.mean([scores[name] for name in benchmark])) if complete else None
        type_means = {}
        for kind in types:
            values = [scores[name] for name in benchmark if results.tasks[name]["type"] == kind and name in scores]
            names = [name for name in benchmark if results.tasks[name]["type"] == kind]
            type_means[kind] = float(np.mean(values)) if len(values) == len(names) else None
            row[kind] = type_means[kind]
        row["mean_type"] = float(np.mean(list(type_means.values()))) if complete else None
        out[label] = row
    return out


def markdown_tables(results: BenchmarkResults, highlight: str | None = None, series: Sequence[str] = ()) -> str:
    """The summary table (benchmark averages per model) and the per-task table, in Markdown."""
    models = regrouped(results, highlight, series) if highlight else [m for m in results.models if m["label"] in results.scores]
    labels = [model["label"] for model in models] or list(results.scores)
    sizes = {model["label"]: model.get("size_mb") for model in results.models}
    summary = averages(results)
    kinds = [key for key in next(iter(summary.values()), {}) if key not in ("mean_task", "mean_type")]

    def name(label: str) -> str:
        return f"**{label}**" if label == highlight else label

    def cell(value: float | None) -> str:
        return "–" if value is None else f"{value:.3f}"

    head = ["Model", "Size (MB)", f"{BENCHMARK} mean (task)", "mean (type)", *kinds]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label in labels:
        row = summary.get(label, {})
        size = sizes.get(label)
        lines.append(
            "| " + " | ".join([name(label), "–" if size is None else f"{size:,.1f}", cell(row.get("mean_task")),
                               cell(row.get("mean_type")), *[cell(row.get(kind)) for kind in kinds]]) + " |"
        )
    tasks = list(results.tasks)
    task_head = ["Task", "Type", "Metric", *labels, "Data license"]
    task_lines = ["| " + " | ".join(task_head) + " |", "|" + "---|" * len(task_head)]
    for task in tasks:
        info = results.tasks[task]
        marker = "" if info.get("in_benchmark") else " ¹"
        values = [cell(results.scores.get(label, {}).get(task)) for label in labels]
        licence = info.get("license") or "–"
        task_lines.append("| " + " | ".join([f"{task}{marker}", info["type"], info["metric"], *values, licence]) + " |")
    note = f"¹ German task outside {BENCHMARK}, not part of the averages."
    return "\n".join(lines) + "\n\n" + "\n".join(task_lines) + "\n\n" + note + "\n"


# Colours (reference palette, light surface): this model, its series siblings, other models.
_COLOURS = {"this": "#257de0", "series": "#9cc3f0", "baseline": "#8c8c8c"}
_TEXT, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


def regrouped(
    results: BenchmarkResults, highlight: str, series: Sequence[str] = (), labels: Sequence[str] | None = None
) -> list[dict]:
    """The models with `highlight` as "this", the labels in `series` as "series" and the rest as baselines;
    this model first, then its series in order, then the others in their order. Only models with MTEB scores,
    or with a label in `labels`."""
    keep = set(results.scores if labels is None else labels)
    models = [dict(model) for model in results.models if model["label"] in keep]
    for model in models:
        model["group"] = "this" if model["label"] == highlight else "series" if model["label"] in series else "baseline"
    rank = {"this": 0, "series": 1, "baseline": 2}
    return sorted(models, key=lambda model: rank[model["group"]])


def panel_chart(
    results: BenchmarkResults,
    path: Path,
    title: str,
    subtitle: str = "",
    columns: int = 3,
    highlight: str | None = None,
    series: Sequence[str] = (),
) -> Path:
    """Small multiples (one horizontal bar chart per task in PANEL_TASKS) as a PNG, like a leaderboard card.

    With `highlight`, that model is drawn as "this model" and the labels in `series` as its siblings."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(task, heading) for task, heading in PANEL_TASKS if task in results.tasks]
    models = regrouped(results, highlight, series) if highlight else [m for m in results.models if m["label"] in results.scores]
    if not panels or not models:
        raise ValueError("No benchmark scores to draw.")
    rows = -(-len(panels) // columns)
    height = 0.32 * len(models) + 0.9
    figure, axes = plt.subplots(rows, columns, figsize=(4.4 * columns, height * rows + 1.1), squeeze=False)
    figure.patch.set_facecolor("white")
    for axis in axes.flat[len(panels):]:
        axis.set_visible(False)
    labels = [model["label"] for model in models]
    colours = [_COLOURS.get(model.get("group", "baseline"), _COLOURS["baseline"]) for model in models]
    for axis, (task, heading) in zip(axes.flat, panels):
        values = [results.scores[label].get(task, np.nan) for label in labels]
        positions = np.arange(len(labels))[::-1]
        axis.barh(positions, values, height=0.62, color=colours, edgecolor="white", linewidth=1)
        axis.set_xlim(0, 1)
        axis.set_xticks([0, 0.25, 0.5, 0.75, 1])
        axis.set_xticklabels(["0", ".25", ".50", ".75", "1"], color=_MUTED, fontsize=8)
        axis.set_yticks(positions)
        axis.set_yticklabels(labels, fontsize=8.5, color=_TEXT)
        for tick, model in zip(axis.get_yticklabels(), models):
            if model.get("group") == "this":
                tick.set_fontweight("bold")
        for position, value, model in zip(positions, values, models):
            if model.get("group") == "this" and not np.isnan(value):
                axis.text(value + 0.015, position, f"{value:.3f}".lstrip("0"), va="center", fontsize=8.5,
                          fontweight="bold", color=_TEXT)
        axis.grid(axis="x", color=_GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(_GRID)
        axis.tick_params(axis="y", length=0)
        axis.tick_params(axis="x", length=0)
        metric = results.tasks[task]["metric"]
        axis.set_title(heading, loc="left", fontsize=10, fontweight="bold", color=_TEXT, pad=16)
        axis.text(0, 1.03, metric, transform=axis.transAxes, fontsize=8.5, color=_MUTED)
    total = height * rows + 1.1
    figure.text(0.01, 1 - 0.28 / total, title, ha="left", va="top", fontsize=14, fontweight="bold", color=_TEXT)
    if subtitle:
        figure.text(0.01, 1 - 0.62 / total, subtitle, ha="left", va="top", fontsize=9, color=_MUTED)
    from matplotlib.patches import Patch

    groups = [group for group in ("this", "series", "baseline") if any(m.get("group", "baseline") == group for m in models)]
    names = {"this": "This model", "series": "Other models of the series", "baseline": "Comparison models"}
    figure.legend(
        handles=[Patch(color=_COLOURS[group], label=names[group]) for group in groups],
        loc="upper left", bbox_to_anchor=(0.005, 1 - 0.88 / total), ncol=len(groups), frameon=False, fontsize=9,
        handlelength=1.0, handleheight=1.0, columnspacing=1.6,
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - 1.25 / total), h_pad=2.2, w_pad=1.5)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)
    return path
