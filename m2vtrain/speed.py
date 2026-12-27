"""CPU speed of embedding models: texts per second (short texts and passages) and the latency of one query.

Every model embeds the same German texts on the CPU with the same thread count, so the numbers compare the
models, not the machines. Model2Vec models (local folders or Hub ids) run through `StaticModel`, every other
model through Sentence Transformers in float32. Each measurement stops after `max_seconds`, so slow transformers
do not take hours; the rate comes from the texts that were embedded in that time.

Run it while nothing else uses the CPU (no training, no MTEB), otherwise the numbers say more about the load than
about the models.
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TEXTS_DATASET = "mteb/GermanSTSBenchmark"
PASSAGE_SENTENCES = 8  # a passage = this many consecutive sentences (~100-150 words)


@dataclass(frozen=True)
class SpeedOptions:
    threads: tuple[int, ...] = (1, 8)
    batch_size: int = 64
    short_texts: int = 2000
    passages: int = 500
    queries: int = 200
    max_seconds: float = 60.0
    warmup: int = 32


def german_texts(path: Path | None = None, limit: int = 4000) -> list[str]:
    """Short German texts: one per line from `path`, or the sentences of the German STS benchmark."""
    if path is not None:
        lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
        texts = [line for line in lines if line]
    else:
        from datasets import load_dataset

        texts = []
        for split in ("test", "validation", "train"):
            try:
                rows = load_dataset(DEFAULT_TEXTS_DATASET, split=split)
            except Exception:  # noqa: BLE001 - a missing split is skipped
                continue
            columns = [name for name in ("sentence1", "sentence2", "sentence", "text") if name in rows.column_names]
            for row in rows:
                texts += [row[name] for name in columns if isinstance(row[name], str)]
            if len(texts) >= limit:
                break
        texts = list(dict.fromkeys(text.strip() for text in texts if text and text.strip()))
    if not texts:
        raise ValueError("No texts for the speed test (give a text file with --texts).")
    return texts[:limit]


def passages_from(texts: Sequence[str], count: int, sentences: int = PASSAGE_SENTENCES) -> list[str]:
    """Passages of `sentences` consecutive texts each (wrapping around), like the paragraphs of a document."""
    return [" ".join(texts[(start + offset) % len(texts)] for offset in range(sentences)) for start in range(0, count * sentences, sentences)]


def _encoder(name: str) -> Callable[[list[str], int], object]:
    from m2vtrain.benchmark import _is_static

    if _is_static(name):
        from model2vec import StaticModel

        model = StaticModel.from_pretrained(name)
        return lambda texts, batch: model.encode(texts, batch_size=batch, show_progress_bar=False, use_multiprocessing=False)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(name, device="cpu")
    return lambda texts, batch: model.encode(texts, batch_size=batch, show_progress_bar=False, convert_to_numpy=True)


def _set_threads(threads: int) -> None:
    try:
        import torch

        torch.set_num_threads(threads)
    except ImportError:  # pragma: no cover - torch is a dependency
        pass
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(threads)
    except ImportError:  # pragma: no cover - optional
        pass
    os.environ["RAYON_NUM_THREADS"] = str(threads)  # tokenizers


def _rate(encode, texts: Sequence[str], batch: int, max_seconds: float) -> dict:
    """Texts per second over batches, stopping after `max_seconds`."""
    done, started = 0, time.perf_counter()
    for start in range(0, len(texts), batch):
        chunk = list(texts[start:start + batch])
        encode(chunk, batch)
        done += len(chunk)
        if time.perf_counter() - started > max_seconds:
            break
    seconds = time.perf_counter() - started
    return {"texts_per_s": round(done / seconds, 1), "texts": done, "seconds": round(seconds, 2)}


def _latency(encode, texts: Sequence[str], count: int, max_seconds: float) -> dict:
    """Median and 95th percentile milliseconds for one text at a time (a search query)."""
    times, started = [], time.perf_counter()
    for text in texts[:count]:
        begin = time.perf_counter()
        encode([text], 1)
        times.append((time.perf_counter() - begin) * 1000)
        if time.perf_counter() - started > max_seconds:
            break
    times.sort()
    return {
        "median_ms": round(statistics.median(times), 3),
        "p95_ms": round(times[min(len(times) - 1, int(0.95 * len(times)))], 3),
        "queries": len(times),
    }


def measure_model(name: str, texts: Sequence[str], options: SpeedOptions = SpeedOptions()) -> dict:
    """Speed of one model per thread count: short texts/s, passages/s and query latency, plus its load time."""
    started = time.perf_counter()
    encode = _encoder(name)
    result: dict = {"load_s": round(time.perf_counter() - started, 2), "threads": {}}
    short = list(texts[: options.short_texts])
    long = passages_from(texts, options.passages)
    for threads in options.threads:
        _set_threads(threads)
        encode(short[: options.warmup], options.batch_size)  # warm-up: caches, lazy init
        result["threads"][str(threads)] = {
            "short": _rate(encode, short, options.batch_size, options.max_seconds),
            "passages": _rate(encode, long, options.batch_size, options.max_seconds),
            "query": _latency(encode, short, options.queries, options.max_seconds),
        }
    return result


def machine_info() -> dict:
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "system": platform.system(), "python": platform.python_version()}


def run_speed(models, output: Path, texts: Sequence[str], options: SpeedOptions = SpeedOptions(), progress=print):
    """Measure every model (a `BenchmarkModel`) and store the numbers under "speed" in `output`/results.json,
    next to the MTEB scores. Models measured before are kept (and measured again only if listed)."""
    from m2vtrain.benchmark import _load, _save

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    results = _load(output)
    known = {model["label"] for model in results.models}
    results.models += [model.__dict__ for model in models if model.label not in known]
    speed = results.info.setdefault("speed", {})
    speed["machine"] = machine_info()
    speed["options"] = {
        "threads": list(options.threads), "batch_size": options.batch_size, "max_seconds": options.max_seconds,
        "short_texts": options.short_texts, "passages": options.passages, "passage_sentences": PASSAGE_SENTENCES,
        "queries": options.queries, "mean_short_chars": round(sum(map(len, texts)) / len(texts), 1),
    }
    measured = speed.setdefault("models", {})
    for model in models:
        progress(f"Speed: {model.label} ({model.name})")
        measured[model.label] = measure_model(model.name, texts, options)
        _save(output, results)
    return results


def speed_rows(results, highlight: str | None = None, series: Sequence[str] = ()) -> list[dict]:
    """One row per measured model, in card order, with the speed-up against the slowest model."""
    from m2vtrain.benchmark import regrouped

    speed = results.info.get("speed", {})
    measured = speed.get("models", {})
    threads = [str(value) for value in speed.get("options", {}).get("threads", [])]
    if not measured or not threads:
        return []
    many = threads[-1]
    models = regrouped(results, highlight, series, labels=list(measured)) if highlight else results.models
    rows = []
    for model in models:
        values = measured.get(model["label"])
        if not values or many not in values["threads"]:
            continue
        rows.append({
            "label": model["label"], "group": model.get("group", "baseline"), "size_mb": model.get("size_mb"),
            "one": values["threads"].get(threads[0]), "many": values["threads"][many],
        })
    slowest = min(row["many"]["short"]["texts_per_s"] for row in rows) if rows else 0
    for row in rows:
        row["speedup"] = row["many"]["short"]["texts_per_s"] / slowest if slowest else None
    return rows


def speed_table(results, highlight: str | None = None, series: Sequence[str] = ()) -> str:
    rows = speed_rows(results, highlight, series)
    if not rows:
        return ""
    options = results.info["speed"]["options"]
    one, many = options["threads"][0], options["threads"][-1]
    head = ["Model", "Size (MB)", f"Short texts/s ({one} thread{'s' if one > 1 else ''})", f"Short texts/s ({many} threads)",
            f"Passages/s ({many} threads)", "Query latency (ms, median)", "× slowest"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]

    def number(value, digits=0):
        return "–" if value is None else f"{value:,.{digits}f}"

    for row in rows:
        name = f"**{row['label']}**" if row["group"] == "this" else row["label"]
        single = row["one"]["short"]["texts_per_s"] if row["one"] else None
        lines.append("| " + " | ".join([
            name, number(row["size_mb"]), number(single), number(row["many"]["short"]["texts_per_s"]),
            number(row["many"]["passages"]["texts_per_s"]), number(row["many"]["query"]["median_ms"], 2),
            number(row["speedup"], 0) + "×",
        ]) + " |")
    return "\n".join(lines)


def speed_chart(results, path: Path, title: str, highlight: str | None = None, series: Sequence[str] = ()) -> Path:
    """Horizontal bars of short texts per second (most threads), log scale, labelled with the value."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    from m2vtrain.benchmark import _COLOURS, _GRID, _MUTED, _TEXT

    rows = speed_rows(results, highlight, series)
    if not rows:
        raise ValueError("No speed measurements to draw.")
    options = results.info["speed"]["options"]
    machine = results.info["speed"].get("machine", {})
    values = [row["many"]["short"]["texts_per_s"] for row in rows]
    labels = [row["label"] for row in rows]
    colours = [_COLOURS.get(row["group"], _COLOURS["baseline"]) for row in rows]
    height = 0.42 * len(rows) + 1.9
    figure, axis = plt.subplots(figsize=(8.8, height))
    figure.patch.set_facecolor("white")
    positions = list(range(len(rows)))[::-1]
    axis.barh(positions, values, height=0.62, color=colours, edgecolor="white", linewidth=1)
    axis.set_xscale("log")
    axis.set_xlim(min(values) / 2, max(values) * 4)
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}"))
    axis.tick_params(axis="x", colors=_MUTED, labelsize=8, length=0)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=9, color=_TEXT)
    axis.tick_params(axis="y", length=0)
    for tick, row in zip(axis.get_yticklabels(), rows):
        if row["group"] == "this":
            tick.set_fontweight("bold")
    for position, value, row in zip(positions, values, rows):
        axis.text(value * 1.08, position, f"{value:,.0f}/s", va="center", fontsize=8.5, color=_TEXT,
                  fontweight="bold" if row["group"] == "this" else "normal")
    axis.grid(axis="x", color=_GRID, linewidth=0.8, which="major")
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(_GRID)
    subtitle = (f"Short German texts per second on the CPU, {options['threads'][-1]} threads, batch {options['batch_size']}, "
                f"log scale. {machine.get('cpu', '')}").strip()
    figure.text(0.01, 1 - 0.25 / height, title, ha="left", va="top", fontsize=13, fontweight="bold", color=_TEXT)
    figure.text(0.01, 1 - 0.58 / height, subtitle, ha="left", va="top", fontsize=8.5, color=_MUTED)
    groups = [group for group in ("this", "series", "baseline") if any(row["group"] == group for row in rows)]
    names = {"this": "This model", "series": "Other models of the series", "baseline": "Comparison models"}
    figure.legend(handles=[Patch(color=_COLOURS[group], label=names[group]) for group in groups], loc="upper left",
                  bbox_to_anchor=(0.005, 1 - 0.85 / height), ncol=len(groups), frameon=False, fontsize=8.5,
                  handlelength=1.0, handleheight=1.0)
    figure.tight_layout(rect=(0, 0, 1, 1 - 1.2 / height))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160, facecolor="white")
    plt.close(figure)
    return path
