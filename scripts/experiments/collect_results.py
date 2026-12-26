"""Collect the metrics of finished runs (and their int8 / vocabulary-quantized variants) into one JSON file.

Usage (from the repository folder):
    python scripts/experiments/collect_results.py <output.json> runs/<run> [runs/<run> ...]

Per run: the settings that differ between experiments, run facts and duration, model size, and the metrics of
eval.json (model and baselines, raw and lemma input) plus eval-int8.json and eval-vq<k>-int8.json if present.
Only aggregate numbers are written: no texts, no local paths.
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path


def _size_mb(folder: Path) -> float | None:
    files = list(folder.glob("*.safetensors")) if folder.is_dir() else []
    return round(sum(f.stat().st_size for f in files) / 1e6, 1) if files else None


def _metrics(by_mode: dict) -> dict:
    return {mode: {k: round(v, 6) if isinstance(v, float) else v for k, v in metrics.items()} for mode, metrics in by_mode.items()}


def collect(run: Path) -> dict:
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    results = json.loads((run / "eval.json").read_text(encoding="utf-8"))
    model_dir = Path(status["model_dir"].replace("\\", "/"))
    started, finished = (datetime.fromisoformat(status[key]) for key in ("started_at", "finished_at"))
    entry = {
        "run": run.name,
        "settings": {
            "teacher": config["teacher"]["model_name"],
            "pca_dims": config["pca_dims"],
            "max_documents": config["synthetic"]["max_documents"],
            "test_fraction": config["test_fraction"],
            "vocab": {k: config["vocab"][k] for k in ("min_word_count", "keyword_min_docs", "max_vocab_size")},
            "tokenlearn": {"enabled": config["tokenlearn"]["enabled"], "max_texts": config["tokenlearn"]["max_texts"],
                           **{k: config["tokenlearn"]["train"][k] for k in ("max_epochs", "learning_rate")}},
            "pairs": {"enabled": config["pairs"]["enabled"], "max_pairs": config["pairs"]["max_pairs"],
                      **{k: config["pairs"]["train"][k] for k in ("max_epochs", "learning_rate")}},
            "quantize_to": config["quantize_to"],
        },
        "facts": results.get("facts", {}),
        "minutes": round((finished - started).total_seconds() / 60, 1),
        "test_split_fingerprint": results.get("test_split", {}).get("fingerprint", ""),
        "variants": {
            config["quantize_to"]: {"size_mb": _size_mb(model_dir), "model": _metrics(results["model"])},
        },
        "baselines": {name: _metrics(by_mode) for name, by_mode in results.get("baselines", {}).items()},
    }
    for extra in sorted(run.glob("eval-*.json")):
        label = extra.stem.removeprefix("eval-")  # int8, vq50000-int8, ...
        suffix = "-int8" if label == "int8" else "-" + label
        variant = json.loads(extra.read_text(encoding="utf-8"))
        entry["variants"][label] = {
            "size_mb": _size_mb(model_dir.with_name(model_dir.name + suffix)),
            "clusters": int(m.group(1)) if (m := re.match(r"vq(\d+)", label)) else None,
            "model": _metrics(variant["model"]),
        }
    return entry


def main(output: str, runs: list[str]) -> None:
    data = {"collected_at": datetime.now().astimezone().isoformat(timespec="seconds"), "runs": [collect(Path(r)) for r in runs]}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(data['runs'])} runs to {output}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
