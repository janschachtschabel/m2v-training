"""Quantize finished runs' models to int8 and evaluate them on the same test split as the run.

Usage (from the repository folder): python scripts/experiments/eval_int8.py runs/<run> [runs/<run> ...]
Writes models/<run>-int8/ and runs/<run>/eval-int8.json; prints sizes and raw metrics.
"""

import dataclasses
import json
import sys
from pathlib import Path

from model2vec import StaticModel

from m2vtrain.config import load_config
from m2vtrain.pipeline import _evaluate_all, load_corpus
from m2vtrain.split import split_train_test
from m2vtrain.train import finalize


def main(run_dirs: list[str]) -> None:
    for run in map(Path, run_dirs):
        config = load_config(run / "config.json")
        config = dataclasses.replace(config, baseline_models=())  # baselines were scored in the run itself
        status = json.loads((run / "status.json").read_text(encoding="utf-8"))
        model_dir = Path(status["model_dir"])
        int8_dir = model_dir.with_name(model_dir.name + "-int8")

        model = StaticModel.from_pretrained(str(model_dir))
        finalize(model, "int8").save_pretrained(str(int8_dir))
        quantized = StaticModel.from_pretrained(str(int8_dir))  # evaluate what a user would load

        corpus = load_corpus(config)
        train_df, test_df = split_train_test(corpus.documents, config.test_fraction, config.seed)
        results = _evaluate_all(config, quantized, train_df, test_df, lambda *args, **kwargs: None)
        (run / "eval-int8.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        size = lambda folder: (folder / "model.safetensors").stat().st_size / 1e6
        print(f"{run.name}: float16 {size(model_dir):.0f} MB -> int8 {size(int8_dir):.0f} MB, "
              f"dtype {quantized.embedding.dtype}")
        for mode, metrics in results["model"].items():
            print("  ", mode, {k: round(v, 3) for k, v in metrics.items() if isinstance(v, float)})


if __name__ == "__main__":
    main(sys.argv[1:])
