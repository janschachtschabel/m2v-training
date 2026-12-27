import json

import numpy as np
import pytest

from m2vtrain.benchmark import BenchmarkModel, BenchmarkResults
from m2vtrain.config import RunConfig
from m2vtrain.export import write_model_card
from m2vtrain.speed import SpeedOptions, passages_from, run_speed, speed_rows, speed_table


def _tiny_model(path):
    from model2vec import StaticModel
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"[UNK]": 0, "[PAD]": 1, "haus": 2, "baum": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    StaticModel(np.eye(4, dtype=np.float32), tokenizer, normalize=True).save_pretrained(path)
    return str(path)


def test_passages_join_consecutive_texts_and_wrap_around():
    assert passages_from(["a", "b", "c"], 2, sentences=2) == ["a b", "c a"]


def test_speed_is_measured_per_thread_count_and_kept_next_to_mteb_scores(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "results.json").write_text(json.dumps({"scores": {"other": {"T": 0.5}}, "models": [{"label": "other", "name": "x"}]}))
    model = BenchmarkModel("tiny", _tiny_model(tmp_path / "m"), size_mb=1.0, group="this")
    options = SpeedOptions(threads=(1, 2), short_texts=50, passages=10, queries=20, max_seconds=5, warmup=4)
    results = run_speed([model], tmp_path / "out", ["haus baum"] * 60, options, progress=lambda _: None)
    stored = json.loads((tmp_path / "out" / "results.json").read_text())
    assert stored["scores"] == {"other": {"T": 0.5}}  # MTEB scores are kept
    measured = stored["info"]["speed"]["models"]["tiny"]["threads"]
    assert set(measured) == {"1", "2"} and measured["2"]["short"]["texts"] == 50 and measured["2"]["query"]["queries"] == 20
    assert measured["2"]["short"]["texts_per_s"] > 0 and stored["info"]["speed"]["options"]["mean_short_chars"] == 9
    assert [model["label"] for model in results.models] == ["other", "tiny"]


def _speed_results():
    def entry(rate):
        values = {"short": {"texts_per_s": rate}, "passages": {"texts_per_s": rate / 5}, "query": {"median_ms": 1000 / rate}}
        return {"load_s": 1, "threads": {"1": values, "8": values}}

    info = {"speed": {"machine": {"cpu": "Test CPU", "logical_cores": 8},
                      "options": {"threads": [1, 8], "batch_size": 64, "max_seconds": 60, "passage_sentences": 8, "mean_short_chars": 80},
                      "models": {"teacher": entry(20.0), "m-512": entry(8000.0), "m-256": entry(12000.0)}}}
    models = [{"label": "teacher", "name": "t", "size_mb": 2270.0}, {"label": "m-256", "name": "a", "size_mb": 123.0},
              {"label": "m-512", "name": "b", "size_mb": 282.0}]
    return BenchmarkResults({}, {}, models, info)


def test_speed_table_puts_this_model_first_with_the_speedup():
    results = _speed_results()
    rows = speed_rows(results, "m-512", ["m-256"])
    assert [row["label"] for row in rows] == ["m-512", "m-256", "teacher"] and rows[0]["speedup"] == pytest.approx(400)
    table = speed_table(results, "m-512", ["m-256"])
    assert "| **m-512** | 282 | 8,000 | 8,000 | 1,600 | 0.12 | 400× |" in table


def test_card_shows_speed_without_mteb_scores(tmp_path):
    pytest.importorskip("matplotlib")
    config = RunConfig.from_dict({"name": "m-512", "synthetic": {"enabled": True}, "pca_dims": 512})
    results = {"model": {"raw": {"keyword_ndcg@10": 0.5}}, "baselines": {}, "test_split": {"fingerprint": "abc"}}
    card = write_model_card(tmp_path, config, results, {}, benchmark=_speed_results()).read_text(encoding="utf-8")
    assert "## Speed on the CPU" in card and "Test CPU, 8 logical cores" in card and "## German benchmarks" not in card
    assert (tmp_path / "speed_cpu.png").stat().st_size > 5_000
