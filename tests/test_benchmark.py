import json

import numpy as np
import pytest

from m2vtrain.benchmark import BenchmarkResults, averages, markdown_tables, regrouped
from m2vtrain.config import RunConfig
from m2vtrain.export import write_model_card


def _results():
    tasks = {
        "GermanQuAD-Retrieval": {"type": "Retrieval", "metric": "MRR@5", "in_benchmark": True},
        "GermanDPR": {"type": "Retrieval", "metric": "nDCG@10", "in_benchmark": True},
        "GermanSTSBenchmark": {"type": "STS", "metric": "Spearman", "in_benchmark": True},
        "WebFAQRetrieval": {"type": "Retrieval", "metric": "nDCG@10", "in_benchmark": False},
    }
    models = [
        {"label": "teacher", "name": "t", "size_mb": 2270.0, "group": "baseline"},
        {"label": "m-256", "name": "a", "size_mb": 123.0, "group": "series"},
        {"label": "m-512", "name": "b", "size_mb": 282.0, "group": "series"},
    ]
    scores = {
        "teacher": {"GermanQuAD-Retrieval": 0.9, "GermanDPR": 0.8, "GermanSTSBenchmark": 0.7, "WebFAQRetrieval": 0.6},
        "m-256": {"GermanQuAD-Retrieval": 0.5, "GermanDPR": 0.4, "GermanSTSBenchmark": 0.6, "WebFAQRetrieval": 0.3},
        "m-512": {"GermanQuAD-Retrieval": 0.6, "GermanDPR": 0.5, "GermanSTSBenchmark": 0.65},
    }
    return BenchmarkResults(scores, tasks, models, {"mteb_version": "2.0"})


def test_averages_follow_the_leaderboard_and_skip_extra_tasks():
    summary = averages(_results())
    assert summary["teacher"]["mean_task"] == pytest.approx(0.8)  # WebFAQ is outside the benchmark
    assert summary["teacher"]["mean_type"] == pytest.approx((0.85 + 0.7) / 2)
    assert summary["m-512"]["Retrieval"] == pytest.approx(0.55)


def test_tables_put_this_model_first_and_mark_extra_tasks():
    table = markdown_tables(_results(), highlight="m-512", series=["m-256"])
    rows = [line for line in table.splitlines() if line.startswith("| ")]
    assert rows[1].startswith("| **m-512** | 282.0 | 0.583") and rows[2].startswith("| m-256 |")
    assert "| WebFAQRetrieval ¹ | Retrieval | nDCG@10 | – | 0.300 | 0.600 | – |" in table
    assert [model["group"] for model in regrouped(_results(), "m-512", ["m-256"])] == ["this", "series", "baseline"]


def test_model_card_gets_the_benchmark_section_and_chart(tmp_path):
    pytest.importorskip("matplotlib")
    config = RunConfig.from_dict({"name": "m-512", "synthetic": {"enabled": True}, "pca_dims": 512})
    results = {"model": {"raw": {"keyword_ndcg@10": 0.5}}, "baselines": {}, "test_split": {"fingerprint": "abc"}}
    card = write_model_card(tmp_path, config, results, {}, benchmark=_results()).read_text(encoding="utf-8")
    assert "## What it is for" in card and "## Usage" in card and "## Credits" in card
    assert "## German benchmarks (MTEB)" in card and "![German MTEB benchmarks](benchmark_de.png)" in card
    assert (tmp_path / "benchmark_de.png").stat().st_size > 10_000
    assert json.loads((tmp_path / "benchmark_results.json").read_text(encoding="utf-8"))["scores"]["m-512"]


def test_static_encoder_embeds_mteb_batches(tmp_path):
    pytest.importorskip("mteb")
    from model2vec import StaticModel
    from tokenizers import Tokenizer, models, pre_tokenizers

    from m2vtrain.benchmark import BenchmarkModel, load_encoder

    vocab = {"[UNK]": 0, "[PAD]": 1, "haus": 2, "baum": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    StaticModel(np.eye(4, dtype=np.float32), tokenizer, normalize=True).save_pretrained(tmp_path / "m")

    encoder = load_encoder(BenchmarkModel("tiny", str(tmp_path / "m")))
    vectors = encoder.encode([{"text": ["haus", "baum"]}, {"text": ["haus baum"]}])
    assert vectors.shape == (3, 4) and vectors.dtype == np.float32
    similarity = np.asarray(encoder.similarity(vectors[:1], vectors))
    assert similarity[0, 0] == pytest.approx(1.0) and similarity[0, 1] == pytest.approx(0.0, abs=1e-6)
