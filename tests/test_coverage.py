import numpy as np
import pandas as pd

from m2vtrain.corpus import document_text
from m2vtrain.coverage import coverage_markdown, coverage_stats, frequency_bucket, keyword_queries, retrieval_by_group


def _train():
    return pd.DataFrame({
        "title": ["Brüche", "Photosynthese", "Bruchrechnen", "Zellen"],
        "description": ["kürzen", "Pflanzen", "Klasse 6", "Biologie"],
        "keywords": [["Bruch", "Mathe"], ["Biologie"], ["Bruch"], ["Zelle", "Biologie"]],
    })


def test_buckets():
    assert [frequency_bucket(n) for n in (1, 2, 5, 6, 40)] == ["1", "2-5", "2-5", "6+", "6+"]


def test_coverage_counts_keywords_and_keyword_document_pairs_in_the_sample():
    train = _train()
    first = document_text(train.iloc[0], with_keywords=False)
    stats = coverage_stats(train, ["Bruch", "Zelle"], [first, "other text"])
    assert stats["keywords"]["1"] == {"total": 2, "in_sample": 1, "share": 0.5}  # Mathe, Zelle
    assert stats["keywords"]["2-5"]["total"] == 2 and stats["keywords"]["2-5"]["in_sample"] == 1  # Bruch, Biologie
    assert stats["keyword_document_pairs"]["all"] == {"total": 6, "in_sample": 1, "share": 1 / 6}


def test_queries_are_grouped_and_scored_per_group():
    docs, queries = keyword_queries(_train(), {"Bruch"}, documents=10, max_per_bucket=10, seed=1)
    assert len(docs) == 4
    groups = {(q["keyword"], q["in_sample"], q["bucket"]) for q in queries}
    assert ("Bruch", True, "2-5") in groups and ("Mathe", False, "1") in groups

    def encode(texts):  # bag of characters: enough to rank "Bruch" next to "Brüche"/"Bruchrechnen"
        return np.array([[text.lower().count(c) for c in "abcdefghijklmnopqrstuvwxyzü"] for text in texts], dtype=float) + 1e-3

    scores = retrieval_by_group(encode, docs, queries)
    assert set(scores) >= {"in_sample/2-5", "in_sample/all", "left_out/1", "left_out/all"}
    assert scores["in_sample/all"]["queries"] == 1 and 0 <= scores["left_out/all"]["ndcg@10"] <= 1
    result = {"coverage": coverage_stats(_train(), ["Bruch"], ["x"]), "documents": 4, "models": {"m": scores}}
    assert "| m | " in coverage_markdown(result)


def test_cli_writes_json_and_prints_the_tables(tmp_path, monkeypatch, capsys):
    import json

    import m2vtrain.coverage as coverage
    from m2vtrain.cli import main

    (tmp_path / "c.json").write_text(json.dumps({"name": "x", "data_files": ["a.csv"]}))
    fake = {"config": "x", "coverage": coverage_stats(_train(), ["Bruch"], ["x"]), "documents": 4,
            "models": {"m": {"left_out/all": {"queries": 2, "ndcg@10": 0.5, "recall@10": 0.5}}}}
    monkeypatch.setattr(coverage, "pair_coverage", lambda *args, **kwargs: fake)
    assert main(["pair-coverage", str(tmp_path / "c.json"), "--model", "m=path", "--output", str(tmp_path / "out" / "r.json")]) == 0
    assert json.loads((tmp_path / "out" / "r.json").read_text())["models"]["m"]["left_out/all"]["queries"] == 2
    assert "| m | 0.500 (2) |" in capsys.readouterr().out
