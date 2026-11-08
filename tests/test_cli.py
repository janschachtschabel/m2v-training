from __future__ import annotations

import io
import json
import sys

from m2vtrain import cli
from m2vtrain.config import RunConfig, save_config


def test_tolerant_console_escapes_unencodable_characters(monkeypatch):
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="cp1252", newline="\n")
    monkeypatch.setattr(sys, "stdout", stream)

    cli._tolerant_console()
    print("Token 'ĠGefahrstoff' für Schüler")
    stream.flush()

    assert buffer.getvalue().decode("cp1252") == "Token '\\u0120Gefahrstoff' für Schüler\n"


def test_extract_keywords_reads_the_synthetic_train_split(tmp_path, synthetic_dataset):
    output = tmp_path / "keywords.txt"

    code = cli.main(["extract-keywords", "--synthetic", "--dataset", str(synthetic_dataset), str(output), "--min-docs", "1"])

    terms = output.read_text(encoding="utf-8").split()
    assert code == 0 and "Bruch" in terms
    assert "Erklärvideo" not in terms  # generic keywords are dropped by the stoplist


def test_extract_keywords_needs_exports_or_synthetic(tmp_path):
    assert cli.main(["extract-keywords", str(tmp_path / "keywords.txt")]) == cli.EXIT_FAILED


def test_write_card_rewrites_the_card_of_a_finished_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run_dir, model_dir = tmp_path / "runs" / "r1", tmp_path / "models" / "r1"
    run_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    (model_dir / "model.safetensors").write_bytes(b"")
    save_config(RunConfig.from_dict({"name": "m", "synthetic": {"enabled": True, "use_answers": True}}), run_dir / "config.json")
    results = {"model": {"raw": {"keyword_ndcg@10": 0.5}}, "baselines": {}, "facts": {"train_documents": 3}}
    (run_dir / "eval.json").write_text(json.dumps(results), encoding="utf-8")
    (run_dir / "status.json").write_text(json.dumps({"model_dir": "models/r1"}), encoding="utf-8")

    assert cli.main(["write-card", str(run_dir)]) == 0
    card = (model_dir / "README.md").read_text(encoding="utf-8")
    assert "## Training data and attribution" in card and "answers" in card


def test_write_card_requires_a_saved_model(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    save_config(RunConfig(name="m", data_files=["a.csv"]), run_dir / "config.json")
    (run_dir / "eval.json").write_text("{}", encoding="utf-8")

    assert cli.main(["write-card", str(run_dir), "--model-dir", str(tmp_path / "missing")]) == cli.EXIT_FAILED
