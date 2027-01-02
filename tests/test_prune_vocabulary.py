"""scripts/experiments/prune_vocabulary.py: which tokens are kept, and that tokenizer and embeddings stay in step."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("tokenizers")
pytest.importorskip("safetensors")

from safetensors.numpy import load_file, save_file  # noqa: E402
from tokenizers import Tokenizer, decoders, pre_tokenizers  # noqa: E402
from tokenizers.models import Unigram  # noqa: E402
from tokenizers.processors import TemplateProcessing  # noqa: E402

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "experiments" / "prune_vocabulary.py"
_spec = importlib.util.spec_from_file_location("prune_vocabulary", _PATH)
prune_vocabulary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prune_vocabulary)

M = prune_vocabulary.META
# ids: 0 <s>, 1 <pad>, 2 </s>, 3 <unk> | teacher pieces 4.. | new entries from 10 on (teacher_size 10)
VOCAB = ["<s>", "<pad>", "</s>", "<unk>", M + "a", "b", M, M + "ab", M + "ba", "ab",
         M + "abba", M + "baba", M + "bab", "ab ba"]
TEACHER_SIZE = 10


def _tokenizer() -> dict:
    tokenizer = Tokenizer(Unigram([(token, -float(i)) for i, token in enumerate(VOCAB)], unk_id=3))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace()
    tokenizer.decoder = decoders.Metaspace()
    tokenizer.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>"])
    tokenizer.add_tokens(["ab ba"])
    tokenizer.post_processor = TemplateProcessing(single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)])
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    return json.loads(tokenizer.to_str())


def _counts(full, base=None, keyword_doc=None, listed=None, keyword_min_docs=2) -> dict:
    size = len(VOCAB)
    return {
        "full": np.asarray(full, dtype=np.int64),
        "base": np.zeros(size, dtype=np.int64) if base is None else np.asarray(base, dtype=np.int64),
        "keyword_doc": np.full(size, -1, dtype=np.int64) if keyword_doc is None else np.asarray(keyword_doc),
        "keyword_listed": np.zeros(size, dtype=bool) if listed is None else np.asarray(listed, dtype=bool),
        "teacher_size": np.int64(TEACHER_SIZE),
        "keyword_min_docs": np.int64(keyword_min_docs),
    }


SPECIAL = [0, 1, 2, 3]


def test_keeps_special_single_characters_and_keywords_then_the_most_frequent():
    full = [0, 0, 0, 0, 0, 0, 0, 5, 1, 0, 9, 0, 3, 0]
    keyword_doc = [-1] * 10 + [-1, 4, -1, 1]  # id 11 a keyword at the threshold, id 13 below it
    listed = [False] * 13 + [True]  # ... but id 13 comes from a keyword list
    keep, stats = prune_vocabulary.keep_ids(VOCAB, _counts(full, keyword_doc=keyword_doc, listed=listed), 11, 2, SPECIAL)
    # core: 0-3 special, 4 ("▁a"), 5 ("b"), 6 ("▁"); keywords 11 and 13; then by count: 10 (9), 7 (5)
    assert keep.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 13]
    assert stats["keyword_tokens"] == 2 and stats["keyword_tokens_dropped"] == 0
    assert stats["teacher_dropped"] == 2 and stats["new_dropped"] == 1


def test_fallback_counts_rank_teacher_pieces_and_ties_prefer_teacher_pieces():
    full = [0] * 14
    base = [0, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0]  # "ab" only occurs as a fallback piece
    keep, _ = prune_vocabulary.keep_ids(VOCAB, _counts(full, base=base), 9, 2, SPECIAL)
    # core 0-6, then "ab" (fallback count 7), then the tie at 0 goes to the first teacher piece (id 7)
    assert keep.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 9]


def test_too_many_fixed_tokens_is_an_error():
    keyword_doc = [-1] * 10 + [5, 5, 5, 5]
    with pytest.raises(ValueError, match="exceed --size"):
        prune_vocabulary.keep_ids(VOCAB, _counts([0] * 14, keyword_doc=keyword_doc), 8, 2, SPECIAL)


def test_prune_tokenizer_renumbers_vocab_added_tokens_padding_and_post_processor():
    keep = np.array([0, 1, 2, 3, 4, 5, 6, 10, 13])
    pruned, stats = prune_vocabulary.prune_tokenizer(_tokenizer(), keep)
    assert [token for token, _ in pruned["model"]["vocab"]] == [VOCAB[i] for i in keep]
    assert pruned["model"]["unk_id"] == 3
    assert {t["content"]: t["id"] for t in pruned["added_tokens"]}["ab ba"] == 8
    assert stats == {"added_tokens": 5, "added_tokens_dropped": 0}
    assert pruned["padding"]["pad_id"] == 1
    assert pruned["post_processor"]["special_tokens"]["</s>"]["ids"] == [2]
    tokenizer = Tokenizer.from_str(json.dumps(pruned))
    encoding = tokenizer.encode("abba ab ba", add_special_tokens=False)
    assert encoding.tokens == [M + "abba", M, "ab ba"]
    assert encoding.ids == [7, 6, 8]


def test_dropping_the_unknown_token_is_refused():
    with pytest.raises(ValueError, match="unknown token"):
        prune_vocabulary.prune_tokenizer(_tokenizer(), np.array([0, 1, 2, 4, 5, 6]))


def test_prune_writes_a_consistent_model_folder(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "tokenizer.json").write_text(json.dumps(_tokenizer()), encoding="utf-8")
    embeddings = np.arange(len(VOCAB) * 3, dtype=np.int8).reshape(len(VOCAB), 3)
    weights = np.linspace(0.1, 1.4, len(VOCAB)).astype(np.float32)
    save_file({"embeddings": embeddings, "weights": weights}, str(model_dir / "model.safetensors"))
    (model_dir / "config.json").write_text('{"normalize": true}', encoding="utf-8")
    full = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 4]
    np.savez(tmp_path / "counts.npz", **_counts(full))
    out = tmp_path / "pruned"
    args = argparse.Namespace(model_dir=str(model_dir), counts=str(tmp_path / "counts.npz"), size=9,
                              keyword_min_docs=None, output=str(out))
    assert prune_vocabulary.prune(args) == 0
    tensors = load_file(str(out / "model.safetensors"))
    kept = [0, 1, 2, 3, 4, 5, 6, 10, 13]
    assert np.array_equal(tensors["embeddings"], embeddings[kept])
    assert np.allclose(tensors["weights"], weights[kept])
    assert (out / "config.json").read_text(encoding="utf-8") == '{"normalize": true}'
    stats = json.loads((out / "pruning.json").read_text(encoding="utf-8"))
    assert stats["size"] == 9 and stats["keyword_min_docs"] == 2
    assert not (tmp_path / "pruned.tmp").exists()
    with pytest.raises(ValueError, match="exists already"):
        prune_vocabulary.prune(args)
