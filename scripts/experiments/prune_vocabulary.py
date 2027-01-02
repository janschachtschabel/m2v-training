"""Shrink the vocabulary of a trained Model2Vec model without retraining: drop its rarest tokens.

Three steps, each its own subcommand:

  count  Tokenize the texts a run trained on (the tokenlearn inputs of its training split, in the run's input
         mode) and count per token id how often it occurs: once with the model's tokenizer and once with its
         teacher part only (the pieces a word falls back to when its own token is removed). Also records which
         tokens are keywords (the same rules as m2vtrain.vocab.build_vocabulary) and their document counts.
  prune  Write a copy of the model with `--size` tokens: tokenizer.json (Unigram vocab, added tokens, unk id,
         padding and post-processor ids) and the embedding rows are cut consistently; every other file is copied
         unchanged.
  check  Compare a pruned model with the original on sample texts: unknown tokens, tokens per text, and that
         texts whose tokens were all kept still get exactly the same embedding.

What is always kept: special tokens, the unknown token and every single-character teacher token (so each word
can still be split into pieces and no new unknown tokens appear). Then keywords, with at least
`--keyword-min-docs` documents (keyword-list terms count as keywords of their own). The rest is ranked by how
often it occurs in the training texts: new tokens by the count with the full tokenizer, multi-character teacher
pieces by the larger of that and their count as fallback pieces. Pieces that never occur are dropped first.
Only training texts are counted, so the test split stays unseen.

Usage (from the repository folder, in the folder the run's relative paths refer to):

  python scripts/experiments/prune_vocabulary.py count RUN_DIR MODEL_DIR --output counts.npz
  python scripts/experiments/prune_vocabulary.py prune MODEL_DIR counts.npz --size 450000 --output OUT_DIR
  python scripts/experiments/prune_vocabulary.py check MODEL_DIR RUN_DIR OUT_DIR [OUT_DIR ...]

Evaluate a pruned model like any other: `m2vtrain reevaluate RUN_DIR --model-dir OUT_DIR --only model ...`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger("prune_vocabulary")
META = "\u2581"  # the Metaspace marker that starts every word-initial token


def _tokenizer_json(model_dir: Path) -> dict:
    return json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))


def _teacher_size(tokenizer: dict, teacher_name: str) -> int:
    """Number of leading vocab entries that come from the teacher (model2vec appends new entries after them)."""
    from tokenizers import Tokenizer

    teacher = set(Tokenizer.from_pretrained(teacher_name).get_vocab())
    vocab = tokenizer["model"]["vocab"]
    for index, (token, _) in enumerate(vocab):
        if token not in teacher:
            if any(entry in teacher for entry, _ in vocab[index:]):
                raise ValueError("Teacher tokens after the first new token: unexpected vocabulary layout.")
            return index
    return len(vocab)


def _base_only(tokenizer: dict, teacher_size: int):
    """The model's tokenizer restricted to its teacher part (no added keyword tokens)."""
    from tokenizers import Tokenizer

    base = json.loads(json.dumps(tokenizer))
    base["model"]["vocab"] = base["model"]["vocab"][:teacher_size]
    base["added_tokens"] = [token for token in base["added_tokens"] if token["id"] < teacher_size]
    return Tokenizer.from_str(json.dumps(base))


def _count_ids(tokenizer, texts: list[str], size: int, batch: int = 20_000) -> np.ndarray:
    counts = np.zeros(size, dtype=np.int64)
    started = time.time()
    for start in range(0, len(texts), batch):
        encodings = tokenizer.encode_batch(texts[start:start + batch], add_special_tokens=False)
        ids = np.fromiter((i for encoding in encodings for i in encoding.ids), dtype=np.int64)
        counts += np.bincount(ids, minlength=size)[:size]
        if start // batch % 50 == 0:
            logger.info("  %s / %s texts (%.0f s)", f"{start + len(encodings):,}", f"{len(texts):,}", time.time() - started)
    return counts


def _keywords(config, train_df, keyword_terms) -> tuple[dict[str, int], set[str]]:
    """Keyword entries of the vocabulary with their document counts, as build_vocabulary makes them: keywords of
    at least vocab.keyword_min_docs training documents, keyword-list terms (count 0 here: no document threshold
    applies to them) and lowercase variants. Returns the counts and the entries that come from the keyword lists."""
    from m2vtrain.pipeline import _vocabulary_keywords
    from m2vtrain.vocab import _SAFE_KEYWORD, _keyword_counts, _lowercase_variants, _merge_max

    if not config.vocab.include_keywords:
        return {}, set()
    # Document counts from 1 up, but only entries at the run's threshold are vocabulary keywords; keyword-list terms
    # not among them are added like build_vocabulary does (so `known` uses the same threshold).
    counted = _keyword_counts(_vocabulary_keywords(config, train_df), 1)
    keywords = type(counted)({entry: docs for entry, docs in counted.items() if docs >= config.vocab.keyword_min_docs})
    known = {entry.lower() for entry in keywords}
    listed: set[str] = set()
    if config.keyword_lists.add_to_vocabulary:
        for keyword in keyword_terms:
            if _SAFE_KEYWORD.fullmatch(keyword) and keyword.lower() not in known:
                known.add(keyword.lower())
                keywords[keyword] = 0
                listed.add(keyword)
    if config.vocab.add_lowercase_variants:
        variants = _lowercase_variants(keywords)
        listed |= {entry.lower() for entry in listed if entry.lower() in variants}
        _merge_max(keywords, variants)
    return dict(keywords), listed


def count(args: argparse.Namespace) -> int:
    from tokenizers import Tokenizer

    from m2vtrain.config import load_config
    from m2vtrain.lemma import InputMode, transform_inputs
    from m2vtrain.pipeline import _split_summary, build_pool, load_corpus
    from m2vtrain.split import split_train_test

    run_dir, model_dir = Path(args.run_dir), Path(args.model_dir)
    config = load_config(run_dir / "config.json")
    tokenizer = _tokenizer_json(model_dir)
    vocab = [token for token, _ in tokenizer["model"]["vocab"]]
    size = len(vocab)
    teacher_size = _teacher_size(tokenizer, config.teacher.model_name)
    logger.info("%s tokens, %s from the teacher", f"{size:,}", f"{teacher_size:,}")

    corpus = load_corpus(config)
    train_df, test_df = split_train_test(corpus.documents, config.test_fraction, config.seed)
    split = _split_summary(test_df)
    eval_path = run_dir / "eval.json"
    if eval_path.is_file():
        stored = (json.loads(eval_path.read_text(encoding="utf-8")).get("test_split") or {}).get("fingerprint")
        if stored and stored != split["fingerprint"]:
            raise ValueError(f"Rebuilt test split {split['fingerprint']} differs from the run's {stored}.")
    logger.info("Training documents: %s, test split %s", f"{len(train_df):,}", split["fingerprint"])

    keyword_docs, listed = _keywords(config, train_df, corpus.keyword_terms)
    vocabulary_file = run_dir / "vocabulary.txt"
    if vocabulary_file.is_file():  # the run's own list: keywords come first
        head = vocabulary_file.read_text(encoding="utf-8").splitlines()[: len(keyword_docs)]
        differ = len(set(head) ^ set(keyword_docs))
        logger.info("Keywords vs. the first %s entries of vocabulary.txt: %s differ", f"{len(head):,}", f"{differ:,}")
    index = {token: i for i, token in enumerate(vocab)}
    keyword_doc = np.full(size, -1, dtype=np.int64)
    keyword_listed = np.zeros(size, dtype=bool)
    missing = 0
    for entry, docs in keyword_docs.items():
        i = index.get(entry if " " in entry else META + entry, index.get(entry))
        if i is None:
            missing += 1
            continue
        keyword_doc[i] = max(keyword_doc[i], docs)
        keyword_listed[i] |= entry in listed
    logger.info("Keyword entries: %s (%s not in the model), %s from keyword lists",
                f"{len(keyword_docs):,}", f"{missing:,}", f"{int(keyword_listed.sum()):,}")

    pool = build_pool(config, train_df, corpus.keyword_terms, corpus.wikipedia)
    examples = pool.select(set(train_df.index))
    del corpus, pool
    mode = InputMode(config.input_mode)
    logger.info("Transforming %s tokenlearn inputs (%s)", f"{len(examples):,}", mode.value)
    transformed = iter(transform_inputs([e.text for e in examples if e.transform], mode, config.lemma_share, config.seed))
    texts = [next(transformed) if example.transform else example.text for example in examples]
    del examples, transformed

    logger.info("Counting with the full tokenizer")
    full = _count_ids(Tokenizer.from_str(json.dumps(tokenizer)), texts, size)
    logger.info("Counting with the teacher part only")
    base = np.zeros(size, dtype=np.int64)
    base[:teacher_size] = _count_ids(_base_only(tokenizer, teacher_size), texts, teacher_size)
    np.savez_compressed(
        args.output, full=full, base=base, keyword_doc=keyword_doc, keyword_listed=keyword_listed,
        teacher_size=np.int64(teacher_size), texts=np.int64(len(texts)),
        keyword_min_docs=np.int64(config.vocab.keyword_min_docs),
    )
    summary = {
        "tokens": size, "teacher_tokens": teacher_size, "texts": len(texts), "train_documents": len(train_df),
        "test_split": split, "keyword_entries": len(keyword_docs), "keyword_tokens": int((keyword_doc >= 0).sum()),
        "keyword_list_tokens": int(keyword_listed.sum()), "unused_full": int((full == 0).sum()),
        "unused_new_tokens": int((full[teacher_size:] == 0).sum()),
        "unused_teacher_tokens": int(((full[:teacher_size] == 0) & (base[:teacher_size] == 0)).sum()),
    }
    Path(args.output).with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.info("Wrote %s: %s", args.output, summary)
    return 0


def keep_ids(vocab: list[str], counts, size: int, keyword_min_docs: int, special: list[int]) -> tuple[np.ndarray, dict]:
    """Token ids to keep (sorted), and how many of each kind. `counts` holds the arrays that `count` saves."""
    teacher_size = int(counts["teacher_size"])
    full, base = counts["full"], counts["base"]
    keyword_doc, listed = counts["keyword_doc"], counts["keyword_listed"]
    total = len(vocab)
    is_teacher = np.arange(total) < teacher_size
    single = np.array([len(token.removeprefix(META)) <= 1 for token in vocab]) & is_teacher
    core = single.copy()
    core[special] = True  # special tokens and the unknown token
    keyword = (keyword_doc >= keyword_min_docs) | listed
    score = np.where(is_teacher, np.maximum(full, base), full).astype(np.float64)

    fixed = core | keyword
    if fixed.sum() > size:
        raise ValueError(f"{int(fixed.sum()):,} core and keyword tokens exceed --size {size:,}; raise --keyword-min-docs.")
    rest = np.flatnonzero(~fixed)
    # Highest score first; ties (e.g. all zeros) keep teacher pieces before new entries, then lower ids.
    order = rest[np.lexsort((rest, ~is_teacher[rest], -score[rest]))]
    chosen = order[: size - int(fixed.sum())]
    keep = np.sort(np.concatenate([np.flatnonzero(fixed), chosen]))
    kept = np.zeros(total, dtype=bool)
    kept[keep] = True
    stats = {
        "size": int(len(keep)),
        "core_tokens": int(core.sum()),
        "keyword_tokens": int(keyword.sum()),
        "keyword_tokens_dropped": int(((keyword_doc >= 0) & ~kept).sum()),
        "teacher_kept": int(kept[:teacher_size].sum()),
        "teacher_dropped": int(teacher_size - kept[:teacher_size].sum()),
        "teacher_dropped_unused": int((~kept[:teacher_size] & (score[:teacher_size] == 0)).sum()),
        "new_kept": int(kept[teacher_size:].sum()),
        "new_dropped": int((total - teacher_size) - kept[teacher_size:].sum()),
        "min_kept_score": float(score[chosen].min()) if len(chosen) else None,
        "share_of_token_occurrences_kept": float(full[kept].sum() / max(full.sum(), 1)),
    }
    return keep, stats


def _remap_post_processor(node, new_id: np.ndarray) -> None:
    """Rewrite the token ids a post-processor names (TemplateProcessing special_tokens, BERT/RoBERTa cls/sep pairs,
    nested Sequence processors); raise if one of them would be dropped."""
    def remap(i: int) -> int:
        if new_id[i] < 0:
            raise ValueError(f"The post-processor uses token id {i}, which would be dropped.")
        return int(new_id[i])

    if isinstance(node, list):
        for item in node:
            _remap_post_processor(item, new_id)
    elif isinstance(node, dict):
        for token in (node.get("special_tokens") or {}).values():
            token["ids"] = [remap(i) for i in token.get("ids", [])]
        for key in ("cls", "sep"):
            if isinstance(node.get(key), list) and len(node[key]) == 2:
                node[key][1] = remap(node[key][1])
        _remap_post_processor(node.get("processors"), new_id)


def prune_tokenizer(tokenizer: dict, keep: np.ndarray) -> tuple[dict, dict]:
    """A copy of `tokenizer` (tokenizer.json as a dict) with only the vocab ids in `keep`, renumbered; and stats."""
    tokenizer = json.loads(json.dumps(tokenizer))
    vocab = tokenizer["model"]["vocab"]
    new_id = np.full(len(vocab), -1, dtype=np.int64)
    new_id[keep] = np.arange(len(keep))
    unk = tokenizer["model"].get("unk_id")
    if unk is not None and new_id[unk] < 0:
        raise ValueError("The unknown token would be dropped.")
    tokenizer["model"]["vocab"] = [vocab[i] for i in keep]
    if unk is not None:
        tokenizer["model"]["unk_id"] = int(new_id[unk])
    added = [{**token, "id": int(new_id[token["id"]])} for token in tokenizer["added_tokens"] if new_id[token["id"]] >= 0]
    dropped_special = [t["content"] for t in tokenizer["added_tokens"] if t["special"] and new_id[t["id"]] < 0]
    if dropped_special:
        raise ValueError(f"Special tokens would be dropped: {dropped_special}")
    stats = {"added_tokens": len(added), "added_tokens_dropped": len(tokenizer["added_tokens"]) - len(added)}
    tokenizer["added_tokens"] = added
    padding = tokenizer.get("padding")
    if isinstance(padding, dict) and "pad_id" in padding:
        padding["pad_id"] = int(new_id[padding["pad_id"]])
    _remap_post_processor(tokenizer.get("post_processor"), new_id)
    return tokenizer, stats


def prune(args: argparse.Namespace) -> int:
    from safetensors.numpy import load_file, save_file

    model_dir, out = Path(args.model_dir), Path(args.output)
    if out.exists():
        raise ValueError(f"{out} exists already.")
    counts = np.load(args.counts)
    tokenizer = _tokenizer_json(model_dir)
    vocab = tokenizer["model"]["vocab"]
    tensors = load_file(str(model_dir / "model.safetensors"))
    if tensors["embeddings"].shape[0] != len(vocab) or len(counts["full"]) != len(vocab):
        raise ValueError("Embeddings, tokenizer and counts disagree on the number of tokens (vocabulary-quantized "
                         "models are not supported).")
    if args.keyword_min_docs is None:
        args.keyword_min_docs = int(counts["keyword_min_docs"])
    unk = tokenizer["model"].get("unk_id")
    special = [token["id"] for token in tokenizer["added_tokens"] if token["special"]] + ([unk] if unk is not None else [])
    keep, stats = keep_ids([token for token, _ in vocab], counts, args.size, args.keyword_min_docs, special)
    pruned_tokenizer, tokenizer_stats = prune_tokenizer(tokenizer, keep)
    stats.update(tokenizer_stats)

    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    for path in model_dir.iterdir():
        if path.is_file() and path.name not in {"tokenizer.json", "model.safetensors"}:
            shutil.copy2(path, tmp / path.name)
        elif path.is_dir():
            shutil.copytree(path, tmp / path.name)
    (tmp / "tokenizer.json").write_text(json.dumps(pruned_tokenizer, ensure_ascii=False), encoding="utf-8")
    pruned = {name: (array[keep] if array.shape[:1] == (len(vocab),) else array) for name, array in tensors.items()}
    save_file(pruned, str(tmp / "model.safetensors"))
    stats.update(source=str(model_dir), keyword_min_docs=args.keyword_min_docs)
    (tmp / "pruning.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    tmp.rename(out)
    logger.info("Wrote %s: %s", out, stats)
    return 0


def _sample_texts(run_dir: Path, limit: int, seed: int) -> list[str]:
    """Test-split texts of the run (titles, descriptions, questions, search queries), raw and as lemmas."""
    import random

    from m2vtrain.config import load_config
    from m2vtrain.corpus import document_texts
    from m2vtrain.lemma import to_lemma_text
    from m2vtrain.pipeline import load_corpus
    from m2vtrain.split import split_train_test

    config = load_config(run_dir / "config.json")
    _, test_df = split_train_test(load_corpus(config).documents, config.test_fraction, config.seed)
    texts = [text for _, row in test_df.iterrows() for text in document_texts(row, 1200, True, True, True, True)]
    random.Random(seed).shuffle(texts)
    texts = texts[:limit]
    return texts + [to_lemma_text(text) for text in texts]


def _unknowns(model, encodings, texts: list[str], unk: int | None) -> int:
    """Unknown tokens: the unk id where it does not stand for its own text (model2vec can leave unk_id on a
    real token such as ".", so plain id counts would include every ordinary full stop)."""
    if unk is None:
        return 0
    own = model.tokenizer.id_to_token(unk).removeprefix(META)
    return sum(
        1
        for text, encoding in zip(texts, encodings)
        for i, (start, end) in zip(encoding.ids, encoding.offsets)
        if i == unk and text[start:end].strip() != own
    )


def _compare(original, unk_old: int | None, old_encodings, texts: list[str], pruned_dir: Path) -> dict:
    from model2vec import StaticModel

    pruned = StaticModel.from_pretrained(str(pruned_dir))
    unk_new = _tokenizer_json(pruned_dir)["model"].get("unk_id")
    new_encodings = pruned.tokenizer.encode_batch(texts, add_special_tokens=False)
    same = [i for i, (a, b) in enumerate(zip(old_encodings, new_encodings)) if a.tokens == b.tokens]
    result = {
        "texts": len(texts),
        "tokens_per_text_original": sum(len(e.ids) for e in old_encodings) / len(texts),
        "tokens_per_text_pruned": sum(len(e.ids) for e in new_encodings) / len(texts),
        "unk_original": _unknowns(original, old_encodings, texts, unk_old),
        "unk_pruned": _unknowns(pruned, new_encodings, texts, unk_new),
        "texts_tokenized_identically": len(same) / len(texts),
        "decode_errors": 0,
    }
    for encoding in new_encodings[:2000]:
        try:
            pruned.tokenizer.decode(encoding.ids)
        except Exception:  # noqa: BLE001
            result["decode_errors"] += 1
    sample = [texts[i] for i in same[:2000]]
    if sample:
        a, b = original.encode(sample), pruned.encode(sample)
        result["max_abs_diff_identical_texts"] = float(np.abs(a - b).max())
    changed = [texts[i] for i, (x, y) in enumerate(zip(old_encodings, new_encodings)) if x.tokens != y.tokens][:2000]
    if changed:
        a, b = original.encode(changed), pruned.encode(changed)
        cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12)
        result["mean_cosine_changed_texts"] = float(np.mean(cosine))
    result["ok"] = result["unk_pruned"] <= result["unk_original"] and result["decode_errors"] == 0 and (
        result.get("max_abs_diff_identical_texts", 0.0) < 1e-5)
    (pruned_dir / "pruning-check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info("Check %s: %s", pruned_dir, result)
    return result


def check(args: argparse.Namespace) -> int:
    """Compare each pruned model with the original on the same sample of test-split texts."""
    from model2vec import StaticModel

    original = StaticModel.from_pretrained(args.model_dir)
    unk_old = _tokenizer_json(Path(args.model_dir))["model"].get("unk_id")
    texts = _sample_texts(Path(args.run_dir), args.texts, 42)
    old_encodings = original.tokenizer.encode_batch(texts, add_special_tokens=False)
    results = [_compare(original, unk_old, old_encodings, texts, Path(path)) for path in args.pruned_dirs]
    return 0 if all(result["ok"] for result in results) else 1


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("count", help="count token ids over a run's training texts")
    c.add_argument("run_dir")
    c.add_argument("model_dir")
    c.add_argument("--output", required=True, help=".npz file (a .json summary is written beside it)")
    c.set_defaults(handler=count)
    p = commands.add_parser("prune", help="write a copy of the model with fewer tokens")
    p.add_argument("model_dir")
    p.add_argument("counts", help=".npz from `count`")
    p.add_argument("--size", type=int, required=True, help="tokens to keep")
    p.add_argument("--keyword-min-docs", type=int,
                   help="keep keywords of at least this many training documents; keyword-list terms are always kept "
                        "(default: the run's vocab.keyword_min_docs, i.e. every keyword the vocabulary was built with)")
    p.add_argument("--output", required=True, help="new model folder (must not exist)")
    p.set_defaults(handler=prune)
    k = commands.add_parser("check", help="compare a pruned model with the original on test-split texts")
    k.add_argument("model_dir")
    k.add_argument("run_dir")
    k.add_argument("pruned_dirs", nargs="+")
    k.add_argument("--texts", type=int, default=20_000)
    k.set_defaults(handler=check)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError) as error:
        logger.error("%s", error)
        return 1


if __name__ == "__main__":
    sys.exit(main())
