import numpy as np
import pytest
import torch
from model2vec import StaticModel
from tokenizers import Tokenizer, models, pre_tokenizers

from m2vtrain.sparse import (
    RowAdam,
    SparseStaticModelForSimilarity,
    estimate_training_memory,
    max_tokens_for_gpu,
    training_mode,
)
from m2vtrain.train import TrainOptions, pair_finetune, tokenlearn

WORDS = [f"w{i}" for i in range(12)]


def _static_model(n_words: int = len(WORDS), dims: int = 8, seed: int = 0) -> StaticModel:
    vocab = {"[UNK]": 0, **{f"w{i}": i + 1 for i in range(n_words)}}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    vectors = np.random.RandomState(seed).randn(len(vocab), dims).astype(np.float32)
    return StaticModel(vectors=vectors, tokenizer=tokenizer, normalize=True)


def _texts_with_every_word(n: int, seed: int = 0) -> list[str]:
    """Every text holds every word (with varying counts), so every batch touches every row of the table."""
    rng = np.random.RandomState(seed)
    texts = []
    for _ in range(n):
        words = WORDS + list(rng.choice(WORDS, rng.randint(1, 8)))
        rng.shuffle(words)
        texts.append(" ".join(words))
    return texts


def _train(sparse: bool, cpu_states: bool = False, **kwargs):
    model = _static_model()
    texts = _texts_with_every_word(120)
    targets = np.random.RandomState(3).randn(len(texts), 8).astype(np.float32)
    settings = {"max_epochs": 4, "device": "cpu", "early_stopping_patience": None, "batch_size": 16, **kwargs}
    options = TrainOptions(sparse_embeddings=sparse, optimizer_states_on_cpu=cpu_states, **settings)
    return tokenlearn(model, texts, targets, options)


def test_sparse_training_equals_dense_training_when_every_batch_has_every_token():
    dense = _train(sparse=False)
    sparse = _train(sparse=True)
    sparse_cpu = _train(sparse=True, cpu_states=True)

    assert not np.allclose(dense.embedding, _static_model().embedding, atol=1e-3)  # it did train
    np.testing.assert_allclose(sparse.embedding, dense.embedding, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sparse_cpu.embedding, dense.embedding, rtol=1e-5, atol=1e-6)


def test_sparse_training_equals_dense_with_early_stopping_and_min_epochs():
    """The copied loop keeps model2vec's validation, early stopping and best-checkpoint behavior."""
    settings = {"max_epochs": 60, "early_stopping_patience": 1, "min_epochs": 2, "learning_rate": 0.3}
    dense = _train(sparse=False, **settings)
    sparse = _train(sparse=True, **settings)
    np.testing.assert_allclose(sparse.embedding, dense.embedding, rtol=1e-5, atol=1e-6)
    # Early stopping ends this run after 3 epochs; without it all 60 epochs run and the best checkpoint is
    # restored. Both loops must agree on both paths.
    settings["early_stopping_patience"] = None
    np.testing.assert_allclose(_train(sparse=True, **settings).embedding, dense.embedding, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(_train(sparse=False, **settings).embedding, dense.embedding, rtol=1e-5, atol=1e-6)


def test_row_adam_equals_adam_for_dense_parameters():
    torch.manual_seed(0)
    start = torch.randn(5, 3)
    a, b = torch.nn.Parameter(start.clone()), torch.nn.Parameter(start.clone())
    adam, row_adam = torch.optim.Adam([a], lr=0.01), RowAdam([b], lr=0.01)
    for step in range(20):
        grad = torch.randn(5, 3)
        for param, optimizer in ((a, adam), (b, row_adam)):
            optimizer.zero_grad()
            param.grad = grad.clone()
            optimizer.step()
    torch.testing.assert_close(a, b)


def test_row_adam_updates_only_the_rows_of_the_sparse_gradient():
    table = torch.nn.EmbeddingBag(10, 4, mode="sum", sparse=True)
    before = table.weight.detach().clone()
    optimizer = RowAdam(table.parameters(), lr=0.1, state_device="cpu")
    for _ in range(3):
        optimizer.zero_grad()
        table(torch.tensor([1, 3, 3]), torch.tensor([0])).sum().backward()
        assert table.weight.grad.is_sparse
        optimizer.step()

    changed = (table.weight.detach() != before).any(dim=1)
    assert changed.tolist() == [i in (1, 3) for i in range(10)]
    assert optimizer.state[table.weight]["exp_avg"].device.type == "cpu"


def test_sparse_training_leaves_unseen_tokens_unchanged():
    model = _static_model(n_words=40)
    texts = _texts_with_every_word(60)  # only w0..w11 occur
    targets = np.random.RandomState(1).randn(len(texts), 8).astype(np.float32)
    options = TrainOptions(max_epochs=3, device="cpu", early_stopping_patience=None, sparse_embeddings=True)
    trained = tokenlearn(model, texts, targets, options)
    aligned_unseen = trained.embedding[13:]  # ids 13..40 = w12..w39, never trained (only rotated by the alignment)

    from m2vtrain.train import align_to_targets

    np.testing.assert_allclose(aligned_unseen, align_to_targets(model, texts, targets).embedding[13:], rtol=1e-5, atol=1e-6)


def test_sparse_tokenlearn_moves_embeddings_towards_targets():
    model = _static_model(n_words=40)
    rng = np.random.RandomState(0)
    texts = [" ".join(rng.choice([f"w{i}" for i in range(40)], 5)) for _ in range(200)]
    targets = rng.randn(len(texts), 8).astype(np.float32)

    def mean_cosine(m):
        encoded = m.encode(texts)
        return float(np.mean(np.sum(encoded * targets, axis=1) / np.linalg.norm(encoded, axis=1) / np.linalg.norm(targets, axis=1)))

    options = TrainOptions(max_epochs=20, device="cpu", early_stopping_patience=None, sparse_embeddings=True)
    dense = tokenlearn(model, texts, targets, TrainOptions(max_epochs=20, device="cpu", early_stopping_patience=None))
    sparse = tokenlearn(model, texts, targets, options)
    assert mean_cosine(sparse) > mean_cosine(model) + 0.1
    assert mean_cosine(sparse) == pytest.approx(mean_cosine(dense), abs=0.05)


def test_sparse_pair_finetune_brings_pairs_closer():
    model = _static_model(n_words=40)
    anchors, positives = ["w1 w2", "w3 w4", "w5 w6"] * 20, ["w7 w8", "w9 w10", "w11 w12"] * 20

    def pair_similarity(m) -> float:
        a, b = m.encode(anchors[:3]), m.encode(positives[:3])
        return float(np.mean(np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))

    options = TrainOptions(
        max_epochs=10, device="cpu", early_stopping_patience=None, learning_rate=0.05,
        sparse_embeddings=True, optimizer_states_on_cpu=True,
    )
    assert pair_similarity(pair_finetune(model, anchors, positives, options)) > pair_similarity(model) + 0.1


def test_sparse_trainer_builds_sparse_embeddings():
    trainer = SparseStaticModelForSimilarity.from_static_model(model=_static_model(), n_layers=0, out_dim=8)
    assert trainer.embeddings.sparse


def test_cpu_states_need_sparse_embeddings():
    with pytest.raises(ValueError, match="sparse_embeddings"):
        TrainOptions(optimizer_states_on_cpu=True)


def test_config_reads_the_sparse_options():
    from m2vtrain.config import RunConfig

    config = RunConfig.from_dict(
        {
            "name": "x",
            "data_files": ["a.csv"],
            "tokenlearn": {"train": {"sparse_embeddings": True, "optimizer_states_on_cpu": True}},
        }
    )
    assert config.tokenlearn.train.sparse_embeddings and config.tokenlearn.train.optimizer_states_on_cpu
    assert not config.pairs.train.sparse_embeddings


def test_memory_estimate_matches_the_measured_dense_runs():
    # Measured on the RTX 5060 Ti with the dense trainer: 7.7 GB (539k x 512) and 15.2 GB (638k x 1024).
    assert estimate_training_memory(539_000, 512).gpu_gb == pytest.approx(7.7, abs=0.1)
    assert estimate_training_memory(638_000, 1024).gpu_gb == pytest.approx(15.2, abs=0.1)


def test_sparse_modes_fit_far_more_tokens():
    dense, sparse, sparse_cpu = (max_tokens_for_gpu(16, 512, mode) for mode in ("dense", "sparse", "sparse_cpu"))
    assert sparse > 1.6 * dense
    assert sparse_cpu > 4.5 * dense
    assert estimate_training_memory(sparse_cpu, 512, "sparse_cpu").gpu_gb <= 16
    assert training_mode(False, False) == "dense" and training_mode(True, True) == "sparse_cpu"
    with pytest.raises(ValueError):
        estimate_training_memory(10, 8, "nope")


def test_memory_command_prints_the_table(capsys):
    from m2vtrain.cli import main

    assert main(["memory", "--dims", "512", "--tokens", "1000000"]) == 0
    out = capsys.readouterr().out
    assert "| 512 | 1,000,000 |" in out and "512 dims: dense" in out


def test_prepare_report_lists_training_memory():
    from m2vtrain.plan import report_markdown

    report = {
        "name": "x", "documents": 1, "train_documents": 1, "test_documents": 0, "pairs": 0, "pairs_before_cap": 0,
        "training_gpu_gb": {"tokenlearn": {"mode": "sparse", "gb": 8.4}, "pairs": {"mode": "dense", "gb": 12.5}},
    }
    assert "tokenlearn 8.4 GB (sparse), pairs 12.5 GB (dense)" in report_markdown([report])
