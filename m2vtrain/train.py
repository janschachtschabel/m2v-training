"""Model building steps: distillation, tokenlearn, pair fine-tuning and quantization (model2vec 0.10)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from model2vec import StaticModel
from model2vec.distill import distill_from_model
from model2vec.model import quantize_model
from model2vec.train import StaticModelForPairSimilarity, StaticModelForSimilarity

from m2vtrain.targets import TeacherOptions, load_transformer


@dataclass(frozen=True)
class TrainOptions:
    learning_rate: float = 1e-3
    max_epochs: int = -1  # -1: until early stopping
    # Counted in validation checks, not epochs: model2vec 0.10 validates about 4 times per epoch (every
    # quarter epoch, at least every 250 steps) and only counts a check as better if the loss drops by 0.001
    # (absolute). A small, slowly falling loss such as tokenlearn's (~0.17) therefore stops after ~1 epoch
    # without visible gain; `min_epochs` keeps it training.
    early_stopping_patience: int | None = 5
    min_epochs: int | None = None  # early stopping cannot end training before this many epochs
    batch_size: int | None = None  # None: model2vec picks one
    device: str = "auto"
    # Train the embedding table sparsely (only the rows of each batch's tokens get gradients and Adam updates)
    # and keep the best checkpoint in main memory, so large vocabularies fit on the GPU; see m2vtrain.sparse.
    # Off: model2vec's own dense trainer, unchanged.
    sparse_embeddings: bool = False
    # With sparse_embeddings: keep the Adam moments of the table in main memory; the GPU then only holds the
    # table itself (4 instead of 12 bytes per value), at the cost of copying the batch's rows every step.
    optimizer_states_on_cpu: bool = False

    def __post_init__(self) -> None:
        if self.max_epochs < 0 and self.early_stopping_patience is None:
            raise ValueError("max_epochs=-1 needs early_stopping_patience, otherwise training never stops.")
        if self.min_epochs is not None and self.min_epochs < 0:
            raise ValueError("min_epochs must be >= 0.")
        if self.min_epochs is not None and self.max_epochs >= 0 and self.min_epochs > self.max_epochs:
            raise ValueError("min_epochs must not exceed max_epochs.")
        if self.optimizer_states_on_cpu and not self.sparse_embeddings:
            raise ValueError("optimizer_states_on_cpu needs sparse_embeddings.")


def skip_duplicate_skeletoken_tokens() -> None:
    """Patch skeletoken's tokenizer building for model2vec 0.10 distillation.

    Two problems with skeletoken 0.6.1 make the vocabulary step unusably slow on a 250k-token vocabulary:

    * Adding a token that is already present raises `ValueError`. model2vec 0.10 collects the vocabulary once
      and adds it in one call. Adding a token also adds its BPE merge products, so a later explicit entry can
      already exist by then, although model2vec's snapshot of the vocabulary still says it does not. model2vec
      intends to skip such duplicates (it counts and logs them), so skipping is the compatible behavior.
      This aborted distillation on real German keywords ("ĠGefahrstoff").
    * `Vocabulary.add_token` rebuilt the set of all ids and `BPE.add_token` recomputed
      `all_merge_tokens - vocabulary` (including a full sort) for every single token, which is quadratic.
      Both are reduced to appending/updating only what the current token introduced.

    The result is identical to the original (same vocabulary, merges and token ids); it is only much faster.
    """
    from skeletoken.merges import Merges
    from skeletoken.models import BPE
    from skeletoken.vocabulary import Vocabulary

    if getattr(Vocabulary.add_token, "_m2vtrain_patched", False):
        return

    def add_token(self, token: str) -> None:
        # `remove_tokens` compacts ids to 0..n-1, so appending at `len(root)` never collides.
        if token in self.root:
            return
        self.root[token] = len(self.root)

    def bpe_add_token(self, token: str, is_added_token: bool = False) -> None:
        self.vocab.add_token(token)
        if is_added_token:
            return
        # `_add_merges_for_token` returns exactly the merge tokens that were new to this vocabulary, so adding
        # those is equivalent to the original `all_merge_tokens - vocabulary` (which was recomputed per token).
        for new_token in self.merges._add_merges_for_token(token):
            if new_token not in self.vocab.root:
                self.vocab.add_token(new_token)

    def merge(self, token: str) -> list[str]:
        # Local reference: pydantic resolves every `self._merge_index` access through its `__getattr__`, which
        # dominated the profile of this tight loop.
        chars = list(token)
        if len(chars) == 1:
            return chars
        merge_index = self._merge_index
        while True:
            lowest_idx = float("inf")
            merge_pair = ("", "")
            for index in range(len(chars) - 1):
                bigram = (chars[index], chars[index + 1])
                idx = merge_index.get(bigram)
                if idx is not None and idx < lowest_idx:
                    lowest_idx = idx
                    merge_pair = bigram
            if lowest_idx == float("inf"):
                break
            merged: list[str] = []
            index = 0
            while index < len(chars) - 1:
                if (chars[index], chars[index + 1]) == merge_pair:
                    merged.append("".join(merge_pair))
                    index += 1
                else:
                    merged.append(chars[index])
                index += 1
            if index < len(chars):
                merged.append(chars[index])
            chars = merged
        return chars

    add_token._m2vtrain_patched = True  # type: ignore[attr-defined]
    Vocabulary.add_token = add_token  # type: ignore[method-assign]
    BPE.add_token = bpe_add_token  # type: ignore[method-assign]
    Merges._merge = merge  # type: ignore[method-assign]


def distill_model(
    teacher: TeacherOptions, vocabulary: Sequence[str], pca_dims: int, sif_coefficient: float | None = 1e-4
) -> StaticModel:
    """Distill a float32 static model from the teacher, adding `vocabulary` to its tokenizer."""
    from transformers import AutoTokenizer

    skip_duplicate_skeletoken_tokens()
    tokenizer = AutoTokenizer.from_pretrained(teacher.model_name, trust_remote_code=teacher.trust_remote_code, use_fast=True)
    transformer = load_transformer(teacher)  # not distill(model_name=...): it loads remote-code teachers broken
    try:
        return distill_from_model(
            model=transformer,
            tokenizer=tokenizer,
            vocabulary=list(vocabulary),
            pca_dims=pca_dims,
            sif_coefficient=sif_coefficient,
            pooling=teacher.pooling,
            quantize_to="float32",
            device=teacher.torch_device,
        )
    finally:
        del transformer
        release_gpu_memory()


def release_gpu_memory() -> None:
    """Return memory cached by PyTorch to the driver.

    Without this the distillation teacher (~8-10 GB for a 4B model) stays reserved in the main process, and a
    teacher worker loaded onto the same GPU afterwards has to share what is left.
    """
    import gc

    gc.collect()
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is a dependency
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _fit_kwargs(options: TrainOptions, seed: int) -> dict:
    return {
        "random_seed": seed,
        "learning_rate": options.learning_rate,
        "max_epochs": options.max_epochs,
        "early_stopping_patience": options.early_stopping_patience,
        "min_epochs": options.min_epochs,
        "batch_size": options.batch_size,
        "device": options.device,
    }


def _trainer_class(dense: type, options: TrainOptions) -> type:
    """model2vec's trainer class, or its sparse variant from m2vtrain.sparse."""
    if not options.sparse_embeddings:
        return dense
    from m2vtrain.sparse import SparseStaticModelForPairSimilarity, SparseStaticModelForSimilarity

    return {
        StaticModelForSimilarity: SparseStaticModelForSimilarity,
        StaticModelForPairSimilarity: SparseStaticModelForPairSimilarity,
    }[dense]


def _configure(trainer, options: TrainOptions) -> None:
    if options.sparse_embeddings:
        trainer.optimizer_states_on_cpu = options.optimizer_states_on_cpu


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


_ALIGN_CHUNK_ROWS = 200_000


def _cross_covariance(
    model: StaticModel, texts: Sequence[str], targets: np.ndarray, chunk_rows: int = _ALIGN_CHUNK_ROWS
) -> np.ndarray:
    """Sum of unit(model vector) x unit(target) outer products, computed in chunks of texts.

    Encoding and normalizing all texts at once holds several full-size float32 copies (encodings, their
    normalized copy, the normalized targets and the temporaries of the norms): about 150 GB for 15 million
    texts at 512 dimensions. Per chunk only one chunk of each is alive; the result is the same matrix.
    """
    total = np.zeros((model.dim, targets.shape[1]), dtype=np.float64)
    for start in range(0, len(texts), chunk_rows):
        encoded = _unit(np.asarray(model.encode(list(texts[start : start + chunk_rows])), dtype=np.float32))
        wanted = _unit(np.asarray(targets[start : start + chunk_rows], dtype=np.float32))
        total += encoded.T @ wanted
    return total


def align_to_targets(model: StaticModel, texts: Sequence[str], targets: np.ndarray) -> StaticModel:
    """Rotate all token vectors into the target basis (orthogonal Procrustes).

    The distilled vectors live in a PCA basis of token outputs, the targets in a PCA basis of document
    embeddings. Training only moves tokens that occur in the training texts, so without this rotation unseen
    tokens would stay in the old basis. A rotation keeps vector norms, i.e. the SIF weighting.
    """
    u, _, vt = np.linalg.svd(_cross_covariance(model, texts, targets))
    return StaticModel(
        vectors=(model.embedding @ (u @ vt)).astype(np.float32),
        tokenizer=model.tokenizer,
        config=model.config,
        normalize=model.normalize,
        base_model_name=model.base_model_name,
        language=model.language,
    )


def tokenlearn(
    model: StaticModel, texts: Sequence[str], targets: np.ndarray, options: TrainOptions, seed: int = 42
) -> StaticModel:
    """Align the model to the target basis, then train token vectors and per-token weights so that mean-pooled
    texts match the teacher targets.

    No head (`n_layers=0`), so the result is again a plain static model. `freeze_weights=False` learns
    per-token weights on top of the SIF-scaled vectors.

    :raises ValueError: if the target dimension differs from the model dimension (a head would be needed).
    """
    if targets.shape[1] != model.dim:
        raise ValueError(f"Targets have {targets.shape[1]} dimensions, the model has {model.dim} dimensions.")
    aligned = align_to_targets(model, texts, targets)
    trainer = _trainer_class(StaticModelForSimilarity, options).from_static_model(
        model=aligned, n_layers=0, out_dim=aligned.dim, freeze_weights=False
    )
    _configure(trainer, options)
    trainer.fit(list(texts), targets, **_fit_kwargs(options, seed))
    return trainer.to_static_model()


def pair_finetune(
    model: StaticModel, anchors: Sequence[str], positives: Sequence[str], options: TrainOptions, seed: int = 42
) -> StaticModel:
    """Contrastive (InfoNCE, in-batch negatives) fine-tuning on (anchor, positive) pairs."""
    trainer = _trainer_class(StaticModelForPairSimilarity, options).from_static_model(
        model=model, n_layers=0, freeze_weights=False
    )
    _configure(trainer, options)
    trainer.fit(list(anchors), list(positives), **_fit_kwargs(options, seed))
    return trainer.to_static_model()


def finalize(model: StaticModel, quantize_to: str = "float16", vocabulary_quantization: int | None = None) -> StaticModel:
    """Quantize embeddings (and optionally cluster the vocabulary) for the published model."""
    return quantize_model(model, vocabulary_quantization=vocabulary_quantization, quantize_to=quantize_to)
