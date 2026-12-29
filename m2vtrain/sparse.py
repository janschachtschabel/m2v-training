"""Sparse training of the embedding table, so the vocabulary is not limited by GPU memory.

model2vec 0.10 trains the whole table densely: every step it holds a full-size gradient and both full-size
Adam states on the GPU and keeps the best checkpoint there as well. That is about 20 bytes per value
(`vocabulary x dims`), so a 16 GB card stops at roughly 1.3 million tokens at 512 dimensions and half that at
1024 dimensions.

With `sparse_embeddings` the table is an `EmbeddingBag(sparse=True)`: a step only produces gradients for the
rows of the tokens in the batch, and a lazy Adam (`RowAdam`) updates only those rows. Its moments can live in
main memory (`optimizer_states_on_cpu`); then the GPU only holds the table itself (4 bytes per value) plus the
rows of one batch. The best checkpoint is always copied to main memory.

Lazy Adam is exactly Adam for every row that occurs in a step. A row that does not occur is left alone, where
dense Adam would still move it a little with its decaying momentum. So results equal dense training when every
batch contains every token (tested), and stay close otherwise. Tokens that never occur in the training texts
are left unchanged in both.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass

import torch
from model2vec.train import StaticModelForPairSimilarity, StaticModelForSimilarity
from model2vec.train.trainer import (
    _TRAIN_METRICS_WINDOW,
    EarlyStopper,
    MetricsFn,
    _resolve_max_epochs,
    _run_validation,
    _step_plateau_scheduler,
    default_metrics,
    resolve_device,
)
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


class RowAdam(torch.optim.Optimizer):
    """Adam that updates only the rows of a sparse gradient (lazy Adam), and plain Adam for dense gradients.

    The arithmetic per updated value is the one of `torch.optim.Adam` (no weight decay, no amsgrad), including
    the bias correction with the parameter's step count, so dense parameters train exactly as with Adam.

    :param state_device: where the moments of parameters with sparse gradients are kept, e.g. "cpu" to keep
        them out of GPU memory. None keeps them next to the parameter. Dense parameters (the token weights, a
        head) always keep their states on their own device; they are small.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        state_device: str | torch.device | None = None,
    ) -> None:
        if lr < 0 or eps < 0 or not (0 <= betas[0] < 1 and 0 <= betas[1] < 1):
            raise ValueError(f"Invalid RowAdam settings: lr={lr}, betas={betas}, eps={eps}.")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})
        self.state_device = torch.device(state_device) if state_device is not None else None

    def _moments(self, param: torch.Tensor, sparse: bool) -> dict:
        state = self.state[param]
        if not state:
            device = self.state_device if sparse and self.state_device is not None else param.device
            state["step"] = 0
            state["exp_avg"] = torch.zeros(param.shape, dtype=param.dtype, device=device)
            state["exp_avg_sq"] = torch.zeros(param.shape, dtype=param.dtype, device=device)
        return state

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                state = self._moments(param, grad.is_sparse)
                state["step"] += 1
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2_sqrt = math.sqrt(1 - beta2 ** state["step"])
                step_size = group["lr"] / bias_correction1
                if grad.is_sparse:
                    self._sparse_update(param, grad, state, beta1, beta2, group["eps"], step_size, bias_correction2_sqrt)
                else:
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    exp_avg.lerp_(grad, 1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(group["eps"])
                    param.addcdiv_(exp_avg, denom, value=-step_size)
        return loss

    @staticmethod
    def _sparse_update(param, grad, state, beta1, beta2, eps, step_size, bias_correction2_sqrt) -> None:
        grad = grad.coalesce()  # sums repeated tokens of the batch, like the dense gradient does
        rows, values = grad.indices()[0], grad.values()
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        state_rows = rows.to(exp_avg.device)
        values = values.to(exp_avg.device)
        row_avg = exp_avg.index_select(0, state_rows).lerp_(values, 1 - beta1)
        row_avg_sq = exp_avg_sq.index_select(0, state_rows).mul_(beta2).addcmul_(values, values, value=1 - beta2)
        exp_avg.index_copy_(0, state_rows, row_avg)
        exp_avg_sq.index_copy_(0, state_rows, row_avg_sq)
        update = row_avg.div_(row_avg_sq.sqrt_().div_(bias_correction2_sqrt).add_(eps)).mul_(-step_size)
        param.index_add_(0, rows, update.to(param.device))


class _SparseEmbeddingsMixin:
    """Build the table with sparse gradients and train with `run_sparse_training_loop`."""

    optimizer_states_on_cpu: bool = False

    def construct_embeddings(self) -> nn.EmbeddingBag:
        mode = "sum" if self._has_weights else "mean"
        return nn.EmbeddingBag.from_pretrained(self.vectors.clone(), freeze=self.freeze, mode=mode, sparse=True)

    def _train(
        self,
        loss_function: nn.Module,
        learning_rate: float,
        train_dataset,
        val_dataset,
        batch_size: int,
        early_stopping_patience: int | None,
        min_epochs: int | None,
        max_epochs: int | None,
        device: str,
        validation_steps: int | None,
        compute_metrics: MetricsFn = default_metrics,
        token_dropout: float = 0.0,
    ) -> None:
        # Same as model2vec 0.10 `BaseFinetuneable._train`, with the sparse loop.
        if not 0.0 <= token_dropout < 1.0:
            raise ValueError("token_dropout must be in the range [0, 1).")
        self.token_dropout = token_dropout
        val_check_interval, check_val_every_epoch = self._determine_val_check_interval(
            validation_steps, len(train_dataset), batch_size
        )
        state_dict = run_sparse_training_loop(
            model=self,
            loss_function=loss_function,
            learning_rate=learning_rate,
            val_metric=self.val_metric,
            early_stopping_direction=self.early_stopping_direction,
            train_loader=train_dataset.to_dataloader(shuffle=True, batch_size=batch_size),
            val_loader=val_dataset.to_dataloader(shuffle=False, batch_size=batch_size),
            early_stopping_patience=early_stopping_patience,
            min_epochs=min_epochs,
            max_epochs=max_epochs,
            device=resolve_device(device),
            val_check_interval=val_check_interval,
            check_val_every_epoch=check_val_every_epoch,
            compute_metrics=compute_metrics,
            optimizer_states_on_cpu=self.optimizer_states_on_cpu,
        )
        self.load_state_dict(state_dict)
        self.to("cpu")
        self.eval()


class SparseStaticModelForSimilarity(_SparseEmbeddingsMixin, StaticModelForSimilarity):
    """`StaticModelForSimilarity` (tokenlearn) with a sparsely trained embedding table."""


class SparseStaticModelForPairSimilarity(_SparseEmbeddingsMixin, StaticModelForPairSimilarity):
    """`StaticModelForPairSimilarity` (pair training) with a sparsely trained embedding table."""


class _CpuCheckpoint:
    """The best state dict, kept in main memory in buffers that are allocated once and then overwritten."""

    def __init__(self, model: nn.Module) -> None:
        self.tensors = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}

    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            self.tensors[key].copy_(value.detach())


def run_sparse_training_loop(  # noqa: C901 - mirrors model2vec's loop step by step
    model: nn.Module,
    loss_function: nn.Module,
    learning_rate: float,
    val_metric: str,
    early_stopping_direction: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    early_stopping_patience: int | None,
    min_epochs: int | None,
    max_epochs: int | None,
    device: torch.device,
    val_check_interval: int | None,
    check_val_every_epoch: int | None,
    compute_metrics: MetricsFn = default_metrics,
    optimizer_states_on_cpu: bool = False,
) -> dict[str, torch.Tensor]:
    """model2vec 0.10's `run_training_loop` with `RowAdam` and the best checkpoint in main memory.

    Validation cadence, early stopping, `min_epochs`, the learning-rate schedule and the returned best state
    are the same as in model2vec; only the optimizer and where the checkpoint lives differ.
    """
    model.to(device)
    loss_function.to(device)

    optimizer = RowAdam(model.parameters(), lr=learning_rate, state_device="cpu" if optimizer_states_on_cpu else None)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6, threshold=0.03, threshold_mode="rel"
    )
    early_stopper = (
        EarlyStopper(mode=early_stopping_direction, patience=early_stopping_patience)
        if early_stopping_patience is not None
        else None
    )
    max_epochs = _resolve_max_epochs(max_epochs)

    best_checkpoint = _CpuCheckpoint(model)
    best_val_metric = float("inf") if early_stopping_direction == "min" else float("-inf")
    current_epoch = 0
    global_step = 0
    postfix: dict[str, str] = {}
    train_metric_windows: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=_TRAIN_METRICS_WINDOW))
    latest_val_loss: float | None = None

    def validate_and_checkpoint() -> bool:
        nonlocal best_val_metric, latest_val_loss
        metrics = _run_validation(model, loss_function, compute_metrics, val_loader, device)
        latest_val_loss = metrics["val_loss"]
        current = metrics[val_metric]
        improved = current < best_val_metric if early_stopping_direction == "min" else current > best_val_metric
        if improved:
            best_val_metric = current
            best_checkpoint.update(model)
        postfix.update({key: f"{value:.4f}" for key, value in metrics.items()})
        if early_stopper is None:
            return False
        return early_stopper.step(metrics[val_metric])

    while True:
        with tqdm(train_loader, desc=f"Epoch {current_epoch + 1}", unit="step") as pbar:
            for x, y in pbar:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                head_out = model(x)
                loss = loss_function(head_out, y)
                loss.backward()
                optimizer.step()
                global_step += 1

                with torch.no_grad():
                    train_metrics = compute_metrics(head_out, y, loss)
                for key, value in train_metrics.items():
                    train_metric_windows[f"train_{key}"].append(value)
                for key, window in train_metric_windows.items():
                    postfix[key] = f"{sum(window) / len(window):.4f}"
                pbar.set_postfix(postfix)

                if val_check_interval is not None and global_step % val_check_interval == 0:
                    should_stop = validate_and_checkpoint()
                    pbar.set_postfix(postfix)
                    if should_stop and (min_epochs is None or current_epoch >= min_epochs):
                        return best_checkpoint.tensors

            current_epoch += 1

            if check_val_every_epoch is not None and current_epoch % check_val_every_epoch == 0:
                should_stop = validate_and_checkpoint()
                pbar.set_postfix(postfix)
                if should_stop and (min_epochs is None or current_epoch >= min_epochs):
                    return best_checkpoint.tensors

            _step_plateau_scheduler(scheduler, latest_val_loss)

            if current_epoch >= max_epochs:
                return best_checkpoint.tensors


# --- memory estimate -------------------------------------------------------------------------------------------

GB = 1e9  # decimal, as in the measurements below
# CUDA context, the batch's activations and the gradient rows of one batch, measured on an RTX 5060 Ti with the
# dense trainer (Dec 2026: 7.7 GB at 539k tokens x 512 dims, 15.2 GB at 638k x 1024 = 20 B/value + ~2.2 GB).
DEFAULT_OVERHEAD_GB = 2.2

# Bytes per value of the table on the GPU and in main memory during training.
_GPU_BYTES = {"dense": 20, "sparse": 12, "sparse_cpu": 4}  # dense: table, gradient, 2 Adam moments, checkpoint
_RAM_BYTES = {"dense": 8, "sparse": 12, "sparse_cpu": 20}  # vectors copies (+ checkpoint, + moments on CPU)
# Per token (not per value): token weight with gradient and 2 moments (16 B) and the int64 token mapping.
_PER_TOKEN_BYTES = 24


@dataclass(frozen=True)
class MemoryEstimate:
    mode: str
    tokens: int
    dims: int
    gpu_gb: float
    ram_gb: float


def training_mode(sparse_embeddings: bool, optimizer_states_on_cpu: bool) -> str:
    if not sparse_embeddings:
        return "dense"
    return "sparse_cpu" if optimizer_states_on_cpu else "sparse"


def estimate_training_memory(
    tokens: int, dims: int, mode: str = "dense", overhead_gb: float = DEFAULT_OVERHEAD_GB
) -> MemoryEstimate:
    """Rough GPU and extra main memory of tokenlearn or pair training for a table of `tokens x dims`.

    GPU: the dense trainer holds table, gradient, two Adam moments and the best checkpoint (20 B/value; for a
    moment while a new checkpoint is copied 24 B); sparse keeps table and moments (12 B); sparse with moments in
    main memory only the table (4 B). Main memory: the model's own copies of the vectors (the static model and
    the trainer's start vectors, 8 B), plus the checkpoint (4 B) for sparse, plus the moments (8 B) on CPU.
    Not included: the training texts and targets in main memory, which do not depend on the vocabulary.
    """
    if mode not in _GPU_BYTES:
        raise ValueError(f"Unknown mode {mode!r}; use one of {sorted(_GPU_BYTES)}.")
    values = tokens * dims
    gpu = (values * _GPU_BYTES[mode] + tokens * _PER_TOKEN_BYTES) / GB + overhead_gb
    ram = values * _RAM_BYTES[mode] / GB
    return MemoryEstimate(mode=mode, tokens=tokens, dims=dims, gpu_gb=round(gpu, 2), ram_gb=round(ram, 2))


def max_tokens_for_gpu(gpu_gb: float, dims: int, mode: str = "dense", overhead_gb: float = DEFAULT_OVERHEAD_GB) -> int:
    """Largest vocabulary (all tokens: teacher tokenizer plus added entries) that fits `gpu_gb` of GPU memory."""
    if mode not in _GPU_BYTES:
        raise ValueError(f"Unknown mode {mode!r}; use one of {sorted(_GPU_BYTES)}.")
    free = (gpu_gb - overhead_gb) * GB
    return max(int(free // (dims * _GPU_BYTES[mode] + _PER_TOKEN_BYTES)), 0)


MODES = tuple(_GPU_BYTES)


def memory_table(dims: list[int], tokens: list[int], gpu_gb: float = 16.0, overhead_gb: float = DEFAULT_OVERHEAD_GB) -> str:
    """Markdown table: estimated GPU / extra main memory per mode for each vocabulary size, and what fits."""
    lines = [
        f"GPU memory in tokenlearn and pair training (estimate, {overhead_gb} GB fixed overhead); "
        "tokens = teacher tokenizer + added vocabulary.",
        "",
        "| dims | tokens | dense GPU | sparse GPU | sparse_cpu GPU | sparse_cpu RAM for the table |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for dim in dims:
        for count in tokens:
            row = {mode: estimate_training_memory(count, dim, mode, overhead_gb) for mode in MODES}
            cells = [
                f"{row[mode].gpu_gb:.1f} GB" + ("" if row[mode].gpu_gb <= gpu_gb else " ✗") for mode in MODES
            ]
            lines.append(f"| {dim} | {count:,} | " + " | ".join(cells) + f" | {row['sparse_cpu'].ram_gb:.1f} GB |")
    lines += ["", f"Largest vocabulary on {gpu_gb:g} GB:", ""]
    for dim in dims:
        fits = ", ".join(f"{mode} {max_tokens_for_gpu(gpu_gb, dim, mode, overhead_gb):,}" for mode in MODES)
        lines.append(f"- {dim} dims: {fits}")
    return "\n".join(lines)
