"""Teacher sentence embeddings used as tokenlearn targets (cached on disk per text) and their PCA reduction."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

Progress = Callable[[int, int], None]
DEFAULT_CHUNK_SIZE = 4096
_CACHE_FORMAT = "v3"  # v3: remote-code teachers with restored buffers, float32 on the CPU
POOLING_MODES = ("mean", "last", "first", "pooler")
DTYPES = ("auto", "float32", "float16", "bfloat16")
CACHE_DTYPES = ("float32", "float16")
_STORE_FORMAT = "store-v1"
_DIGEST_BYTES = 16
_PCA_CHUNK_ROWS = 65_536


@dataclass(frozen=True)
class TeacherOptions:
    """The sentence-transformer teacher.

    `pooling` is only used for distillation (model2vec's per-token forward pass: "mean", "last" for decoder
    models such as Qwen3-Embedding, "first" for CLS models, "pooler"); target embeddings use the teacher's own
    Sentence Transformers pooling. `document_prefix` is prepended to every text, e.g. "passage: " for e5 models.
    `max_seq_length` caps the teacher's input in tokens (None: the model's own limit; long inputs cost memory
    quadratically). `device` None or "auto" picks the best available device. `devices` (e.g. ["cuda:0",
    "cuda:1"]) computes the target embeddings on several GPUs at once, one teacher copy per GPU; distillation and
    the teacher evaluation still use `device`. `dtype` "auto" means float32 on
    the CPU and the stored precision on a GPU; "bfloat16"/"float16" halve memory and time on a GPU.
    `query_prefix` is only used when the teacher itself is evaluated (e.g. "query: " for arctic-embed and e5).
    `cache_dtype` "float16" halves the disk space of cached embeddings and the memory of a run's targets (the
    targets are PCA-reduced anyway); it is part of the cache key.
    """

    model_name: str
    pooling: str = "mean"
    trust_remote_code: bool = False
    document_prefix: str = ""
    batch_size: int = 64
    device: str | None = None
    max_seq_length: int | None = None
    dtype: str = "auto"
    devices: tuple[str, ...] = ()
    query_prefix: str = ""
    cache_dtype: str = "float32"

    def __post_init__(self) -> None:
        object.__setattr__(self, "devices", tuple(str(device) for device in self.devices))
        if len(set(self.devices)) != len(self.devices):
            raise ValueError(f"teacher.devices must not repeat a device, got {list(self.devices)}.")
        if self.cache_dtype not in CACHE_DTYPES:
            raise ValueError(f"teacher.cache_dtype must be one of {list(CACHE_DTYPES)}, got {self.cache_dtype!r}.")
        if self.dtype not in DTYPES:
            raise ValueError(f"teacher.dtype must be one of {list(DTYPES)}, got {self.dtype!r}.")
        if self.pooling not in POOLING_MODES:
            raise ValueError(f"teacher.pooling must be one of {list(POOLING_MODES)}, got {self.pooling!r}.")
        if self.max_seq_length is not None and self.max_seq_length < 8:
            raise ValueError(f"teacher.max_seq_length must be at least 8 (or null), got {self.max_seq_length}.")
        if self.batch_size < 1:
            raise ValueError(f"teacher.batch_size must be at least 1, got {self.batch_size}.")

    @property
    def torch_device(self) -> str | None:
        return None if self.device in (None, "auto") else self.device


def _local_fingerprint(model_name: str) -> str:
    """Size and mtime of a local teacher's files, so retrained local weights don't reuse stale targets.

    simplify: Hub models are keyed by name only; a new Hub revision of the same name reuses the cache.
    """
    path = Path(model_name)
    if not path.is_dir():
        return ""
    files = sorted(p for p in path.rglob("*") if p.is_file())
    return ";".join(f"{p.relative_to(path)}:{p.stat().st_size}:{p.stat().st_mtime_ns}" for p in files)


def _teacher_header(options: TeacherOptions) -> list[str]:
    """Everything about the teacher that changes its embeddings."""
    header = [_CACHE_FORMAT, options.model_name, _local_fingerprint(options.model_name), options.document_prefix]
    if options.max_seq_length is not None:  # only when set, so caches of earlier runs stay valid
        header.append(f"max_seq_length={options.max_seq_length}")
    if options.dtype != "auto":
        header.append(f"dtype={options.dtype}")
    return header


def _cache_key(texts: Sequence[str], options: TeacherOptions) -> str:
    """Key of the whole-list cache file of earlier versions (still read, no longer written)."""
    digest = hashlib.sha256()
    digest.update("\x00".join(_teacher_header(options)).encode("utf-8"))
    for text in texts:
        digest.update(b"\x00")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def store_dir(cache_dir: Path, options: TeacherOptions) -> Path:
    """Folder of the per-text embedding store of one teacher setup (model, prefix, length, dtypes)."""
    header = [_STORE_FORMAT, *_teacher_header(options), f"cache_dtype={options.cache_dtype}"]
    key = hashlib.sha256("\x00".join(header).encode("utf-8")).hexdigest()[:20]
    return Path(cache_dir) / f"store-{key}"


def text_digests(texts: Sequence[str]) -> np.ndarray:
    """A 16-byte digest per text (numpy bytes array), the key of a text in the embedding store."""
    out = np.empty(len(texts), dtype=f"S{_DIGEST_BYTES}")
    for index, text in enumerate(texts):
        out[index] = hashlib.blake2b(text.encode("utf-8"), digest_size=_DIGEST_BYTES).digest()
    return out


class EmbeddingStore:
    """Teacher embeddings on disk, one row per distinct text, so every run and every model variant that uses a
    text shares its embedding, whatever the rest of its texts.

    The store is a folder of parts: `<name>.npy` (vectors) and `<name>.keys.npy` (the texts' digests). A part is
    written atomically once its texts are encoded, so an interrupted run loses at most the part in progress and
    two processes never write the same file.
    """

    def __init__(self, folder: Path, options: TeacherOptions):
        self.folder = Path(folder)
        self.options = options
        self._parts: list[str] = []
        self._keys = np.empty(0, dtype=f"S{_DIGEST_BYTES}")
        self._part_of = np.empty(0, dtype=np.int32)
        self._row_of = np.empty(0, dtype=np.int64)
        self.reload()

    def reload(self) -> None:
        """Read the keys of all finished parts (also those other processes wrote meanwhile)."""
        keys, parts, rows = [], [], []
        self._parts = []
        for keys_file in sorted(self.folder.glob("*.keys.npy")) if self.folder.is_dir() else []:
            name = keys_file.name[: -len(".keys.npy")]
            if not (self.folder / f"{name}.npy").is_file():
                continue
            part_keys = np.load(keys_file)
            parts.append(np.full(len(part_keys), len(self._parts), dtype=np.int32))
            rows.append(np.arange(len(part_keys), dtype=np.int64))
            keys.append(part_keys)
            self._parts.append(name)
        if not keys:
            return
        all_keys = np.concatenate(keys)
        order = np.argsort(all_keys, kind="stable")
        self._keys = all_keys[order]
        self._part_of = np.concatenate(parts)[order]
        self._row_of = np.concatenate(rows)[order]

    def __len__(self) -> int:
        return len(self._keys)

    @property
    def dim(self) -> int:
        """Embedding width (0 for an empty store)."""
        if not self._parts:
            return 0
        return int(np.load(self.folder / f"{self._parts[0]}.npy", mmap_mode="r").shape[1])

    def lookup(self, digests: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(found mask, part index, row) per digest."""
        if not len(self._keys):
            empty = np.zeros(len(digests), dtype=np.int64)
            return np.zeros(len(digests), dtype=bool), empty, empty
        position = np.minimum(np.searchsorted(self._keys, digests), len(self._keys) - 1)
        found = self._keys[position] == digests
        return found, self._part_of[position], self._row_of[position]

    def add(self, digests: np.ndarray, vectors: np.ndarray) -> None:
        """Write one part (atomically: vectors first, the keys file that makes the part visible last)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = self.folder / "teacher.json"
        if not meta.exists():
            meta.write_text(json.dumps(asdict(self.options), indent=2) + "\n", encoding="utf-8")
        name = f"part-{time.strftime('%Y%m%d%H%M%S')}-{os.getpid()}-{uuid.uuid4().hex[:12]}"
        for suffix, array in ((".npy", vectors.astype(self.options.cache_dtype, copy=False)), (".keys.npy", digests)):
            partial = self.folder / f"{name}.partial{suffix}"
            np.save(partial, array)
            partial.replace(self.folder / f"{name}{suffix}")
        # Not visible to lookup() until reload(): re-sorting all keys after every part would be quadratic.

    def gather(self, part: np.ndarray, row: np.ndarray, out: np.ndarray) -> None:
        """Copy the stored vectors (`part`, `row` per output row) into `out`, one part file at a time."""
        for index in np.unique(part):
            vectors = np.load(self.folder / f"{self._parts[index]}.npy", mmap_mode="r")
            targets = np.flatnonzero(part == index)
            out[targets] = vectors[row[targets]]


def _load_dtype(device: str | None, dtype: str = "auto"):
    """float32 on the CPU (half precision is slow there; gte-multilingual is stored in float16), else `dtype`
    ("auto": the stored precision)."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cpu"):
        return torch.float32
    return "auto" if dtype == "auto" else getattr(torch, dtype)


def restore_computed_buffers(model) -> None:
    """Recompute the buffers a remote-code model computes in `__init__` instead of storing them.

    transformers 5 builds models on the meta device and fills in only stored weights. Its own model classes
    re-initialize non-persistent buffers, remote-code models such as gte-multilingual do not: their position ids
    and rotary caches keep uninitialized memory (IndexError or silently wrong embeddings). A fresh instance from
    the config computes them exactly as the model's `__init__` does. Its random weights (as large as the model's)
    are freed right after.
    """
    if type(model).__module__.startswith("transformers."):
        return
    import torch

    with torch.device("cpu"):
        fresh = dict(type(model)(model.config).named_modules())
    for name, module in model.named_modules():
        for buffer_name in module._non_persistent_buffers_set:
            current, computed = getattr(module, buffer_name), getattr(fresh[name], buffer_name)
            if current is None or computed is None:
                continue
            restored = computed.to(device=current.device, dtype=current.dtype)
            module.register_buffer(buffer_name, restored, persistent=False)


def load_transformer(options: TeacherOptions):
    """The teacher's transformer (for distillation) with restored buffers, float32 on the CPU."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        options.model_name, trust_remote_code=options.trust_remote_code, dtype=_load_dtype(options.torch_device, options.dtype)
    )
    restore_computed_buffers(model)
    return model


def load_sentence_transformer(name: str, device: str | None = None, trust_remote_code: bool = False, dtype: str = "auto"):
    """A SentenceTransformer with restored buffers (see `restore_computed_buffers`), float32 on the CPU."""
    from sentence_transformers import SentenceTransformer
    from transformers import PreTrainedModel

    model = SentenceTransformer(
        name, device=device, trust_remote_code=trust_remote_code, model_kwargs={"dtype": _load_dtype(device, dtype)}
    )
    transformer = next((module for module in model.modules() if isinstance(module, PreTrainedModel)), None)
    if transformer is not None:  # None for e.g. sentence-transformers' own static embedding models
        restore_computed_buffers(transformer)
    return model


def load_teacher(options: TeacherOptions):
    """The teacher as a SentenceTransformer, for target embeddings."""
    model = load_sentence_transformer(options.model_name, options.torch_device, options.trust_remote_code, options.dtype)
    if options.max_seq_length is not None:
        model.max_seq_length = options.max_seq_length
    return model


_WORKER_TEACHER = None  # the teacher of a multi-device worker process


def _init_worker(options: dict, device: str) -> None:
    global _WORKER_TEACHER
    _WORKER_TEACHER = load_teacher(TeacherOptions(**{**options, "device": device, "devices": ()}))


def _encode_in_worker(texts: list[str], batch_size: int) -> np.ndarray:
    vectors = _WORKER_TEACHER.encode(texts, batch_size=batch_size, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


class MultiDeviceTeacher:
    """One teacher process per device; `encode` splits each batch of texts evenly across them.

    Each process loads its own copy of the teacher directly onto its device, so no device holds two copies.
    """

    def __init__(self, options: TeacherOptions):
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        context = multiprocessing.get_context("spawn")  # CUDA cannot be used in forked processes
        raw = asdict(options)
        self._executors = [
            ProcessPoolExecutor(1, mp_context=context, initializer=_init_worker, initargs=(raw, device))
            for device in options.devices
        ]
        logger.info("Teacher embeddings on %d devices: %s", len(options.devices), ", ".join(options.devices))

    def encode(self, texts: Sequence[str], batch_size: int, normalize_embeddings: bool = True) -> np.ndarray:
        parts = [list(part) for part in np.array_split(np.asarray(texts, dtype=object), len(self._executors)) if len(part)]
        futures = [executor.submit(_encode_in_worker, part, batch_size) for executor, part in zip(self._executors, parts)]
        return np.concatenate([future.result() for future in futures])

    def close(self) -> None:
        for executor in self._executors:
            executor.shutdown(cancel_futures=True)


def _open_teacher(options: TeacherOptions):
    return MultiDeviceTeacher(options) if len(options.devices) >= 2 else load_teacher(options)


def encode_with_teacher(
    texts: Sequence[str],
    options: TeacherOptions,
    cache_dir: Path,
    progress: Progress | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Normalized teacher embeddings (`options.cache_dtype`) for `texts`, cached per text in an embedding store
    under `cache_dir` (see `EmbeddingStore`).

    Only texts the store does not hold yet are encoded, in parts of `chunk_size` distinct texts (times the
    number of `options.devices`; each part is split across them). An interrupted run resumes with the parts it
    finished; runs with overlapping texts (other model variants, folds, splits) reuse each other's embeddings.
    Whole-list cache files of earlier versions (`<hash>.npy`) are still used when present.

    :raises ValueError: if `texts` is empty.
    """
    if not texts:
        raise ValueError("Cannot encode: no texts given.")
    cache_dir = Path(cache_dir)
    legacy = cache_dir / f"{_cache_key(texts, options)}.npy"
    if options.cache_dtype == "float32" and legacy.exists():
        logger.info("Using cached teacher embeddings %s", legacy.name)
        if progress:
            progress(len(texts), len(texts))
        return np.load(legacy)

    store = EmbeddingStore(store_dir(cache_dir, options), options)
    digests = text_digests(texts)
    found, _, _ = store.lookup(digests)
    missing = np.flatnonzero(~found)
    _, first = np.unique(digests[missing], return_index=True)
    missing = missing[np.sort(first)]  # distinct missing texts in input order
    missing_digests = digests[missing]
    missing_texts = [texts[i] for i in missing]
    cached = len(texts) - int((~found).sum())
    logger.info(
        "Teacher embeddings: %d texts, %d already cached, %d distinct texts to encode", len(texts), cached, len(missing_texts)
    )
    if progress and cached:
        progress(cached, len(texts))
    if missing_texts:
        _encode_missing(missing_texts, missing_digests, store, options, len(texts), cached, progress, chunk_size)
    store.reload()
    found, part, row = store.lookup(digests)
    if not found.all():  # pragma: no cover - every missing text was just stored
        raise RuntimeError("Teacher embeddings are missing from the store after encoding.")
    out = np.empty((len(texts), store.dim), dtype=options.cache_dtype)
    store.gather(part, row, out)
    return out


def _encode_missing(
    texts: list[str],
    digests: np.ndarray,
    store: EmbeddingStore,
    options: TeacherOptions,
    total: int,
    done: int,
    progress: Progress | None,
    chunk_size: int,
) -> None:
    """Encode `texts` part by part into `store`; logs the throughput of every part."""
    teacher = None
    step = chunk_size * max(1, len(options.devices))
    try:
        for start in range(0, len(texts), step):
            if teacher is None:
                teacher = _open_teacher(options)
            chunk = [options.document_prefix + text for text in texts[start : start + step]]
            started = time.perf_counter()
            vectors = teacher.encode(chunk, batch_size=options.batch_size, normalize_embeddings=True)
            seconds = time.perf_counter() - started
            store.add(digests[start : start + len(chunk)], np.asarray(vectors, dtype=np.float32))
            done += len(chunk)  # repeated texts of the input count once here; progress ends at `total` below
            logger.info(
                "Teacher part: %d texts in %.1f s (%.0f texts/s, %d chars/s), %d of %d distinct texts done",
                len(chunk), seconds, len(chunk) / max(seconds, 1e-9), sum(map(len, chunk)) / max(seconds, 1e-9),
                min(start + step, len(texts)), len(texts),
            )
            if progress:
                progress(min(done, total) if start + step < len(texts) else total, total)
    finally:
        if isinstance(teacher, MultiDeviceTeacher):
            teacher.close()


def _pca_basis(vectors: np.ndarray, rows: np.ndarray | None, dims: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and the top `dims` principal axes (dims x d) of `vectors[rows]`, from a covariance accumulated in
    chunks of rows, so neither a centered copy nor a float32 copy of a large float16 matrix is needed. Axis signs
    are fixed like scikit-learn's (largest absolute loading positive), so results are deterministic."""
    count = len(rows) if rows is not None else len(vectors)
    width = vectors.shape[1]
    total = np.zeros(width, dtype=np.float64)
    gram = np.zeros((width, width), dtype=np.float64)
    for start in range(0, count, _PCA_CHUNK_ROWS):
        index = rows[start : start + _PCA_CHUNK_ROWS] if rows is not None else slice(start, start + _PCA_CHUNK_ROWS)
        chunk = np.asarray(vectors[index], dtype=np.float64)
        total += chunk.sum(axis=0)
        gram += chunk.T @ chunk
    mean = total / count
    covariance = gram / count - np.outer(mean, mean)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axes = eigenvectors[:, np.argsort(eigenvalues)[::-1][:dims]].T
    signs = np.sign(axes[np.arange(len(axes)), np.argmax(np.abs(axes), axis=1)])
    signs[signs == 0] = 1.0
    return mean, axes * signs[:, None]


def reduce_targets(vectors: np.ndarray, dims: int, rows: Sequence[int] | None = None) -> np.ndarray:
    """Center and PCA-project teacher vectors to the static model's dimensionality (as tokenlearn does).

    PCA is applied even when `dims` equals the teacher dimension, so targets are centered in every run. With
    `rows`, the result has one target per entry of `rows` (repeats allowed, e.g. spelling variants of one
    keyword); the PCA is fitted on the distinct rows only, i.e. on this fold's training texts. Works in chunks of
    rows, so millions of (float16) teacher vectors fit in memory.

    :raises ValueError: if more dimensions are requested than the teacher has.
    """
    if dims > vectors.shape[1]:
        raise ValueError(f"Cannot reduce {vectors.shape[1]} teacher dimensions to {dims} dimensions.")
    if rows is None:
        selected = None
        count = len(vectors)
    else:
        selected = np.asarray(rows, dtype=np.int64)
        count = len(selected)
    distinct = np.unique(selected) if selected is not None else None
    mean, axes = _pca_basis(vectors, distinct, dims)
    projection = axes.T.astype(np.float32)
    shift = (mean @ axes.T).astype(np.float32)
    out = np.empty((count, dims), dtype=np.float32)
    for start in range(0, count, _PCA_CHUNK_ROWS):
        index = selected[start : start + _PCA_CHUNK_ROWS] if selected is not None else slice(start, start + _PCA_CHUNK_ROWS)
        out[start : start + _PCA_CHUNK_ROWS] = np.asarray(vectors[index], dtype=np.float32) @ projection - shift
    return out
