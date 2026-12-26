# Experiments: Qwen3-Embedding-4B on the synthetic dataset (2026-11-08)

*Deutsch: [../de/experimente.md](../de/experimente.md)*

One full training run with [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) as teacher on
[synthetic-german-educational-materials-50k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-50k),
published as [JanSchachtschabel/m2v-qwen3-4b-256-edu](https://huggingface.co/JanSchachtschabel/m2v-qwen3-4b-256-edu),
followed by short runs that vary one setting at a time: dimensions, vocabulary size, int8, PCA and vocabulary
quantization, plus a CPU speed benchmark.

All numbers come from the files in [../results/](../results/):
[2026-11-08-qwen3-4b-experiments.json](../results/2026-11-08-qwen3-4b-experiments.json) (every metric of every run
and variant, raw and lemma input) and [2026-11-08-cpu-speed.json](../results/2026-11-08-cpu-speed.json). Metrics are
explained in [evaluation.md](evaluation.md); higher is better. Tables show raw-text input unless noted.

## Hardware and setup

2x RTX 5060 Ti 16 GB, Windows 11, Python 3.13, torch 2.11 (cu128), model2vec 0.10. Teacher embeddings on both GPUs,
distillation and training on one GPU. Configs: [configs/qwen3-4b-edu/](../../configs/qwen3-4b-edu/) (full run) and
[configs/experiments/](../../configs/experiments/) (short runs). Scripts: [scripts/experiments/](../../scripts/experiments/).

## 1. Full run

All 50,000 records: 47,452 training and 2,548 test documents (split by topic), 256 dimensions, 479,325 tokens
(249,072 added), 553,109 tokenlearn examples, 500,000 pairs. Duration 5 h 32 min: distillation 12 min, teacher
embeddings 1 h 51 min, tokenlearn 1 h 14 min, pair training 1 h 52 min, evaluation 21 min.

| Model | Size | Keyword nDCG@10 | Keyword R@10 | Lowercase kw nDCG@10 | Title MRR@10 | Title R@10 | Question MRR@10 | Subject F1 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B, 256, float16 | 245 MB | 0.494 | 0.576 | 0.379 | 0.631 | 0.885 | 0.416 | 0.715 |
| Qwen3-4B, 256, int8 | 123 MB | 0.492 | 0.572 | 0.375 | 0.629 | 0.887 | 0.415 | 0.708 |
| m2v-gte-256-edu-v2 | 224 MB | **0.533** | **0.617** | **0.415** | **0.701** | **0.950** | **0.432** | 0.726 |
| potion-multilingual-128M | | 0.385 | 0.463 | 0.334 | 0.602 | 0.876 | 0.329 | 0.681 |
| TF-IDF | | 0.464 | 0.469 | 0.464 | 0.646 | 0.825 | 0.385 | **0.794** |

<details><summary>Lemma input (queries and documents reduced to noun base forms)</summary>

| Model | Keyword nDCG@10 | Keyword R@10 | Lowercase kw nDCG@10 | Title MRR@10 | Title R@10 | Question MRR@10 | Subject F1 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B, 256, float16 | 0.480 | 0.563 | 0.476 | 0.588 | 0.851 | 0.391 | 0.736 |
| Qwen3-4B, 256, int8 | 0.479 | 0.561 | 0.476 | 0.589 | 0.851 | 0.390 | 0.731 |
| m2v-gte-256-edu-v2 | 0.523 | 0.599 | 0.519 | 0.670 | 0.920 | 0.452 | 0.709 |
| potion-multilingual-128M | 0.395 | 0.479 | 0.393 | 0.569 | 0.857 | 0.349 | 0.656 |
| TF-IDF | 0.517 | 0.533 | 0.517 | 0.619 | 0.820 | 0.460 | 0.810 |

</details>

The new model beats potion everywhere and TF-IDF on keyword and question search, but trails m2v-gte-256-edu-v2,
which was trained on about 300,000 real educational records (short descriptions) with gte-multilingual-base. The
comparison therefore mixes teacher and data volume: it does not show that Qwen3-4B is the weaker teacher.

## 2. Short runs: dimensions and vocabulary

Same recipe on a sample: 8,000 records, 6,062 training and 1,938 test documents (25 % held out, same split for all
runs, fingerprint `728d244d…`), 40,000 tokenlearn texts plus the keyword list (93,109 examples), 100,000 pairs.
Tokenlearn up to 40 epochs (lr 1e-3, early stopping), pair training 15 epochs (lr 5e-4). Teacher embeddings come
from the cache, so each run takes 27–32 minutes. "Larger vocabulary": `min_word_count` 2 instead of 5,
`keyword_min_docs` 2 instead of 3 (163,215 instead of 91,577 added entries).

| Variant | Tokens | Size (fp16) | Keyword nDCG@10 | Keyword R@10 | Lowercase kw nDCG@10 | Title MRR@10 | Title R@10 | Question MRR@10 | Subject F1 |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 275,439 | 141 MB | 0.402 | 0.473 | 0.331 | 0.481 | 0.688 | 0.246 | 0.839 |
| 512 | 275,439 | 282 MB | 0.424 | 0.494 | 0.348 | 0.518 | 0.714 | 0.275 | **0.853** |
| 1024 | 275,439 | 564 MB | 0.434 | 0.501 | **0.357** | 0.533 | 0.725 | 0.289 | 0.852 |
| 256, larger vocabulary | 370,681 | 190 MB | 0.414 | 0.486 | 0.335 | 0.512 | 0.710 | 0.267 | 0.816 |
| 512, larger vocabulary | 370,681 | 380 MB | **0.439** | **0.507** | 0.356 | **0.548** | **0.735** | **0.297** | 0.821 |
| *TF-IDF* | | | 0.396 | 0.404 | 0.396 | 0.616 | 0.761 | 0.355 | 0.862 |
| *m2v-gte-256-edu-v2* | | | 0.524 | 0.606 | 0.391 | 0.821 | 0.968 | 0.508 | 0.821 |

<details><summary>Lemma input</summary>

| Variant | Keyword nDCG@10 | Keyword R@10 | Lowercase kw nDCG@10 | Title MRR@10 | Title R@10 | Question MRR@10 | Subject F1 |
|---|---|---|---|---|---|---|---|
| 256 | 0.424 | 0.495 | 0.408 | 0.481 | 0.668 | 0.289 | 0.823 |
| 512 | 0.444 | 0.513 | 0.428 | 0.516 | 0.696 | 0.310 | 0.823 |
| 1024 | 0.453 | 0.519 | 0.437 | 0.531 | 0.706 | 0.322 | 0.832 |
| 256, larger vocabulary | 0.424 | 0.496 | 0.411 | 0.503 | 0.691 | 0.298 | 0.809 |
| 512, larger vocabulary | 0.445 | 0.521 | 0.433 | 0.538 | 0.712 | 0.320 | 0.817 |
| *TF-IDF* | 0.429 | 0.447 | 0.427 | 0.591 | 0.740 | 0.441 | 0.880 |
| *m2v-gte-256-edu-v2* | 0.519 | 0.604 | 0.515 | 0.793 | 0.960 | 0.529 | 0.834 |

</details>

- **256 -> 512** gains 2–4 points on every search task; **512 -> 1024** only another 1–1.5 at twice the size.
- **Larger vocabulary** helps search by 1–3 points (most for title -> description) but costs 2–3 points of subject F1,
  probably because many rare, little-trained tokens add noise to document vectors.
- Per megabyte, dimensions pay off more than vocabulary: 512 (282 MB) beats 256 with the larger vocabulary (190 MB)
  on every task.

### Training length matters most

A first attempt with tokenlearn capped at 20 epochs and pair training at 10 epochs (lr 1e-4), all else equal, was
far undertrained (validation loss still falling in both stages):

| short-256 | Keyword nDCG@10 | Title MRR@10 | Question MRR@10 | Subject F1 |
|---|---|---|---|---|
| tokenlearn 20 ep., pairs 10 ep. at lr 1e-4 | 0.205 | 0.283 | 0.132 | 0.849 |
| tokenlearn up to 40 ep., pairs 15 ep. at lr 5e-4 | 0.402 | 0.481 | 0.246 | 0.839 |

Even the second setting had not converged in pair training (validation loss 5.89 after 15 epochs, against 2.33 at
the end of the full run). Absolute values of the short runs are therefore well below the full run; only differences
between variants are meaningful.

## 3. PCA (distillation only, no training)

Distilled models without tokenlearn and pair training, to isolate the effect of PCA. 2560 dimensions is the
teacher's full dimensionality (PCA only rotates). Distillation takes about 8 minutes per run.

| Dimensions | Size (fp16) | Keyword nDCG@10 | Title MRR@10 | Question MRR@10 | Subject F1 | Lemma: Keyword nDCG@10 | Lemma: Title MRR@10 |
|---|---|---|---|---|---|---|---|
| 256 | 141 MB | 0.154 | 0.254 | 0.084 | 0.786 | 0.395 | 0.449 |
| 512 | 282 MB | 0.171 | 0.282 | 0.099 | 0.798 | 0.419 | 0.488 |
| 1024 | 564 MB | 0.180 | 0.296 | 0.105 | 0.805 | 0.432 | 0.503 |
| 2560 | 1,410 MB | 0.183 | 0.301 | 0.108 | 0.809 | 0.438 | 0.511 |

More dimensions always help a little, above 1024 hardly at all. MinishLab's observation that reducing with PCA
*improves* a distilled model does not hold for this teacher: reduction costs quality, though little above 1024.
Training matters far more than dimensions: every trained variant is well above even the 2560-dimension distillation.

## 4. int8 and vocabulary quantization

Applied to finished models without retraining ([eval_int8.py](../../scripts/experiments/eval_int8.py),
[eval_vq.py](../../scripts/experiments/eval_vq.py)), saved, reloaded and evaluated on the same split. Vocabulary
quantization clusters the token vectors with k-means (same procedure as model2vec's
`quantize_model(vocabulary_quantization=k)`, run on the GPU with 30 Lloyd iterations because scikit-learn's
KMeans takes hours at these sizes); each token then points to its cluster centre, per-token weights are kept.

| Model | Format | Size | Keyword nDCG@10 | Lowercase kw nDCG@10 | Title MRR@10 | Question MRR@10 | Subject F1 |
|---|---|---|---|---|---|---|---|
| full run, 256 | float16 | 245 MB | 0.494 | 0.379 | 0.631 | 0.416 | 0.715 |
| full run, 256 | int8 | 123 MB | 0.492 | 0.375 | 0.629 | 0.415 | 0.708 |
| short 256 (first attempt) | float16 / int8 | 141 / 71 MB | 0.205 / 0.206 | 0.165 / 0.165 | 0.283 / 0.284 | 0.132 / 0.132 | 0.849 / 0.843 |
| short 512 | float16 | 282 MB | 0.424 | 0.348 | 0.518 | 0.275 | 0.853 |
| short 512 | int8 | 141 MB | 0.425 | 0.347 | 0.519 | 0.275 | 0.855 |
| short 512 | int8 + 100k clusters | 53 MB | 0.403 | 0.343 | 0.489 | 0.255 | 0.833 |
| short 512 | int8 + 50k clusters | 28 MB | 0.374 | 0.324 | 0.463 | 0.236 | 0.840 |
| short 1024 | float16 | 564 MB | 0.434 | 0.357 | 0.533 | 0.289 | 0.852 |
| short 1024 | int8 + 100k clusters | 105 MB | 0.415 | 0.352 | 0.499 | 0.262 | 0.835 |
| short 1024 | int8 + 50k clusters | 53 MB | 0.376 | 0.320 | 0.466 | 0.245 | 0.840 |
| short 512, larger vocabulary | float16 | 380 MB | 0.439 | 0.356 | 0.548 | 0.297 | 0.821 |
| short 512, larger vocabulary | int8 | 190 MB | 0.436 | 0.355 | 0.547 | 0.296 | 0.822 |
| short 512, larger vocabulary | int8 + 200k clusters | 105 MB | 0.422 | 0.349 | 0.525 | 0.278 | 0.820 |
| short 512, larger vocabulary | int8 + 100k clusters | 54 MB | 0.398 | 0.333 | 0.495 | 0.259 | 0.807 |
| short 512, larger vocabulary | int8 + 50k clusters | 29 MB | 0.375 | 0.323 | 0.464 | 0.243 | 0.801 |
| short 512, larger vocabulary | int8 + 25k clusters | 16 MB | 0.352 | 0.298 | 0.437 | 0.226 | 0.809 |

- **int8 is practically free**: differences mostly below 0.005, at most about 0.01 in subject F1, at half the size.
- **Vocabulary quantization trades quality for size about one to one**: at equal size the quantized larger models are
  only slightly better than unquantized smaller ones (512 with 100k clusters, 53 MB, is on par with or slightly above
  the 256 short model; that model's int8 variant was 71 MB, measured on the first attempt). Below about a third of the
  token count in clusters, search drops clearly.
- The larger vocabulary and vocabulary quantization work against each other: the extra rare tokens end up in shared
  clusters.
- Our k-means runs 30 iterations; scikit-learn iterates to convergence and might do slightly better.

## 5. CPU speed

[bench_speed.py](../../scripts/experiments/bench_speed.py): `StaticModel.encode` on the CPU, single process, best of
3, 20,000 texts per set. Texts per second:

| Model | Format | Queries (17 chars) | Documents (832 chars) | Long texts (1,026 chars) |
|---|---|---|---|---|
| full run, 256 dims, 479k tokens | float32 | **46,124** | **4,605** | **3,010** |
| | float16 | 43,002 | 3,785 | 2,508 |
| | int8 | 45,410 | 4,174 | 2,734 |
| | *tokenization only* | *86,320* | *8,487* | *4,638* |
| short 512, larger vocabulary, 371k tokens | float32 | 36,529 | 3,109 | 2,036 |
| | float16 | 31,883 | 2,564 | 1,655 |
| | **int8** | **37,554** | **3,897** | **2,466** |
| | int8 + 100k clusters | 19,941 | 1,906 | 1,437 |
| | *tokenization only* | *86,115* | *7,849* | *4,252* |

- float16 is always the slowest: NumPy has no native float16 arithmetic on the CPU.
- int8 is the fastest at 512 dimensions (a quarter of the memory traffic per token); at 256 dimensions the conversion
  to float32 roughly cancels that out.
- Vocabulary quantization makes encoding 40–50 % slower: with a token mapping, model2vec encodes text by text instead
  of in batches.
- Tokenization takes about half the time in every case.
- model2vec itself does not encode on the GPU; sentence-transformers' StaticEmbedding could, not tested here.

## 6. Subject classification

The subject score is a logistic-regression probe on the frozen embeddings, trained on at most 20,000 training
documents (`eval.max_probe_train`) and scored on single-subject test documents of subjects with at least 20 training
examples. The short runs have only 35 such subjects (727 test documents), the full run 269 (1,560 test documents),
so their F1 values are not comparable: 0.85 in the short runs is the easier task.

On the same data, TF-IDF with the same logistic regression stays ahead: 0.862 against 0.855 (short runs) and 0.794
against 0.715 (full run, 269 subjects). For comparison, TF-IDF with logistic regression trained on about 300,000
real educational records reaches about 0.85 F1 (external measurement, different data and subject set). Both points
suggest that the probe here is limited by its 20,000 training documents and that a classifier on embeddings would
profit from more labelled data just as TF-IDF does; combining both feature types is worth a test.

## 7. Conclusions

| Goal | Dimensions | Format | Vocabulary | Size (full data, estimate) |
|---|---|---|---|---|
| Maximum quality | 1024 | int8 | larger if search matters more than classification | 550–600 MB |
| **Good compromise** | **512** | **int8** | normal or slightly larger | **250–280 MB** |
| Small (browser, mobile) | 512 | int8 + clusters (about a third of the tokens) | normal | 80–100 MB |

- int8 should always be used: half the size, practically the same quality, and the fastest format at 512 dimensions.
- The biggest levers are data volume and enough training, not the format.
- The short-run results come from single runs on a sample; differences around 0.01 can be noise, although the trends
  agree across all search tasks and both input modes. The compromise format should be confirmed with a full run
  (teacher embeddings of the full run are cached; about 4–5 hours).

## Reproducing

```bash
python -m m2vtrain extract-keywords --synthetic data/keywords.txt --min-docs 3
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_detached.ps1 configs/qwen3-4b-edu/full.json
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_detached.ps1 configs/experiments/short-256.json
```

`short-256` computes the teacher embeddings of the sample once; the other configs in `configs/experiments/` then
reuse them (two queues: `$env:CUDA_VISIBLE_DEVICES = "0"` / `"1"` and `scripts/run_queue.ps1 <configs>`).
Afterwards:

```bash
python scripts/experiments/eval_int8.py runs/<run>
python scripts/experiments/eval_vq.py runs/<run> 50000 100000 200000
python scripts/experiments/bench_speed.py models/<model> [models/<variant>]
python scripts/experiments/collect_results.py docs/results/<file>.json runs/<run> [runs/<run> ...]
```
