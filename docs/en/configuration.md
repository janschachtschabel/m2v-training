# Configuration reference

*Deutsch: [../de/konfiguration.md](../de/konfiguration.md)*

A run config is a JSON file. Only `name`, a data source (`synthetic.enabled: true` and/or `data_files`) and the
values that differ from the defaults are needed; `python -m m2vtrain init-config` writes a complete file. Every run
saves its full config to `runs/<run>/config.json`, so `python -m m2vtrain run runs/<run>/config.json` repeats it.
Unknown keys and wrong types are rejected with an error message.

## Data

| Key | Default | Meaning |
|---|---|---|
| `name` | – | run and model folder name, suggested Hub name |
| `data_files` | `[]` | local exports (`;`-separated CSV, `.csv.gz`); glob patterns allowed; optional with the synthetic dataset |
| `synthetic.enabled` | `false` | use the synthetic dataset |
| `synthetic.dataset` | `JanSchachtschabel/synthetic-german-educational-materials-50k` | Hub id, local folder or parquet file |
| `synthetic.datasets` | `[]` | several datasets with the same schema (e.g. the per-sector datasets); replaces `dataset` |
| `synthetic.deduplicate` | `true` | skip records whose id or title and description already occurred in an earlier dataset |
| `synthetic.revision` | `null` | pin a Hub revision (commit or tag) for reproducibility |
| `synthetic.splits` | all three | which of the dataset's splits to read (separation is done by `m2vtrain`) |
| `synthetic.use_fulltext`, `fulltext_chunk_chars` | `true`, 1200 | full texts as tokenlearn texts and vocabulary, in chunks of whole paragraphs |
| `synthetic.use_questions`, `max_questions_per_doc` | `true`, 3 | questions as tokenlearn texts and question -> document pairs |
| `synthetic.use_answers` | `false` | answers as extra tokenlearn texts and question -> answer pairs |
| `synthetic.use_metadata` | `false` | one extra training text per record from all classifications (subject, topic, target group, level, material type, sector, occupation, learning venue, social form …) |
| `synthetic.metadata_pairs` | `false` | also a pair metadata text -> document (for faceted queries) |
| `synthetic.use_search_queries` | `false` | search queries as tokenlearn texts and pairs query -> document (the evaluation always uses them) |
| `synthetic.use_learning_objectives` | `false` | learning objectives as tokenlearn texts and pairs objective -> document |
| `synthetic.use_entities` | `false` | named entities and key terms as pairs name -> document; names used by at least `entity_min_docs` (2) records become tokenlearn terms, with their spellings in the texts as variants, at most `max_entity_terms` |
| `synthetic.include_fictional_entities`, `max_entities_per_doc` | `false`, `null` | keep invented names of the generated texts; cap entities per record |
| `wikipedia.enabled` | `false` | lead sections of German Wikipedia ([JanSchachtschabel/wikipedia-de-einleitungen](https://huggingface.co/datasets/JanSchachtschabel/wikipedia-de-einleitungen), CC BY-SA 4.0) as extra training texts; never in the evaluation |
| `wikipedia.field`, `chunk_chars` | `excerpt`, 1200 | `excerpt` (up to 600 characters) or `text` (whole lead, in chunks) |
| `wikipedia.max_articles`, `min_chars` | 300000, 80 | sample of articles, skip short texts |
| `wikipedia.tokenlearn`, `pairs`, `add_to_vocabulary` | `true`, `true`, `false` | as tokenlearn texts, as pairs title -> text, for the vocabulary |
| `synthetic.max_documents` | `null` | sample a subset (smoke tests) |
| `keyword_lists.files` | `[]` | keyword lists, one term per line |
| `keyword_lists.min_count`, `max_keywords` | 1, `null` | filter by the count column, cap the number of terms |
| `keyword_lists.add_to_vocabulary`, `tokenlearn`, `lowercase_inputs`, `lemma_inputs`, `pairs` | all `true` | how the terms are used, see [data-and-licensing.md](data-and-licensing.md) |
| `keyword_lists.max_docs_per_keyword` | 3 | documents per term for term -> document pairs |
| `data.languages` | `["de"]` | languages kept from local exports |
| `data.*` | | further cleaning of local exports (language detection, description length, boilerplate, stoplist) |

## Split and evaluation

| Key | Default | Meaning |
|---|---|---|
| `test_fraction` | 0.05 | held-out share for a single split |
| `cross_validation.folds` | 0 | 0: single split; 2–20: k-fold |
| `cross_validation.final_model` | `true` | after the folds, train and save a model on all documents |
| `cross_validation.shared_vocabulary` | `false` | one vocabulary and distillation for all folds (faster, slightly optimistic) |
| `seed` | 42 | split, sampling and training seed |
| `eval.*` | | numbers of queries, probe options |
| `eval.probe_fields` | `[]` | further classifications with their own probe like the subject, e.g. `education_sector`, `content_type`, `educational_context`, `target_group` |
| `eval.max_search_queries`, `max_entity_queries` | 2000, 1000 | queries of the search-query and entity tasks |
| `eval_modes` | `["raw", "lemma"]` | input modes of the evaluation |
| `baseline_models` | `[]` | Model2Vec or Sentence Transformers models evaluated next to the new one; e5 and arctic-embed get their prefixes (`query: `, `passage: `) automatically |
| `evaluate_teacher` | `false` | also evaluate the teacher (slow) |

## Teacher

| Key | Default | Meaning |
|---|---|---|
| `teacher.model_name` | `Alibaba-NLP/gte-multilingual-base` | Hub id or local path |
| `teacher.trust_remote_code` | `true` for gte | only for models with their own code |
| `teacher.pooling` | `mean` | pooling for distillation: `mean`, `last` (decoders such as Qwen3), `first` (CLS), `pooler` |
| `teacher.document_prefix` | `""` | text put before every document, e.g. `"passage: "` for e5 |
| `teacher.query_prefix` | `""` | text put before queries, only when the teacher itself is evaluated (`"query: "` for arctic-embed and e5) |
| `teacher.cache_dtype` | `float32` | `float16` halves the disk space of teacher embeddings and the memory of the targets |
| `teacher.batch_size` | 64 | texts per teacher step |
| `teacher.max_seq_length` | `null` | cap the teacher input in tokens (memory grows quadratically with length) |
| `teacher.dtype` | `auto` | `float16`/`bfloat16` on a GPU halve memory and time; the CPU always uses float32 |
| `teacher.device` | `null` (auto) | `cuda`, `cuda:0`, `cpu`, `mps` |
| `teacher.devices` | `[]` | several GPUs for the teacher embeddings, e.g. `["cuda:0", "cuda:1"]`: one teacher copy per GPU, texts split evenly; does not change the cache key ([dual-gpu.md](dual-gpu.md)) |

Teacher embeddings are stored per text in `cache/teacher/store-<key>/`: every run with the same teacher, prefix,
`max_seq_length`, `dtype` and `cache_dtype` reuses texts already encoded, even when its other texts differ (other
dimensions, more data, other folds). `m2vtrain embed <config…>` encodes them for several runs in one pass;
`m2vtrain prepare <config…>` counts without a GPU how many are still missing. Whole-list cache files of earlier
versions (`<hash>.npy`) are still read.

## Model and training

| Key | Default | Meaning |
|---|---|---|
| `pca_dims` | 256 | dimensions of the static model |
| `vocab.max_vocab_size` | 200000 | cap for added vocabulary (keywords are always kept) |
| `vocab.min_word_count`, `keyword_min_docs` | 5, 3 | minimum frequency of corpus words and document keywords |
| `vocab.add_lemmas`, `add_lowercase_variants`, `include_keywords` | `true` | which entries are added |
| `vocab.include_entities` | `false` | entities of the synthetic datasets count as keywords (more vocabulary) |
| `input_mode`, `lemma_share` | `mixed`, 0.5 | static model input during training: `raw`, `lemma` or a mix |
| `tokenlearn.enabled`, `max_texts` | `true`, `null` | tokenlearn on (all) texts; with a cap every document keeps its main text, the rest is sampled |
| `tokenlearn.train.*` | lr 1e-3, early stopping 5 | `max_epochs`, `min_epochs`, `early_stopping_patience` (counted in validation checks, about 4 per epoch, improvement ≥ 0.001), `learning_rate`, `batch_size`, `device` |
| `pairs.enabled`, `max_pairs` | `false`, 500000 | contrastive pair training and its cap (`null`: all pairs) |
| `pairs.train.*` | lr 1e-4, early stopping 5 | as above |
| `*.train.sparse_embeddings`, `optimizer_states_on_cpu` | `false`, `false` | train the embedding table sparsely (only the rows of the batch's tokens), Adam states in main memory; for large vocabularies, see below |
| `quantize_to` | `float16` | stored precision: `float32`, `float16`, `int8` |
| `vocabulary_quantization` | `null` | cluster the vocabulary to this many vectors (smaller model) |

### Large vocabularies: `sparse_embeddings`

Normal training (model2vec) keeps the whole embedding table, its gradient, both Adam states and the best
checkpoint on the GPU: about 20 bytes per value (tokens × dims) plus about 2.2 GB. On 16 GB that fits about
1.3 million tokens at 512 and 670,000 at 1024 dimensions (tokens = the teacher's tokenizer plus added vocabulary).

`"train": {"sparse_embeddings": true}` (in `tokenlearn` and/or `pairs`) trains the table sparsely: each step
computes gradients only for the rows of the batch's tokens and updates only those with Adam (lazy Adam). The
best checkpoint is kept in main memory. That is 12 bytes per value on the GPU. With
`"optimizer_states_on_cpu": true` the Adam states move to main memory as well and the GPU only holds the table
(4 bytes per value); in exchange the batch's rows are copied every step.

| dims | normal | `sparse_embeddings` | + `optimizer_states_on_cpu` |
|---:|---:|---:|---:|
| 256 | 2.7 M | 4.5 M | 13 M |
| 512 | 1.3 M | 2.2 M | 6.7 M |
| 1024 | 0.67 M | 1.1 M | 3.3 M |

Largest vocabulary on 16 GB (estimate). `python -m m2vtrain memory --dims 512 --tokens 1000000 2000000` prints
the estimate for any size, `prepare` reports it for each run. With the Adam states in main memory, table
copies, checkpoint and states take about 20 bytes per value there (normal: 8; 2 M × 512: 20 GB instead of 8 GB),
on top of texts and teacher vectors. `scripts/experiments/sparse_memory.py` measures memory
and speed on the GPU with synthetic data.

Measured with that script on an RTX 5060 Ti (16 GB, Dec 2026; synthetic texts, batch 512, 67 tokens per text;
peak from `torch.cuda.max_memory_allocated`, steps per second):

| tokens × dims | normal | `sparse_embeddings` | + `optimizer_states_on_cpu` |
|---|---:|---:|---:|
| 1 M × 512 | 12.4 GB · 4.6/s | 6.3 GB · 10.3/s | 2.2 GB · 8.5/s |
| 2 M × 512 | – | 12.5 GB · 8.0/s | 4.3 GB · 8.3/s |
| 600k × 1024 | 14.8 GB · 5.1/s | 7.6 GB · 13.9/s | 2.7 GB · 7.2/s |
| 1 M × 1024 | – | 12.5 GB · 8.0/s | 4.3 GB · 5.9/s |

So sparse is not only smaller but also 2-3× faster, because Adam no longer touches the whole table every step.
With the states in main memory each step pays some copying time but is still faster than normal training. The
estimate is mostly a bit above the measurement, only for normal training at 1024 dims slightly below (14.5 vs.
14.8 GB).

Lazy Adam is exactly Adam for every row that occurs in a step. A row that does not occur stays where it is,
where normal Adam still moves it a little with its decaying momentum. If every token occurs in every batch the
result is identical to normal training (tested); otherwise it is very close (CPU check: cosine 0.961 instead of
0.959). Tokens that occur in no training text stay unchanged either way. A larger vocabulary also makes
distillation longer (one teacher pass per token) and the model bigger.

## Model card and paths

| Key | Default | Meaning |
|---|---|---|
| `license` | `apache-2.0` | license in the card; match the teacher |
| `card.data_description` | `""` | replaces the automatic text about the training data |
| `card.show_data_facts` | `false` | show document and vocabulary counts (only for public data) |
| `runs_dir`, `models_dir`, `cache_dir` | `runs`, `models`, `cache` | output folders |

## Ready-made configs

| File | Purpose |
|---|---|
| `configs/smoke-test-cpu.json` | small 3-fold run on the CPU, checks the whole pipeline |
| `configs/rtx5060ti-01-gte-reference.json` | current teacher on the new data basis, 3-fold |
| `configs/rtx5060ti-02-bge-m3.json` | bge-m3, 3-fold |
| `configs/rtx5060ti-03-arctic-embed-l-v2.json` | arctic-embed-l-v2.0, 3-fold |
| `configs/rtx5060ti-04-qwen3-embedding-0.6b.json` | Qwen3-Embedding-0.6B, 3-fold |
| `configs/rtx5060ti-05-qwen3-embedding-4b.json` | Qwen3-Embedding-4B, 3-fold |
| `configs/rtx5060ti-final-5fold.json` | 5-fold estimate plus final model on all data (Qwen3-Embedding-4B; swap in the winner) |
| `configs/dual-gpu/final-5fold-qwen3-4b.json` | the same, teacher embeddings on both GPUs of a two-card PC |
| `configs/dual-gpu/final-5fold-qwen3-4b-512.json` | the same with 512 dimensions (reuses the cached teacher embeddings of the 256 run) |
| `configs/qwen3-4b-edu/full.json` | one run on both GPUs: Qwen3-Embedding-4B, all keywords, full texts, descriptions, questions, answers and metadata, single held-out split |
| `configs/qwen3-4b-edu/smoke.json` | the same recipe on 1,200 records, to check the GPU setup in minutes |
| `configs/arctic-edu/*.json` | arctic-embed-l-v2.0 teacher, all six synthetic datasets with all fields and 1M Wikipedia leads: series of small (256), standard (512, first) and max quality (1024), all int8; see [configs/arctic-edu/README.md](../../configs/arctic-edu/README.md) |
| `configs/experiments/*.json` | short runs on 8,000 records (dimensions, vocabulary, PCA without training); results in [experiments.md](experiments.md) |

All of them expect `data/keywords.txt`; remove `keyword_lists` to train on the synthetic dataset alone.
