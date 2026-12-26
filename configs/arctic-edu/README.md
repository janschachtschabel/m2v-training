# Education models with arctic-embed-l-v2.0 as teacher

*Deutsch: [README.de.md](README.de.md)*

Teacher: [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0)
(Apache 2.0, 568M parameters, XLM-R tokenizer, CLS pooling, `query: ` prefix for queries only).

Training data: all six synthetic datasets (CC BY 4.0, one schema, duplicates across them are dropped), optionally
the Wikipedia leads (CC BY-SA 4.0), plus `data/keywords.txt` (terms only): the 50k dataset (all five sectors) and
the per-sector datasets school-180k, university-100k, vocational-50k, adult-education-19k and early-childhood-5k
from [JanSchachtschabel](https://huggingface.co/JanSchachtschabel); `wikipedia-de-einleitungen` only for
`optional-512-wiki`.

## What goes into training

| Field | Tokenlearn (teacher target) | Pairs (contrastive) | Vocabulary | Evaluation |
|---|---|---|---|---|
| title, description, keywords | main text of every document | keyword -> document, title -> description | yes | keyword search, title -> description |
| full text | chunks of 1,200 characters | keyword list -> mentioning documents | yes | – |
| questions, answers | yes | question -> document, question -> answer | – | question search |
| search queries | yes | query -> document | yes | search-query search (`search_*`) |
| learning objectives | yes | objective -> document | yes | – |
| entities and key terms (no fictional ones) | terms of >= 2 documents, with lowercase, base-form and in-text spellings | name -> document (up to 15 per document) | no (normal vocabulary) | entity search (`entity_*`) |
| classifications (subject, sector, content type, target group, level, occupation, learning venue, social form …) | one metadata text per document | metadata text -> document | yes | probes for subject, sector, content type, educational context, target group |
| Wikipedia (m3 only) | 500,000 leads | title -> lead | no | – |

## The series

Three models with the same data and teacher, hence the same teacher embeddings (encoded once, used by all). The
profiles follow the earlier measurements: 256 -> 512 dimensions gave 2–4 points, 512 -> 1024 only 1–1.5; int8 is
practically free, half the size of float16 and at 512 dimensions even the fastest format on CPUs; more vocabulary
helps search and costs 2–3 points of subject F1; vocabulary quantization costs about as much quality as it saves in
size and makes embedding 40–50 % slower, so it stays off.

| | Small (`small-256.json`) | Standard (`standard-512.json`, first) | Max quality (`max-1024.json`) |
|---|---|---|---|
| Name | `m2v-arctic-256-edu` | `m2v-arctic-512-edu` | `m2v-arctic-1024-edu` |
| `pca_dims` | 256 | 512 | 1024 |
| `vocab.min_word_count` / `keyword_min_docs` / `max_vocab_size` | 10 / 3 / 150,000 | 5 / 3 / 300,000 | 3 / 2 / 400,000 |
| `quantize_to` | int8 | int8 | int8 |

Shared: tokenlearn on up to 3M texts (every document keeps its main text), up to 25 epochs, early stopping after 3,
learning rate 1e-3; pair training on up to 2M pairs, up to 20 epochs, patience 3, learning rate 1e-4; mixed input
(half raw, half noun base forms), SIF 1e-4; one 5 % test split (grouped by topic, also across datasets, about 20,000
documents); 5,000 keyword, question and search queries, 10,000 title pairs, up to 100,000 probe training documents.
`optional-512-wiki.json` is the standard profile plus 1M Wikipedia leads, to measure "more data" against it.

Every model is compared on the same test split with the teacher itself, `intfloat/multilingual-e5-small`,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `minishlab/potion-multilingual-128M`,
`JanSchachtschabel/m2v-gte-256-edu`, `-v2` and `m2v-qwen3-4b-256-edu`, and TF-IDF, with raw and base-form input
(e5 and the teacher with their `query: ` / `passage: ` prefixes). Once all three are done, every model card
(English, with all settings, results, sources and credits) also lists the other two models of the series:
`python -m m2vtrain write-card <run> --series <other run> <other run>`.

## Running on the GPU PC (Windows)

```powershell
.\scripts\server.ps1 update
.\scripts\server.ps1 prepare-arctic       # no GPU: load and count the data, estimate size and time
.\scripts\server.ps1 start configs\arctic-edu\smoke.json   # optional, minutes
.\scripts\server.ps1 start-arctic         # embeddings on both GPUs, then GPU 0: standard, small; GPU 1: max
```

## Training time (estimate)

From `m2vtrain prepare` on the GPU PC (2026-12-26): 411,411 documents (390,660 train, 20,751 test), 3.38M tokenlearn
examples, 3.03M distinct teacher texts (mean 67 tokens, none truncated), 2M pairs (of 17.9M). All three profiles share
one teacher store. Rates from the Qwen3-4B run on the same hardware; arctic teacher speed assumed (35,000 tokens/s per
GPU), not measured. Standard 512 about 11.6–15 h including the teacher embeddings (0.8–2 h), small 256 9.3–12 h and
max 1024 12.4–16 h from the cache; int8 sizes 282 / 123 / 666 MB. With `start-arctic` the standard model is done after
about 12–16 h, max after 13–18 h and the whole series after about 21–28 h.
