# Education models with arctic-embed-l-v2.0 as teacher

*Deutsch: [README.de.md](README.de.md)*

Teacher: [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0)
(Apache 2.0, 568M parameters, XLM-R tokenizer, CLS pooling, `query: ` prefix for queries only).

Training data: all six synthetic datasets (CC BY 4.0, one schema, duplicates across them are dropped), 1M
Wikipedia leads (CC BY-SA 4.0), plus `data/keywords.txt` (terms only): the 50k dataset (all five sectors) and
the per-sector datasets school-180k, university-100k, vocational-50k, adult-education-19k and early-childhood-5k
from [JanSchachtschabel](https://huggingface.co/JanSchachtschabel); `wikipedia-de-einleitungen` for all three
models.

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
| Wikipedia (all three models) | 1,000,000 leads | title -> lead | no | – |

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

Shared: tokenlearn on up to 6M texts (every document keeps its main text), up to 25 epochs, early stopping after 3,
learning rate 1e-3; pair training on up to 4M pairs, up to 20 epochs, patience 3, learning rate 1e-4; mixed input
(half raw, half noun base forms), SIF 1e-4; one 5 % test split (grouped by topic, also across datasets, about 20,000
documents); 5,000 keyword, question and search queries, 10,000 title pairs, up to 100,000 probe training documents.
All three add 1M random Wikipedia leads (up to 600 chars) as extra tokenlearn texts outside the cap and as title ->
lead pairs; they add no vocabulary and are never evaluated.

Every model is compared on the same test split with the teacher itself, `intfloat/multilingual-e5-small`,
`sentence-transformers/all-MiniLM-L6-v2`, `ibm-granite/granite-embedding-97m-multilingual-r2`,
`minishlab/potion-multilingual-128M` (Model2Vec reference), the other models of the series and TF-IDF, with raw and
base-form input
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

## German standard benchmarks (MTEB)

`m2vtrain benchmark --output <folder> --model LABEL=NAME ...` (needs `pip install -e .[bench]`) runs the full
leaderboard benchmark MTEB(deu, v1) (19 tasks) plus WebFAQ (German), MIRACL German with hard negatives and
GermanGovService through `mteb`, so the scores compare with the MTEB leaderboard; it resumes from its cache.
`write-card <run> --benchmark <folder>/results.json` adds a nine-panel chart and the tables to the card;
`--rename OLD=NEW ...` publishes the runs under their final names (`m2v-arctic-l-v2-{256,512,1024}-de-edu`).

## CPU speed

`m2vtrain speed --output <folder> --model LABEL=NAME ...` measures every model on the same German texts (sentences
of the German STS benchmark, and passages of 8 sentences) on the CPU only: texts per second with 1 and 8 threads
(`--threads`), and the latency of one query. Each measurement stops after 60 s (`--max-seconds`). The numbers go
into the same `results.json` as the MTEB scores, so `write-card --benchmark` adds a speed chart and table. Run it
when nothing else uses the CPU (no training, no MTEB).

## Keyword coverage of the pair sample

`m2vtrain pair-coverage <config> --model LABEL=NAME ... --output coverage.json [--device cuda]` rebuilds a run's
pair sample (same data, split and seed, no teacher pass), counts how many distinct keywords and keyword-document
pairs it holds per frequency (1, 2-5, 6+ training documents), and measures for every model how well a keyword finds
its own documents among 20,000 training documents ("title. description", no keywords), split into keywords inside
and outside the sample. Comparing the teacher with the trained models shows whether left-out keywords suffer
from the sample.

## Reusing the teacher embeddings

The teacher embeddings stay in `cache/teacher/store-<key>/`; nothing in training deletes them. For other projects,
`m2vtrain export-embeddings <configs> --output <folder>` writes them as parquet (`text`, `kind` =
document/term/wikipedia, `document_id`, `embedding`) plus `manifest.json`, without a GPU and without encoding anything.
Only training-split texts are included; they are document embeddings without prefix (arctic embeds queries with
`query: `).

## Training time (estimate)

From `m2vtrain prepare` on the GPU PC (2026-12-26): 411,411 documents (390,660 train, 20,751 test), about 30 training
texts per document and 17.9M possible pairs. Caps raised on 2026-12-26 to 6M texts and 4M pairs for all three models.
All profiles share one teacher store. With the Qwen3-4B rates on the same hardware (18 tokenlearn, 15 pair epochs):
standard 512 about 21 h, small 256 about 17.5 h, max 1024 about 24 h (1M Wikipedia leads included), plus 2.5–4.5 h
teacher embeddings once; int8
sizes 282 / 123 / 666 MB. With `start-arctic` the standard model is done after about 24–26 h, max after 27–29 h and
the whole series after about 41–43 h.
