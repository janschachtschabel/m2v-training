# Education models with arctic-embed-l-v2.0 as teacher

*Deutsch: [README.de.md](README.de.md)*

Teacher: [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0)
(Apache 2.0, 568M parameters, XLM-R tokenizer, CLS pooling, `query: ` prefix for queries only).

Training data: all six synthetic datasets (CC BY 4.0, one schema, duplicates across them are dropped), optionally
the Wikipedia leads (CC BY-SA 4.0), plus `data/keywords.txt` (terms only): the 50k dataset (all five sectors) and
the per-sector datasets school-180k, university-100k, vocational-50k, adult-education-19k and early-childhood-5k
from [JanSchachtschabel](https://huggingface.co/JanSchachtschabel); `wikipedia-de-einleitungen` only for
`m3-512-wiki`.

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

## The models

Settings follow the earlier measurements: 256 -> 512 dimensions gave 2–4 points, 512 -> 1024 only 1–1.5; int8 costs
practically nothing and halves the size against float16; more vocabulary helps search but hurts subject
classification; vocabulary quantization costs quality and speed and stays off; train to convergence (early stopping
with patience 5, up to 40 epochs).

| Config | Dimensions | Format | Data | Purpose |
|---|---|---|---|---|
| `m1-256.json` | 256 | int8 | education | small and fast, the first model |
| `m2-512.json` | 512 | int8 | education | good compromise |
| `m3-512-wiki.json` | 512 | int8 | education + Wikipedia | measures "more data" against m2 |
| `m4-1024.json` | 1024 | int8 | education | reserve: maximum quality |
| `smoke.json` | 256 | int8 | 3,000 documents, 2,000 Wikipedia texts | checks GPUs and pipeline in minutes |

Every run is compared on the same test split with the teacher itself, `intfloat/multilingual-e5-small`,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `minishlab/potion-multilingual-128M`,
`JanSchachtschabel/m2v-gte-256-edu` and `-v2`, and TF-IDF, with raw and base-form input. e5 and the teacher get
their prefixes (`query: ` / `passage: `).

## Running on the GPU PC (Windows)

```powershell
.\scripts\server.ps1 update
# no GPU: load and count the data, estimate size and time (report in runs\prepare-*.json)
.venv\Scripts\python.exe -m m2vtrain prepare configs\arctic-edu\m1-256.json configs\arctic-edu\m2-512.json configs\arctic-edu\m3-512-wiki.json
# optional smoke test (minutes, both GPUs)
.\scripts\server.ps1 start configs\arctic-edu\smoke.json
# everything: teacher embeddings of all three models on both GPUs, then GPU 0: m1 and m3, GPU 1: m2
.\scripts\server.ps1 start-arctic
```

`start-arctic` keeps both cards busy: `m2vtrain embed` first encodes the texts of all three runs in one pass, split
across both GPUs (shared texts once), then two queues train side by side, one per GPU, from the warm cache.
