# Qwen3-Embedding-4B on the synthetic education dataset

Configs for a Model2Vec model distilled from [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B)
and trained on [JanSchachtschabel/synthetic-german-educational-materials-50k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-50k)
(CC BY 4.0): keywords, titles, descriptions, full texts, questions, answers and metadata labels.

| File | Purpose | Time on 2x RTX 5060 Ti 16 GB |
|---|---|---|
| `smoke.json` | 1,200 records, checks GPU setup and the whole pipeline | about 7 min |
| `full.json` | all 50,000 records, 256 dimensions, 250k extra vocabulary, single held-out 5 % split | distillation about 12 min, teacher embeddings about 2 h, then tokenlearn, pair training and evaluation |

The teacher embeddings run on both GPUs (`teacher.devices`); distillation, tokenlearn and pair training use GPU 0.
Finished teacher chunks are cached in `cache/teacher/`, so a restarted run continues where it stopped.

## Run (Windows, from the repository folder)

```powershell
# once: venv, torch cu128, package, GPU check
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1

# keyword list from the dataset's official train split (data/ is not committed)
.venv\Scripts\python.exe -m m2vtrain extract-keywords --synthetic data\keywords.txt --min-docs 3

# optional smoke test, then the full run; both run detached from the terminal
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_detached.ps1 configs\qwen3-4b-edu\smoke.json
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_detached.ps1 configs\qwen3-4b-edu\full.json
```

Watch it:

```powershell
.venv\Scripts\python.exe -m m2vtrain status
Get-Content (Get-ChildItem runs\*edu-full\run.log | Sort-Object LastWriteTime | Select-Object -Last 1) -Tail 20 -Wait
nvidia-smi -l 10
```

## Validation and comparison

The run ends with its own evaluation on the held-out test split (documents of the same topic never cross the
split). The new model, the baselines `JanSchachtschabel/m2v-gte-256-edu-v2` and `minishlab/potion-multilingual-128M`,
and TF-IDF are scored on the same test documents, with raw input and with noun base forms ("lemma"):

```powershell
$run = (Get-ChildItem runs\*edu-full -Directory | Sort-Object Name | Select-Object -Last 1).FullName
.venv\Scripts\python.exe -m m2vtrain compare $run              # raw text
.venv\Scripts\python.exe -m m2vtrain compare $run --mode lemma # noun base forms
```

All metrics are in `runs\<run>\eval.json`; the model card `models\<run>\README.md` shows the same table and the
dataset attribution. Compare against the baseline rows of this run, not against the numbers on the
m2v-gte-256-edu-v2 model page: those were measured on a different test set.

To rewrite a finished run's card with the current code (e.g. after card changes):

```powershell
.venv\Scripts\python.exe -m m2vtrain write-card $run
```
