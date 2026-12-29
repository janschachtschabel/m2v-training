# Konfiguration

*English: [../en/configuration.md](../en/configuration.md)*

Eine Laufkonfiguration ist eine JSON-Datei. Nötig sind nur `name`, eine Datenquelle (`synthetic.enabled: true`
und/oder `data_files`) und die Werte, die vom Standard abweichen; `python -m m2vtrain init-config` schreibt eine
vollständige Datei. Jeder Lauf speichert seine komplette Konfiguration in `runs/<lauf>/config.json`;
`python -m m2vtrain run runs/<lauf>/config.json` wiederholt ihn. Unbekannte Schlüssel und falsche Typen werden mit
einer Fehlermeldung abgelehnt.

## Daten

| Schlüssel | Standard | Bedeutung |
|---|---|---|
| `name` | – | Name von Lauf- und Modellordner, Vorschlag für den Hub-Namen |
| `data_files` | `[]` | lokale Exporte (`;`-getrenntes CSV, `.csv.gz`); Platzhalter erlaubt; mit synthetischem Datensatz optional |
| `synthetic.enabled` | `false` | synthetischen Datensatz verwenden |
| `synthetic.dataset` | `JanSchachtschabel/synthetic-german-educational-materials-50k` | Hub-Name, lokaler Ordner oder Parquet-Datei |
| `synthetic.datasets` | `[]` | mehrere Datensätze mit demselben Schema (z. B. die Bildungsbereichs-Datensätze); ersetzt `dataset` |
| `synthetic.deduplicate` | `true` | Datensätze, deren ID oder Titel und Beschreibung schon in einem früheren Datensatz vorkamen, überspringen |
| `synthetic.revision` | `null` | feste Hub-Revision (Commit oder Tag) für Reproduzierbarkeit |
| `synthetic.splits` | alle drei | welche Teile des Datensatzes gelesen werden (getrennt wird von `m2vtrain`) |
| `synthetic.use_fulltext`, `fulltext_chunk_chars` | `true`, 1200 | Volltexte als Tokenlearn-Texte und fürs Vokabular, in Abschnitten aus ganzen Absätzen |
| `synthetic.use_questions`, `max_questions_per_doc` | `true`, 3 | Fragen als Tokenlearn-Texte und Paare Frage → Dokument |
| `synthetic.use_answers` | `false` | Antworten als zusätzliche Tokenlearn-Texte und Paare Frage -> Antwort |
| `synthetic.use_metadata` | `false` | ein zusätzlicher Trainingstext pro Datensatz aus allen Klassifikationen (Fach, Thema, Zielgruppe, Bildungsstufe, Materialart, Bildungsbereich, Beruf, Lernort, Sozialform …) |
| `synthetic.metadata_pairs` | `false` | dazu ein Paar Metadaten-Text → Dokument (für Facetten-Suchen) |
| `synthetic.use_search_queries` | `false` | Suchanfragen als Tokenlearn-Texte und Paare Anfrage → Dokument (die Evaluation nutzt sie immer) |
| `synthetic.use_learning_objectives` | `false` | Lernziele als Tokenlearn-Texte und Paare Lernziel → Dokument |
| `synthetic.use_entities` | `false` | Entitäten und Fachbegriffe als Paare Name → Dokument; Namen in mindestens `entity_min_docs` (2) Datensätzen werden Tokenlearn-Begriffe, mit ihren Schreibweisen im Text als Varianten, höchstens `max_entity_terms` |
| `synthetic.include_fictional_entities`, `max_entities_per_doc` | `false`, `null` | erfundene Namen der generierten Texte mitnehmen; Entitäten pro Datensatz begrenzen |
| `wikipedia.enabled` | `false` | Einleitungen der deutschen Wikipedia ([JanSchachtschabel/wikipedia-de-einleitungen](https://huggingface.co/datasets/JanSchachtschabel/wikipedia-de-einleitungen), CC BY-SA 4.0) als zusätzliche Trainingstexte; nie in der Evaluation |
| `wikipedia.field`, `chunk_chars` | `excerpt`, 1200 | `excerpt` (bis 600 Zeichen) oder `text` (ganze Einleitung, in Abschnitten) |
| `wikipedia.max_articles`, `min_chars` | 300000, 80 | Stichprobe der Artikel, zu kurze Texte weglassen |
| `wikipedia.tokenlearn`, `pairs`, `add_to_vocabulary` | `true`, `true`, `false` | als Tokenlearn-Texte, als Paare Titel → Text, fürs Vokabular |
| `synthetic.max_documents` | `null` | Stichprobe (Schnelltests) |
| `keyword_lists.files` | `[]` | Keyword-Listen, ein Begriff pro Zeile |
| `keyword_lists.min_count`, `max_keywords` | 1, `null` | nach der Anzahl-Spalte filtern, Zahl der Begriffe begrenzen |
| `keyword_lists.add_to_vocabulary`, `tokenlearn`, `lowercase_inputs`, `lemma_inputs`, `pairs` | alle `true` | wie die Begriffe genutzt werden, siehe [daten-und-lizenzen.md](daten-und-lizenzen.md) |
| `keyword_lists.max_docs_per_keyword` | 3 | Dokumente pro Begriff für Paare Begriff → Dokument |
| `data.languages` | `["de"]` | Sprachen, die aus lokalen Exporten übernommen werden |
| `data.*` | | weitere Bereinigung lokaler Exporte (Spracherkennung, Beschreibungslänge, Boilerplate, Stoppliste) |

## Aufteilung und Evaluation

| Schlüssel | Standard | Bedeutung |
|---|---|---|
| `test_fraction` | 0.05 | zurückgehaltener Anteil beim einfachen Testteil |
| `cross_validation.folds` | 0 | 0: einfacher Testteil; 2–20: k-Fold |
| `cross_validation.final_model` | `true` | nach den Folds ein Modell auf allen Dokumenten trainieren und speichern |
| `cross_validation.shared_vocabulary` | `false` | ein Vokabular und eine Destillation für alle Folds (schneller, leicht optimistisch) |
| `seed` | 42 | Seed für Aufteilung, Stichproben und Training |
| `eval.*` | | Anzahl Anfragen, Optionen der Fach-Klassifikation |
| `eval.probe_fields` | `[]` | weitere Klassifikationen mit eigener Probe wie das Fach, z. B. `education_sector`, `content_type`, `educational_context`, `target_group` |
| `eval.max_search_queries`, `max_entity_queries` | 2000, 1000 | Anfragen der Suchanfragen- und Entitäten-Aufgabe |
| `eval_modes` | `["raw", "lemma"]` | Eingabearten der Evaluation |
| `baseline_models` | `[]` | Model2Vec- oder Sentence-Transformers-Modelle zum Vergleich; e5 und arctic-embed bekommen automatisch ihre Präfixe (`query: `, `passage: `) |
| `evaluate_teacher` | `false` | auch den Lehrer bewerten (langsam) |

## Lehrer

| Schlüssel | Standard | Bedeutung |
|---|---|---|
| `teacher.model_name` | `Alibaba-NLP/gte-multilingual-base` | Hub-Name oder lokaler Pfad |
| `teacher.trust_remote_code` | `true` bei gte | nur für Modelle mit eigenem Code |
| `teacher.pooling` | `mean` | Pooling bei der Destillation: `mean`, `last` (Decoder wie Qwen3), `first` (CLS), `pooler` |
| `teacher.document_prefix` | `""` | Text vor jedem Dokument, z. B. `"passage: "` bei e5 |
| `teacher.query_prefix` | `""` | Text vor Anfragen, nur wenn der Lehrer selbst bewertet wird (`"query: "` bei arctic-embed und e5) |
| `teacher.cache_dtype` | `float32` | `float16` halbiert Plattenplatz der Lehrer-Embeddings und den Speicher der Ziele |
| `teacher.batch_size` | 64 | Texte pro Lehrer-Schritt |
| `teacher.max_seq_length` | `null` | Lehrer-Eingabe in Tokens begrenzen (Speicher wächst quadratisch mit der Länge) |
| `teacher.dtype` | `auto` | `float16`/`bfloat16` halbieren auf der GPU Speicher und Zeit; die CPU nutzt immer float32 |
| `teacher.device` | `null` (automatisch) | `cuda`, `cuda:0`, `cpu`, `mps` |
| `teacher.devices` | `[]` | mehrere GPUs für die Lehrer-Embeddings, z. B. `["cuda:0", "cuda:1"]`: je eine Lehrer-Kopie pro GPU, die Texte werden gleichmäßig verteilt; ändert den Cache-Schlüssel nicht ([zwei-gpus.md](zwei-gpus.md)) |

Lehrer-Embeddings liegen pro Text in `cache/teacher/store-<schlüssel>/`: Jeder Lauf mit demselben Lehrer, Präfix,
`max_seq_length`, `dtype` und `cache_dtype` nutzt die schon berechneten Texte, auch wenn sich seine übrigen Texte
unterscheiden (andere Dimensionen, mehr Daten, andere Folds). `m2vtrain embed <config…>` berechnet sie für mehrere
Läufe in einem Durchgang; `m2vtrain prepare <config…>` zählt ohne GPU, wie viele noch fehlen. Ganze Cache-Dateien
älterer Versionen (`<hash>.npy`) werden weiter gelesen.

## Modell und Training

| Schlüssel | Standard | Bedeutung |
|---|---|---|
| `pca_dims` | 256 | Dimensionen des statischen Modells |
| `vocab.max_vocab_size` | 200000 | Obergrenze für zusätzliches Vokabular (Keywords bleiben immer) |
| `vocab.min_word_count`, `keyword_min_docs` | 5, 3 | Mindesthäufigkeit von Korpuswörtern und Dokument-Keywords |
| `vocab.add_lemmas`, `add_lowercase_variants`, `include_keywords` | `true` | welche Einträge dazukommen |
| `vocab.include_entities` | `false` | Entitäten der synthetischen Datensätze zählen wie Keywords (mehr Vokabular) |
| `input_mode`, `lemma_share` | `mixed`, 0.5 | Eingabe des statischen Modells beim Training: `raw`, `lemma` oder gemischt |
| `tokenlearn.enabled`, `max_texts` | `true`, `null` | Tokenlearn auf (allen) Texten; bei einer Obergrenze bleibt der Haupttext jedes Dokuments immer drin, der Rest wird gezogen |
| `tokenlearn.train.*` | Lernrate 1e-3, Early Stopping 5 | `max_epochs`, `min_epochs`, `early_stopping_patience` (zählt Prüfungen, etwa 4 pro Epoche, Verbesserung ≥ 0,001), `learning_rate`, `batch_size`, `device` |
| `pairs.enabled`, `max_pairs` | `false`, 500000 | kontrastives Paar-Training und seine Obergrenze (`null`: alle Paare) |
| `pairs.train.*` | Lernrate 1e-4, Early Stopping 5 | wie oben |
| `*.train.sparse_embeddings`, `optimizer_states_on_cpu` | `false`, `false` | Embedding-Tabelle sparse trainieren (nur die Zeilen der Tokens im Batch), Adam-Zustände dazu im Arbeitsspeicher; für großes Vokabular, siehe unten |
| `quantize_to` | `float16` | Speicherformat: `float32`, `float16`, `int8` |
| `vocabulary_quantization` | `null` | Vokabular auf so viele Vektoren clustern (kleineres Modell) |

### Großes Vokabular: `sparse_embeddings`

Beim normalen Training (model2vec) liegen die ganze Embedding-Tabelle, ihr Gradient, beide Adam-Zustände und
der beste Checkpoint auf der GPU: etwa 20 Byte pro Wert (Tokens × Dimensionen) plus rund 2,2 GB. Auf 16 GB
passen so etwa 1,3 Mio. Tokens bei 512 und 670.000 bei 1024 Dimensionen (Tokens = Tokenizer des Lehrers plus
zusätzliches Vokabular).

`"train": {"sparse_embeddings": true}` (in `tokenlearn` und/oder `pairs`) trainiert die Tabelle sparse: Jeder
Schritt berechnet nur für die Zeilen der Tokens im Batch Gradienten und aktualisiert nur diese mit Adam (lazy
Adam). Der beste Checkpoint liegt im Arbeitsspeicher. Das sind 12 Byte pro Wert auf der GPU. Mit
`"optimizer_states_on_cpu": true` liegen auch die Adam-Zustände im Arbeitsspeicher, auf der GPU bleibt nur die
Tabelle (4 Byte pro Wert); dafür werden pro Schritt die Zeilen des Batches kopiert.

| Dimensionen | normal | `sparse_embeddings` | + `optimizer_states_on_cpu` |
|---:|---:|---:|---:|
| 256 | 2,7 Mio. | 4,5 Mio. | 13 Mio. |
| 512 | 1,3 Mio. | 2,2 Mio. | 6,7 Mio. |
| 1024 | 0,67 Mio. | 1,1 Mio. | 3,3 Mio. |

Größtes Vokabular auf 16 GB (Schätzung). `python -m m2vtrain memory --dims 512 --tokens 1000000 2000000` zeigt
die Schätzung für beliebige Größen, `prepare` nennt sie für jeden Lauf. Mit den Adam-Zuständen im
Arbeitsspeicher belegen Tabellenkopien, Checkpoint und Zustände dort etwa 20 Byte pro Wert (normal 8; 2 Mio. × 512:
20 GB statt 8 GB), zusätzlich zu Texten und Lehrer-Vektoren.
`scripts/experiments/sparse_memory.py` misst Speicher und Geschwindigkeit auf der GPU mit synthetischen Daten.

Gemessen mit diesem Skript auf einer RTX 5060 Ti (16 GB, Dez. 2026; synthetische Texte, Batch 512, 67 Tokens
pro Text; Spitze laut `torch.cuda.max_memory_allocated`, Schritte pro Sekunde):

| Tokens × Dim. | normal | `sparse_embeddings` | + `optimizer_states_on_cpu` |
|---|---:|---:|---:|
| 1 Mio. × 512 | 12,4 GB · 4,6/s | 6,3 GB · 10,3/s | 2,2 GB · 8,5/s |
| 2 Mio. × 512 | – | 12,5 GB · 8,0/s | 4,3 GB · 8,3/s |
| 600.000 × 1024 | 14,8 GB · 5,1/s | 7,6 GB · 13,9/s | 2,7 GB · 7,2/s |
| 1 Mio. × 1024 | – | 12,5 GB · 8,0/s | 4,3 GB · 5,9/s |

Sparse ist also nicht nur kleiner, sondern auch 2–3× schneller, weil Adam nicht mehr in jedem Schritt die ganze
Tabelle anfasst. Mit den Zuständen im Arbeitsspeicher kostet jeder Schritt etwas Kopierzeit, ist aber immer
noch schneller als normal. Die Schätzung liegt meist etwas über der Messung, nur bei normalem Training mit 1024
Dimensionen knapp darunter (14,5 statt 14,8 GB).

Lazy Adam ist für jede Zeile, die im Schritt vorkommt, genau Adam. Eine Zeile, die nicht vorkommt, bleibt
stehen, wo normales Adam sie mit dem abklingenden Momentum noch etwas weiterschiebt. Kommt jedes Token in
jedem Batch vor, ist das Ergebnis mit dem normalen Training identisch (getestet); sonst liegt es sehr nahe
(Probe auf der CPU: Kosinus 0,961 statt 0,959). Tokens, die in keinem Trainingstext vorkommen, bleiben in
beiden Fällen unverändert. Größeres Vokabular verlängert außerdem die Destillation (ein Lehrer-Durchlauf pro
Token) und vergrößert das Modell.

## Model Card und Pfade

| Schlüssel | Standard | Bedeutung |
|---|---|---|
| `license` | `apache-2.0` | Lizenz in der Card; zum Lehrer passend wählen |
| `card.data_description` | `""` | ersetzt den automatischen Text über die Trainingsdaten |
| `card.show_data_facts` | `false` | Dokument- und Vokabularzahlen zeigen (nur bei öffentlichen Daten) |
| `runs_dir`, `models_dir`, `cache_dir` | `runs`, `models`, `cache` | Ausgabeordner |

## Fertige Konfigurationen

| Datei | Zweck |
|---|---|
| `configs/smoke-test-cpu.json` | kleiner 3-Fold-Lauf auf der CPU, prüft die ganze Pipeline |
| `configs/rtx5060ti-01-gte-reference.json` | bisheriger Lehrer auf der neuen Datenbasis, 3-Fold |
| `configs/rtx5060ti-02-bge-m3.json` | bge-m3, 3-Fold |
| `configs/rtx5060ti-03-arctic-embed-l-v2.json` | arctic-embed-l-v2.0, 3-Fold |
| `configs/rtx5060ti-04-qwen3-embedding-0.6b.json` | Qwen3-Embedding-0.6B, 3-Fold |
| `configs/rtx5060ti-05-qwen3-embedding-4b.json` | Qwen3-Embedding-4B, 3-Fold |
| `configs/rtx5060ti-final-5fold.json` | 5-Fold-Schätzung plus finales Modell auf allen Daten (Qwen3-Embedding-4B; durch den Gewinner ersetzen) |
| `configs/dual-gpu/final-5fold-qwen3-4b.json` | wie oben, Lehrer-Embeddings auf beiden GPUs eines PCs mit zwei Karten |
| `configs/dual-gpu/final-5fold-qwen3-4b-512.json` | dasselbe mit 512 Dimensionen (nutzt die gespeicherten Lehrer-Embeddings des 256er-Laufs) |
| `configs/qwen3-4b-edu/full.json` | ein Lauf auf beiden GPUs: Qwen3-Embedding-4B, alle Keywords, Volltexte, Beschreibungen, Fragen, Antworten und Metadaten, einzelner Hold-out-Split |
| `configs/qwen3-4b-edu/smoke.json` | dieselbe Rezeptur auf 1.200 Datensätzen, prüft die GPU-Einrichtung in Minuten |
| `configs/arctic-edu/*.json` | arctic-embed-l-v2.0 als Lehrer, alle sechs synthetischen Datensätze mit allen Feldern und 1 Mio. Wikipedia-Einleitungen: Serie aus Klein (256), Standard (512, zuerst) und Max. Qualität (1024), jeweils int8; siehe [configs/arctic-edu/README.de.md](../../configs/arctic-edu/README.de.md) |
| `configs/experiments/*.json` | Kurzläufe auf 8.000 Datensätzen (Dimensionen, Vokabular, PCA ohne Training); Ergebnisse in [experimente.md](experimente.md) |

Alle erwarten `data/keywords.txt`; ohne `keyword_lists` wird nur mit dem synthetischen Datensatz trainiert.
