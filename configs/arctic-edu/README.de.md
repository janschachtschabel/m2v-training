# Bildungsmodelle mit arctic-embed-l-v2.0 als Lehrer

*English: [README.md](README.md)*

Lehrer: [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0)
(Apache 2.0, 568M Parameter, XLM-R-Tokenizer, CLS-Pooling, Präfix `query: ` nur für Anfragen).

Trainingsdaten: alle sechs synthetischen Datensätze (CC BY 4.0, gleiches Schema, Duplikate zwischen ihnen werden
entfernt), 1 Mio. Wikipedia-Einleitungen (CC BY-SA 4.0), dazu `data/keywords.txt` (nur Begriffe):

| Datensatz | Bereich |
|---|---|
| [synthetic-german-educational-materials-50k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-50k) | alle fünf Bereiche |
| […-school-180k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-school-180k) | Schule |
| […-university-100k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-university-100k) | Hochschule |
| […-vocational-50k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-vocational-50k) | Berufliche Bildung |
| […-adult-education-19k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-adult-education-19k) | Erwachsenenbildung |
| […-early-childhood-5k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-early-childhood-5k) | Frühkindliche Bildung |
| [wikipedia-de-einleitungen](https://huggingface.co/datasets/JanSchachtschabel/wikipedia-de-einleitungen) | alle drei Modelle: 1 Mio. Einleitungen (CC BY-SA 4.0) |

## Was aus den Datensätzen ins Training geht

| Feld | Tokenlearn (Lehrer-Ziel) | Paare (kontrastiv) | Vokabular | Evaluation |
|---|---|---|---|---|
| Titel, Beschreibung, Keywords | Haupttext jedes Dokuments | Keyword → Dokument, Titel → Beschreibung | ja | Keyword-Suche, Titel → Beschreibung |
| Volltext | Abschnitte zu 1.200 Zeichen | Keyword-Liste → erwähnende Dokumente | ja | – |
| Fragen, Antworten | ja | Frage → Dokument, Frage → Antwort | – | Fragesuche |
| Suchanfragen | ja | Anfrage → Dokument | ja | Suchanfragen-Suche (`search_*`) |
| Lernziele | ja | Lernziel → Dokument | ja | – |
| Entitäten und Fachbegriffe (ohne erfundene) | Begriffe aus ≥ 2 Dokumenten, mit Klein-, Grund- und Textschreibweisen | Name → Dokument (bis 15 pro Dokument) | nein (normales Vokabular) | Entitäten-Suche (`entity_*`) |
| Klassifikationen (Fach, Bereich, Materialart, Zielgruppe, Stufe, Beruf, Lernort, Sozialform …) | ein Metadaten-Text pro Dokument | Metadaten-Text → Dokument | ja | Proben für Fach, Bereich, Materialart, Bildungskontext, Zielgruppe |
| Wikipedia (alle drei Modelle) | 1.000.000 Einleitungen | Titel → Einleitung | nein | – |

## Die Serie

Drei Modelle mit denselben Daten und demselben Lehrer, also auch denselben Lehrer-Embeddings (einmal berechnet, von
allen genutzt). Die Profile folgen den bisherigen Messungen: 256 → 512 Dimensionen bringt 2–4 Punkte, 512 → 1024
nur noch 1–1,5; int8 kostet praktisch nichts, halbiert die Größe gegenüber float16 und ist auf der CPU bei 512
Dimensionen sogar am schnellsten; mehr Vokabular hilft der Suche und kostet 2–3 Punkte Fach-F1; Vokabular-Quantisierung
kostet etwa so viel Qualität, wie sie an Größe spart, und macht das Einbetten 40–50 % langsamer, sie bleibt aus.

| | Klein (`small-256.json`) | Standard (`standard-512.json`, zuerst) | Max. Qualität (`max-1024.json`) |
|---|---|---|---|
| Name | `m2v-arctic-256-edu` | `m2v-arctic-512-edu` | `m2v-arctic-1024-edu` |
| `pca_dims` | 256 | 512 | 1024 |
| `vocab.min_word_count` / `keyword_min_docs` / `max_vocab_size` | 10 / 3 / 150.000 | 5 / 3 / 300.000 | 3 / 2 / 400.000 |
| `quantize_to` | int8 | int8 | int8 |

Für alle drei gleich: Tokenlearn mit bis zu 6 Mio. Texten (der Haupttext jedes Dokuments bleibt immer drin), bis zu
25 Epochen mit Early Stopping nach 3, Lernrate 1e-3; Paar-Training mit bis zu 4 Mio. Paaren, bis zu 20 Epochen,
Geduld 3, Lernrate 1e-4; Eingabe gemischt (Hälfte Rohtext, Hälfte Nomen-Grundformen), SIF 1e-4; einzelner Testteil
von 5 % (nach Thema getrennt, auch über Datensätze hinweg, rund 20.000 Dokumente); Evaluation mit 5.000 Keyword-,
5.000 Fragen- und 5.000 Suchanfragen-Queries, 10.000 Titelpaaren und bis zu 100.000 Trainingsdokumenten für die
Proben. Dazu kommen in allen drei Modellen 1 Mio. zufällig gezogene Wikipedia-Einleitungen (bis 600 Zeichen) als
zusätzliche Lerntexte außerhalb der Obergrenze und als Paare Titel → Einleitung; sie erweitern das Vokabular nicht und
werden nie evaluiert (Jans Entscheidung vom 26.12.: Weltwissen und echte Eigennamen für echte Anfragen).

Verglichen wird jedes Modell auf demselben Testteil mit dem Lehrer selbst, `intfloat/multilingual-e5-small`,
`sentence-transformers/all-MiniLM-L6-v2`, `ibm-granite/granite-embedding-97m-multilingual-r2`,
`minishlab/potion-multilingual-128M` (als Model2Vec-Vergleich) und den anderen Modellen der Serie sowie TF-IDF,
jeweils mit Rohtext und Grundformen. e5 und der Lehrer bekommen ihre Präfixe (`query: ` / `passage: `). Wenn alle drei fertig sind, bekommt
jede Model Card (englisch, mit allen Einstellungen, Messwerten, Quellen und Credits) auch die beiden anderen Modelle
der Serie als Vergleich:

```powershell
$runs = Get-ChildItem runs\*-m2v-arctic-*-edu -Directory | Sort-Object Name
foreach ($run in $runs) {
    $others = $runs | Where-Object { $_.FullName -ne $run.FullName } | ForEach-Object FullName
    .venv\Scripts\python.exe -m m2vtrain write-card $run.FullName --series @others
}
```

## Ablauf auf dem GPU-PC (Windows)

```powershell
# 1. Code holen
.\scripts\server.ps1 update

# 2. Ohne GPU: Daten laden und zählen, Größe und Zeit schätzen (Bericht in runs\prepare-*.json)
.\scripts\server.ps1 prepare-arctic

# 3. Optional: Smoke-Test (wenige Minuten, beide GPUs)
.\scripts\server.ps1 start configs\arctic-edu\smoke.json

# 4. Die Serie: Lehrer-Embeddings auf beiden GPUs, danach GPU 0: Standard, dann Klein; GPU 1: Max. Qualität
.\scripts\server.ps1 start-arctic
.\scripts\server.ps1 status
```

Schritt 4 nutzt beide Karten durchgehend: Zuerst rechnet `m2vtrain embed` die Lehrer-Embeddings aller Texte der
Serie in einem Durchgang, aufgeteilt auf beide GPUs. Danach trainieren zwei Warteschlangen parallel aus dem gefüllten
Cache. Ein abgebrochener Lauf setzt beim nächsten Start dort fort, wo der Cache aufhört. Nur das Standard-Modell:
`.\scripts\server.ps1 start configs\arctic-edu\standard-512.json` (Lehrer auf beiden GPUs, dann GPU 0).

## Deutsche Standard-Benchmarks (MTEB)

Für Bestenlisten vergleichbare Werte: `m2vtrain benchmark` rechnet mit dem `mteb`-Paket den kompletten
Leaderboard-Benchmark MTEB(deu, v1) (19 Aufgaben: Klassifikation, Clustering, Paar-Klassifikation, Reranking,
Retrieval, STS) plus WebFAQ (deutsch), MIRACL deutsch mit harten Negativen und GermanGovService. Vergleichsmodelle
laufen über mteb mit ihren dokumentierten Präfixen; Ergebnisse und mteb-Cache liegen im Ausgabeordner, ein
abgebrochener Lauf setzt fort. Die Karte bekommt daraus eine Grafik mit neun Panels und die Tabellen:

```powershell
.venv\Scripts\pip install -e .[bench]
.venv\Scripts\python.exe -m m2vtrain benchmark --output runs\mteb-de `
  --model m2v-arctic-l-v2-512-de-edu=models\<lauf-512> --model m2v-arctic-l-v2-256-de-edu=models\<lauf-256> `
  --model m2v-arctic-l-v2-1024-de-edu=models\<lauf-1024> --model snowflake-arctic-embed-l-v2.0=Snowflake/snowflake-arctic-embed-l-v2.0 `
  --model granite-97m-r2=ibm-granite/granite-embedding-97m-multilingual-r2 --model multilingual-e5-small=intfloat/multilingual-e5-small `
  --model all-MiniLM-L6-v2=sentence-transformers/all-MiniLM-L6-v2 --model potion-multilingual-128M=minishlab/potion-multilingual-128M
.venv\Scripts\python.exe -m m2vtrain write-card runs\<lauf-512> --series runs\<lauf-256> runs\<lauf-1024> `
  --benchmark runs\mteb-de\results.json --rename m2v-arctic-512-edu=m2v-arctic-l-v2-512-de-edu `
  m2v-arctic-256-edu=m2v-arctic-l-v2-256-de-edu m2v-arctic-1024-edu=m2v-arctic-l-v2-1024-de-edu `
  --author "Jan Schachtschabel" --year 2026
```

## Geschwindigkeit auf der CPU

`m2vtrain speed` misst alle Modelle auf denselben deutschen Texten (Sätze des German STS Benchmark und Passagen aus
je 8 Sätzen), nur auf der CPU: Texte pro Sekunde mit 1 und 8 Threads (`--threads`) und die Latenz einer einzelnen
Anfrage. Jede Messung endet nach 60 s (`--max-seconds`). Die Werte landen in derselben `results.json` wie die
MTEB-Ergebnisse; `write-card --benchmark` bekommt dadurch eine Geschwindigkeitsgrafik und -tabelle. Nur laufen
lassen, wenn sonst nichts die CPU belegt (kein Training, kein MTEB):

```powershell
.venv\Scripts\python.exe -m m2vtrain speed --output runs\mteb-de `
  --model m2v-arctic-l-v2-512-de-edu=models\<lauf-512> --model m2v-arctic-l-v2-256-de-edu=models\<lauf-256> `
  --model m2v-arctic-l-v2-1024-de-edu=models\<lauf-1024> --model snowflake-arctic-embed-l-v2.0=Snowflake/snowflake-arctic-embed-l-v2.0 `
  --model granite-97m-r2=ibm-granite/granite-embedding-97m-multilingual-r2 --model multilingual-e5-small=intfloat/multilingual-e5-small `
  --model all-MiniLM-L6-v2=sentence-transformers/all-MiniLM-L6-v2 --model potion-multilingual-128M=minishlab/potion-multilingual-128M
```

## Keyword-Abdeckung der Paar-Stichprobe

`m2vtrain pair-coverage` baut die Paar-Stichprobe eines Laufs exakt nach (gleiche Daten, Aufteilung und Startwert,
ohne Lehrer), zählt verschiedene Keywords und Keyword-Material-Paare darin nach Häufigkeit (1, 2–5, 6+
Trainingsmaterialien) und misst je Modell, wie gut ein Keyword seine Materialien unter 20.000 Trainingsmaterialien
(„Titel. Beschreibung“, ohne Keywords) findet, getrennt nach Keywords in und außerhalb der Stichprobe. Der
Vergleich mit dem Lehrer zeigt, ob ausgelassene Keywords unter der Stichprobe leiden:

```powershell
.venv\Scripts\python.exe -m m2vtrain pair-coverage runs\<lauf-512>\config.json --device cuda --output runs\coverage-512.json `
  --model snowflake-arctic-embed-l-v2.0=Snowflake/snowflake-arctic-embed-l-v2.0 --model m2v-arctic-l-v2-512-de-edu=models\<lauf-512> `
  --model m2v-arctic-l-v2-1024-de-edu=models\<lauf-1024> --model m2v-arctic-l-v2-256-de-edu=models\<lauf-256>
```

## Testlauf mit allen Daten (`standard-512-all.json`)

Das Standard-Profil mit allen Tokenlearn-Texten (etwa 14,9 Mio.) und allen 18,9 Mio. Paaren, je bis zu 30 Epochen,
`keyword_min_docs` 2 und bis zu 800.000 Vokabular-Einträgen (1.028.169 Tokens, 526 MB int8), auf einer GPU.
Tokenlearn stoppte nach 3 Epochen, das Paar-Training nach 19 (etwa 77 h bei 2,5 Schritten/s). Das Early Stopping von
model2vec vergleicht jede Prüfung mit dem bisher besten Wert (mindestens 0,001 besser), und sein ReduceLROnPlateau
halbiert die Lernrate nach Epochen ohne 3 % Gewinn; beides wird nicht geloggt.

Auf demselben Testteil (rohe Eingabe) ist es für die Suche klar das beste Modell: Keyword nDCG@10 0,653 (Standard
512: 0,599, Max 1024: 0,615), Fragen MRR 0,524, Suche MRR 0,552, Entitäten nDCG 0,592; Fach, Inhaltstyp und
Zielgruppe bleiben auf dem Niveau des Standardmodells. MTEB(deu, v1) 0,460 (Standard 512: 0,465). Die
Keyword-Abdeckung des Testteils zeigte, dass das größere Vokabular höchstens etwa +0,003 des Keyword-Gewinns erklärt:
Er kommt von allen Paaren und dem längeren Training.

## Vokabular ausdünnen ohne neues Training

[scripts/experiments/prune_vocabulary.py](../../scripts/experiments/prune_vocabulary.py) zählt, wie oft jeder Token in
den Trainingstexten eines Laufs entsteht (`count`), schreibt eine Kopie des Modells mit den häufigsten Tokens
(`prune --size`; Sondertokens, Einzelzeichen und alle Keywords bleiben immer) und vergleicht sie mit dem Original
(`check`). Den meisten Arbeitsspeicher eines großen Modells braucht der Tokenizer (etwa 1,7 KB pro Token), nicht die
int8-Vektoren. Für das 512er mit allen Daten (rohe Eingabe, gleicher Testteil):

| Tokens | RAM | Laden | Keyword nDCG@10 | Keyword klein | Fragen MRR | Suche MRR | Entitäten nDCG | Fach F1 |
|---|---|---|---|---|---|---|---|---|
| 1.028.169 | 2,52 GB | 17,6 s | 0,653 | 0,520 | 0,524 | 0,552 | 0,592 | 0,624 |
| 800.000 | 2,15 GB | 13,5 s | 0,653 | 0,519 | 0,524 | 0,552 | 0,592 | 0,623 |
| 539.000 | 1,60 GB | 9,9 s | 0,652 | 0,514 | 0,525 | 0,546 | 0,592 | 0,621 |
| 450.000 | 1,38 GB | 8,2 s | 0,652 | 0,513 | 0,525 | 0,543 | 0,588 | 0,618 |
| Standard 512 (etwa 539.000) | 1,39 GB | 8,9 s | 0,599 | 0,465 | 0,498 | 0,526 | 0,536 | 0,617 |

Alle 334.991 Keyword-Tokens bleiben in jeder Größe; MTEB(deu) der 539k-Kopie 0,4595 (voll: 0,460). Texte, deren Tokens
alle erhalten bleiben, bekommen exakt dasselbe Embedding (450k: 80 % der Testtexte). Laden mit `dimensionality=256`
(Keyword 0,623, Inhaltstyp F1 0,572 statt 0,763) und Vokabular-Quantisierung auf 100k Cluster (Keyword 0,461) sind
deutlich schlechter und sparen weniger, weil der Tokenizer bleibt.

## Lehrer-Embeddings weiterverwenden

Die Lehrer-Embeddings bleiben im Store `cache/teacher/store-<schlüssel>/` liegen; nichts im Training löscht sie.
Für andere Projekte schreibt `export-embeddings` sie als Parquet (Spalten `text`, `kind` = document/term/wikipedia,
`document_id`, `embedding` als float16-Vektor mit 1024 Werten) plus `manifest.json` mit Lehrer, Präfixen und Zählungen.
Es rechnet nichts neu und braucht keine GPU:

```powershell
.venv\Scripts\python.exe -m m2vtrain export-embeddings configs\arctic-edu\standard-512.json configs\arctic-edu\small-256.json configs\arctic-edu\max-1024.json --output exports\arctic-l-v2-de-edu-embeddings
```

Enthalten sind nur Texte des Trainingsteils (die Testdokumente werden nie eingebettet). Die Embeddings sind
Dokument-Embeddings ohne Präfix; Anfragen bettet arctic mit `query: ` ein.

## Trainingszeit (Schätzung)

Zahlen aus `m2vtrain prepare` auf dem GPU-PC (26.12.2026): 411.411 Dokumente (390.660 Training, 20.751 Test), rund
30 Lerntexte pro Dokument (Haupttext, Metadaten, Volltext-Stücke, 10 Fragen, 10 Antworten, 6 Suchanfragen, 3 Lernziele)
und 17,9 Mio. mögliche Paare. Mit den alten Obergrenzen (3 Mio. Texte, 2 Mio. Paare) waren es 3,38 Mio.
Tokenlearn-Beispiele und 3,03 Mio. verschiedene Lehrertexte (im Mittel 67 Tokens, keiner abgeschnitten). Jan hat am
26.12. auf 6 Mio. Texte und 4 Mio. Paare für alle drei Modelle erhöht, weil die Datenmenge der größte Hebel war. Alle
Profile nutzen denselben Lehrer-Store. Raten: Qwen3-4B-Lauf vom 8.11. auf derselben Hardware (Tokenlearn 0,23 ms pro
Beispiel und Epoche, Paare 0,45 ms pro Paar und Epoche bei 256 Dimensionen, etwa 20 % mehr pro Verdopplung), 18
Tokenlearn- und 15 Paar-Epochen; mit mehr Daten pro Epoche stoppt das Training oft früher.

| Schritt | Standard 512 | Klein 256 | Max. 1024 |
|---|---|---|---|
| Lehrer-Embeddings (einmal für alle, beide GPUs, ~7 Mio. Texte) | 2,5–4,5 h | aus dem Cache | aus dem Cache |
| Destillation | 10 min | 10 min | 10 min |
| Tokenlearn (~7,4 Mio. Beispiele inkl. Wikipedia) | ~10,2 h | ~8,4 h | ~11,9 h |
| Paar-Training (4 Mio. Paare) | ~9,0 h | ~7,5 h | ~10,5 h |
| Evaluation | 1,5 h | 1,5 h | 1,5 h |
| **zusammen ohne Lehrer** | **~21 h** | **~17,5 h** | **~24 h** |
| Modellgröße (int8) | 282 MB | 123 MB | 666 MB |

Mit `start-arctic` ist das Standard-Modell nach etwa 24–26 Stunden fertig, Max. Qualität auf GPU 1 nach etwa
27–29 Stunden und die ganze Serie mit dem Klein-Modell auf GPU 0 nach etwa 41–43 Stunden. Die echte Lehrer-Rate zeigt
der erste Lauf im Log (`Teacher part: … texts/s`).
