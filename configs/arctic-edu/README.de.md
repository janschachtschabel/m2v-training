# Bildungsmodelle mit arctic-embed-l-v2.0 als Lehrer

*English: [README.md](README.md)*

Lehrer: [Snowflake/snowflake-arctic-embed-l-v2.0](https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0)
(Apache 2.0, 568M Parameter, XLM-R-Tokenizer, CLS-Pooling, Präfix `query: ` nur für Anfragen).

Trainingsdaten: alle sechs synthetischen Datensätze (CC BY 4.0, gleiches Schema, Duplikate zwischen ihnen werden
entfernt), optional die Wikipedia-Einleitungen (CC BY-SA 4.0), dazu `data/keywords.txt` (nur Begriffe):

| Datensatz | Bereich |
|---|---|
| [synthetic-german-educational-materials-50k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-50k) | alle fünf Bereiche |
| […-school-180k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-school-180k) | Schule |
| […-university-100k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-university-100k) | Hochschule |
| […-vocational-50k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-vocational-50k) | Berufliche Bildung |
| […-adult-education-19k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-adult-education-19k) | Erwachsenenbildung |
| […-early-childhood-5k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-early-childhood-5k) | Frühkindliche Bildung |
| [wikipedia-de-einleitungen](https://huggingface.co/datasets/JanSchachtschabel/wikipedia-de-einleitungen) | nur `m3-512-wiki` |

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
| Wikipedia (nur m3) | 500.000 Einleitungen | Titel → Einleitung | nein | – |

## Die Modelle

Die Einstellungen folgen den bisherigen Messungen: 256 → 512 Dimensionen bringt 2–4 Punkte, 512 → 1024 nur noch
1–1,5; int8 kostet praktisch nichts und halbiert die Größe gegenüber float16; mehr Vokabular hilft der Suche, schadet
aber der Fach-Klassifikation; Vokabular-Quantisierung kostet Qualität und Geschwindigkeit und bleibt aus; bis zur
Konvergenz trainieren (Early Stopping mit Geduld 5, bis zu 40 Epochen).

| Config | Dimensionen | Format | Daten | Zweck |
|---|---|---|---|---|
| `m1-256.json` | 256 | int8 | Bildung | klein und schnell, das erste Modell |
| `m2-512.json` | 512 | int8 | Bildung | guter Kompromiss |
| `m3-512-wiki.json` | 512 | int8 | Bildung + Wikipedia | misst den Hebel „mehr Daten“ gegen m2 |
| `m4-1024.json` | 1024 | int8 | Bildung | Reserve: maximale Qualität |
| `smoke.json` | 256 | int8 | 3.000 Dokumente, 2.000 Wikipedia-Texte | prüft GPUs und Pipeline in Minuten |

Gemeinsam: Eingabe gemischt (Hälfte Rohtext, Hälfte Nomen-Grundformen), Vokabular mit Grund- und Kleinschreibformen
(`min_word_count` 5), bis zu 4 Mio. Tokenlearn-Texte (der Haupttext jedes Dokuments bleibt immer drin) und 4 Mio.
Paare, einzelner Testteil von 5 % (nach Thema getrennt, auch über Datensätze hinweg).

Verglichen wird jeder Lauf auf demselben Testteil mit: dem Lehrer selbst, `intfloat/multilingual-e5-small`,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `minishlab/potion-multilingual-128M`,
`JanSchachtschabel/m2v-gte-256-edu` und `-v2` sowie TF-IDF, jeweils mit Rohtext und Grundformen. e5 und der Lehrer
bekommen ihre Präfixe (`query: ` / `passage: `).

## Ablauf auf dem GPU-PC (Windows)

```powershell
# 1. Code holen
.\scripts\server.ps1 update

# 2. Ohne GPU: Daten laden und zählen, Größe und Zeit schätzen (Bericht in runs\prepare-*.json)
.venv\Scripts\python.exe -m m2vtrain prepare configs\arctic-edu\m1-256.json configs\arctic-edu\m2-512.json configs\arctic-edu\m3-512-wiki.json

# 3. Optional: Smoke-Test (wenige Minuten, beide GPUs)
.\scripts\server.ps1 start configs\arctic-edu\smoke.json

# 4. Alles: Lehrer-Embeddings aller drei Modelle auf beiden GPUs, danach GPU 0: m1 und m3, GPU 1: m2
.\scripts\server.ps1 start-arctic
.\scripts\server.ps1 status
```

Schritt 4 nutzt beide Karten durchgehend: Zuerst rechnet `m2vtrain embed` die Lehrer-Embeddings aller Texte der drei
Läufe in einem Durchgang, aufgeteilt auf beide GPUs. Gemeinsame Texte (m1 und m2 haben dieselben, m3 zusätzlich
Wikipedia) werden nur einmal berechnet. Danach trainieren zwei Warteschlangen parallel, je eine pro GPU, aus dem
gefüllten Cache. Ein abgebrochener Lauf setzt beim nächsten Start dort fort, wo der Cache aufhört.

Einzelne Läufe: `.\scripts\server.ps1 start configs\arctic-edu\m1-256.json` (nutzt für die Lehrer-Embeddings beide
GPUs, danach GPU 0).

## Trainingszeit

Siehe [Abschnitt in der Haupt-README](#trainingszeit-schätzung) unten; die Zahlen aus `prepare` ersetzen die
Schätzung, sobald der Bericht vorliegt.
