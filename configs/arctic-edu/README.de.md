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
| [wikipedia-de-einleitungen](https://huggingface.co/datasets/JanSchachtschabel/wikipedia-de-einleitungen) | nur `optional-512-wiki` |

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

Für alle drei gleich: Tokenlearn mit bis zu 3 Mio. Texten (der Haupttext jedes Dokuments bleibt immer drin), bis zu
25 Epochen mit Early Stopping nach 3, Lernrate 1e-3; Paar-Training mit bis zu 2 Mio. Paaren, bis zu 20 Epochen,
Geduld 3, Lernrate 1e-4; Eingabe gemischt (Hälfte Rohtext, Hälfte Nomen-Grundformen), SIF 1e-4; einzelner Testteil
von 5 % (nach Thema getrennt, auch über Datensätze hinweg, rund 20.000 Dokumente); Evaluation mit 5.000 Keyword-,
5.000 Fragen- und 5.000 Suchanfragen-Queries, 10.000 Titelpaaren und bis zu 100.000 Trainingsdokumenten für die
Proben. `optional-512-wiki.json` ist das Standard-Profil plus 1 Mio. Wikipedia-Einleitungen; es misst den Hebel
„mehr Daten“ gegen das Standard-Modell.

Verglichen wird jedes Modell auf demselben Testteil mit dem Lehrer selbst, `intfloat/multilingual-e5-small`,
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `minishlab/potion-multilingual-128M`,
`JanSchachtschabel/m2v-gte-256-edu`, `-v2` und `m2v-qwen3-4b-256-edu` sowie TF-IDF, jeweils mit Rohtext und
Grundformen. e5 und der Lehrer bekommen ihre Präfixe (`query: ` / `passage: `). Wenn alle drei fertig sind, bekommt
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

## Trainingszeit (Schätzung)

Grundlage: die Raten des Qwen3-4B-Laufs vom 8.11. auf derselben Hardware (Tokenlearn 0,23 ms pro Beispiel und Epoche,
Paare 0,45 ms pro Paar und Epoche bei 256 Dimensionen, etwa 20 % mehr pro Verdopplung der Dimensionen) und ein
geschätztes Lehrer-Tempo von 400–700 Texten/s auf beiden Karten für arctic-embed-l (6–10× schneller als die gemessenen
79 Texte/s von Qwen3-4B; nicht gemessen). Spannweite: 15–25 Tokenlearn- und 12–20 Paar-Epochen.

| Schritt | Standard 512 | Klein 256 | Max. 1024 |
|---|---|---|---|
| Lehrer-Embeddings (einmal für alle, beide GPUs) | 1,3–2,2 h | aus dem Cache | aus dem Cache |
| Destillation | 5–10 min | 5–10 min | 5–10 min |
| Tokenlearn (~3,6 Mio. Beispiele) | 4,2–6,9 h | 3,5–5,8 h | 4,8–8,0 h |
| Paar-Training (2 Mio. Paare) | 3,6–6,0 h | 3,0–5,0 h | 4,2–7,0 h |
| Evaluation (9 Modelle × 2 Eingaben) | 1–1,5 h | 1–1,5 h | 1–1,5 h |
| **zusammen** | **10–17 h** (inkl. Lehrer) | **7,5–12,5 h** | **10–16,5 h** |

Mit `start-arctic` ist das Standard-Modell nach etwa 10–17 Stunden fertig, die ganze Serie nach etwa 18–29 Stunden
(GPU 0: Standard und Klein nacheinander, GPU 1: Max. Qualität). `m2vtrain prepare` ersetzt die Annahmen durch die
echten Zahlen der Texte und Tokens; die Lehrer-Rate zeigt der erste Lauf im Log (`Teacher part: … texts/s`).
Speicher: pro Lauf rund 20 GB RAM, Lehrer-Cache in float16 rund 7 GB auf der Platte.
