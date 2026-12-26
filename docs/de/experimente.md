# Experimente: Qwen3-Embedding-4B auf dem synthetischen Datenset (08.11.2026)

*English: [../en/experiments.md](../en/experiments.md)*

Ein vollständiger Trainingslauf mit [Qwen/Qwen3-Embedding-4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B) als
Lehrer auf
[synthetic-german-educational-materials-50k](https://huggingface.co/datasets/JanSchachtschabel/synthetic-german-educational-materials-50k),
veröffentlicht als [JanSchachtschabel/m2v-qwen3-4b-256-edu](https://huggingface.co/JanSchachtschabel/m2v-qwen3-4b-256-edu),
danach Kurzläufe, die jeweils eine Einstellung ändern: Dimensionen, Vokabulargröße, int8, PCA und
Vokabular-Quantisierung, dazu eine Geschwindigkeitsmessung auf der CPU.

Alle Zahlen stammen aus den Dateien in [../results/](../results/):
[2026-11-08-qwen3-4b-experiments.json](../results/2026-11-08-qwen3-4b-experiments.json) (alle Kennzahlen aller Läufe
und Varianten, Rohtext und Grundformen) und [2026-11-08-cpu-speed.json](../results/2026-11-08-cpu-speed.json). Die
Kennzahlen erklärt [evaluierung.md](evaluierung.md); höher ist besser. Die Tabellen zeigen Rohtext, sofern nicht
anders angegeben.

## Hardware und Aufbau

2× RTX 5060 Ti 16 GB, Windows 11, Python 3.13, torch 2.11 (cu128), model2vec 0.10. Lehrer-Embeddings auf beiden
GPUs, Destillation und Training auf einer GPU. Konfigurationen: [configs/qwen3-4b-edu/](../../configs/qwen3-4b-edu/)
(voller Lauf) und [configs/experiments/](../../configs/experiments/) (Kurzläufe). Skripte:
[scripts/experiments/](../../scripts/experiments/).

## 1. Voller Lauf

Alle 50.000 Datensätze: 47.452 Trainings- und 2.548 Testdokumente (nach Thema getrennt), 256 Dimensionen,
479.325 Tokens (249.072 hinzugefügt), 553.109 Tokenlearn-Beispiele, 500.000 Paare. Dauer 5 h 32 min: Destillation
12 min, Lehrer-Embeddings 1 h 51 min, Tokenlearn 1 h 14 min, Paar-Training 1 h 52 min, Evaluation 21 min.

| Modell | Größe | Keyword nDCG@10 | Keyword R@10 | Keywords klein nDCG@10 | Titel MRR@10 | Titel R@10 | Fragen MRR@10 | Fach-F1 |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B, 256, float16 | 245 MB | 0,494 | 0,576 | 0,379 | 0,631 | 0,885 | 0,416 | 0,715 |
| Qwen3-4B, 256, int8 | 123 MB | 0,492 | 0,572 | 0,375 | 0,629 | 0,887 | 0,415 | 0,708 |
| m2v-gte-256-edu-v2 | 224 MB | **0,533** | **0,617** | **0,415** | **0,701** | **0,950** | **0,432** | 0,726 |
| potion-multilingual-128M | | 0,385 | 0,463 | 0,334 | 0,602 | 0,876 | 0,329 | 0,681 |
| TF-IDF | | 0,464 | 0,469 | 0,464 | 0,646 | 0,825 | 0,385 | **0,794** |

<details><summary>Grundformen (Anfragen und Dokumente auf Nomen in Grundform reduziert)</summary>

| Modell | Keyword nDCG@10 | Keyword R@10 | Keywords klein nDCG@10 | Titel MRR@10 | Titel R@10 | Fragen MRR@10 | Fach-F1 |
|---|---|---|---|---|---|---|---|
| Qwen3-4B, 256, float16 | 0,480 | 0,563 | 0,476 | 0,588 | 0,851 | 0,391 | 0,736 |
| Qwen3-4B, 256, int8 | 0,479 | 0,561 | 0,476 | 0,589 | 0,851 | 0,390 | 0,731 |
| m2v-gte-256-edu-v2 | 0,523 | 0,599 | 0,519 | 0,670 | 0,920 | 0,452 | 0,709 |
| potion-multilingual-128M | 0,395 | 0,479 | 0,393 | 0,569 | 0,857 | 0,349 | 0,656 |
| TF-IDF | 0,517 | 0,533 | 0,517 | 0,619 | 0,820 | 0,460 | 0,810 |

</details>

Das neue Modell schlägt potion überall und TF-IDF bei Keyword- und Fragesuche, liegt aber hinter
m2v-gte-256-edu-v2. Das wurde mit gte-multilingual-base auf rund 300.000 echten Bildungsmaterialien (kurze
Beschreibungen) trainiert. Der Vergleich vermischt also Lehrer und Datenmenge; er zeigt nicht, dass Qwen3-4B der
schwächere Lehrer ist.

## 2. Kurzläufe: Dimensionen und Vokabular

Dieselbe Rezeptur auf einem Ausschnitt: 8.000 Datensätze, 6.062 Trainings- und 1.938 Testdokumente (25 % zurück-
gehalten, für alle Läufe derselbe Split, Fingerabdruck `728d244d…`), 40.000 Tokenlearn-Texte plus Keyword-Liste
(93.109 Beispiele), 100.000 Paare. Tokenlearn bis 40 Epochen (Lernrate 1e-3, Early Stopping), Paar-Training
15 Epochen (Lernrate 5e-4). Die Lehrer-Embeddings kommen aus dem Cache, jeder Lauf dauert 27–32 Minuten.
„Großes Vokabular“: `min_word_count` 2 statt 5, `keyword_min_docs` 2 statt 3 (163.215 statt 91.577 zusätzliche
Einträge).

| Variante | Tokens | Größe (fp16) | Keyword nDCG@10 | Keyword R@10 | Keywords klein nDCG@10 | Titel MRR@10 | Titel R@10 | Fragen MRR@10 | Fach-F1 |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 275.439 | 141 MB | 0,402 | 0,473 | 0,331 | 0,481 | 0,688 | 0,246 | 0,839 |
| 512 | 275.439 | 282 MB | 0,424 | 0,494 | 0,348 | 0,518 | 0,714 | 0,275 | **0,853** |
| 1024 | 275.439 | 564 MB | 0,434 | 0,501 | **0,357** | 0,533 | 0,725 | 0,289 | 0,852 |
| 256, großes Vokabular | 370.681 | 190 MB | 0,414 | 0,486 | 0,335 | 0,512 | 0,710 | 0,267 | 0,816 |
| 512, großes Vokabular | 370.681 | 380 MB | **0,439** | **0,507** | 0,356 | **0,548** | **0,735** | **0,297** | 0,821 |
| *TF-IDF* | | | 0,396 | 0,404 | 0,396 | 0,616 | 0,761 | 0,355 | 0,862 |
| *m2v-gte-256-edu-v2* | | | 0,524 | 0,606 | 0,391 | 0,821 | 0,968 | 0,508 | 0,821 |

<details><summary>Grundformen</summary>

| Variante | Keyword nDCG@10 | Keyword R@10 | Keywords klein nDCG@10 | Titel MRR@10 | Titel R@10 | Fragen MRR@10 | Fach-F1 |
|---|---|---|---|---|---|---|---|
| 256 | 0,424 | 0,495 | 0,408 | 0,481 | 0,668 | 0,289 | 0,823 |
| 512 | 0,444 | 0,513 | 0,428 | 0,516 | 0,696 | 0,310 | 0,823 |
| 1024 | 0,453 | 0,519 | 0,437 | 0,531 | 0,706 | 0,322 | 0,832 |
| 256, großes Vokabular | 0,424 | 0,496 | 0,411 | 0,503 | 0,691 | 0,298 | 0,809 |
| 512, großes Vokabular | 0,445 | 0,521 | 0,433 | 0,538 | 0,712 | 0,320 | 0,817 |
| *TF-IDF* | 0,429 | 0,447 | 0,427 | 0,591 | 0,740 | 0,441 | 0,880 |
| *m2v-gte-256-edu-v2* | 0,519 | 0,604 | 0,515 | 0,793 | 0,960 | 0,529 | 0,834 |

</details>

- **256 → 512** bringt 2–4 Punkte bei jeder Suchaufgabe; **512 → 1024** nur noch 1–1,5 bei doppelter Größe.
- **Großes Vokabular** hilft der Suche um 1–3 Punkte (am meisten bei Titel → Beschreibung), kostet aber 2–3 Punkte
  Fach-F1, vermutlich weil viele seltene, wenig trainierte Tokens die Dokumentvektoren verrauschen.
- Pro Megabyte lohnen Dimensionen mehr als Vokabular: 512 (282 MB) schlägt 256 mit großem Vokabular (190 MB) bei
  jeder Aufgabe.

### Die Trainingslänge zählt am meisten

Ein erster Versuch mit Tokenlearn bis 20 Epochen und Paar-Training über 10 Epochen (Lernrate 1e-4), sonst
identisch, war stark untertrainiert (der Validierungsverlust fiel in beiden Stufen noch):

| short-256 | Keyword nDCG@10 | Titel MRR@10 | Fragen MRR@10 | Fach-F1 |
|---|---|---|---|---|
| Tokenlearn 20 Ep., Paare 10 Ep. mit Lernrate 1e-4 | 0,205 | 0,283 | 0,132 | 0,849 |
| Tokenlearn bis 40 Ep., Paare 15 Ep. mit Lernrate 5e-4 | 0,402 | 0,481 | 0,246 | 0,839 |

Auch die zweite Einstellung war im Paar-Training nicht ausgelernt (Validierungsverlust 5,89 nach 15 Epochen,
gegenüber 2,33 am Ende des vollen Laufs). Die absoluten Werte der Kurzläufe liegen deshalb deutlich unter dem vollen
Lauf; aussagekräftig sind nur die Unterschiede zwischen den Varianten.

## 3. PCA (nur Destillation, ohne Training)

Destillierte Modelle ohne Tokenlearn und Paar-Training, um den Effekt der PCA isoliert zu sehen. 2560 Dimensionen
sind die volle Dimension des Lehrers (die PCA dreht dann nur). Eine Destillation dauert etwa 8 Minuten.

| Dimensionen | Größe (fp16) | Keyword nDCG@10 | Titel MRR@10 | Fragen MRR@10 | Fach-F1 | Grundformen: Keyword nDCG@10 | Grundformen: Titel MRR@10 |
|---|---|---|---|---|---|---|---|
| 256 | 141 MB | 0,154 | 0,254 | 0,084 | 0,786 | 0,395 | 0,449 |
| 512 | 282 MB | 0,171 | 0,282 | 0,099 | 0,798 | 0,419 | 0,488 |
| 1024 | 564 MB | 0,180 | 0,296 | 0,105 | 0,805 | 0,432 | 0,503 |
| 2560 | 1.410 MB | 0,183 | 0,301 | 0,108 | 0,809 | 0,438 | 0,511 |

Mehr Dimensionen helfen immer etwas, oberhalb von 1024 kaum noch. Die Beobachtung von MinishLab, dass die
PCA-Reduktion ein destilliertes Modell *verbessert*, gilt für diesen Lehrer nicht: Die Reduktion kostet Qualität,
ab 1024 aber nur wenig. Training zählt viel mehr als Dimensionen: Jede trainierte Variante liegt weit über der
Destillation mit 2560 Dimensionen.

## 4. int8 und Vokabular-Quantisierung

Auf fertige Modelle ohne neues Training angewendet ([eval_int8.py](../../scripts/experiments/eval_int8.py),
[eval_vq.py](../../scripts/experiments/eval_vq.py)), gespeichert, neu geladen und auf demselben Split bewertet. Die
Vokabular-Quantisierung fasst die Token-Vektoren per k-Means zusammen (dasselbe Verfahren wie model2vecs
`quantize_model(vocabulary_quantization=k)`, auf der GPU mit 30 Lloyd-Iterationen, weil das KMeans von scikit-learn
bei diesen Größen Stunden braucht); jedes Token zeigt dann auf seinen Clustermittelpunkt, die Gewichte pro Token
bleiben erhalten.

| Modell | Format | Größe | Keyword nDCG@10 | Keywords klein nDCG@10 | Titel MRR@10 | Fragen MRR@10 | Fach-F1 |
|---|---|---|---|---|---|---|---|
| voller Lauf, 256 | float16 | 245 MB | 0,494 | 0,379 | 0,631 | 0,416 | 0,715 |
| voller Lauf, 256 | int8 | 123 MB | 0,492 | 0,375 | 0,629 | 0,415 | 0,708 |
| kurz 256 (erster Versuch) | float16 / int8 | 141 / 71 MB | 0,205 / 0,206 | 0,165 / 0,165 | 0,283 / 0,284 | 0,132 / 0,132 | 0,849 / 0,843 |
| kurz 512 | float16 | 282 MB | 0,424 | 0,348 | 0,518 | 0,275 | 0,853 |
| kurz 512 | int8 | 141 MB | 0,425 | 0,347 | 0,519 | 0,275 | 0,855 |
| kurz 512 | int8 + 100k Cluster | 53 MB | 0,403 | 0,343 | 0,489 | 0,255 | 0,833 |
| kurz 512 | int8 + 50k Cluster | 28 MB | 0,374 | 0,324 | 0,463 | 0,236 | 0,840 |
| kurz 1024 | float16 | 564 MB | 0,434 | 0,357 | 0,533 | 0,289 | 0,852 |
| kurz 1024 | int8 + 100k Cluster | 105 MB | 0,415 | 0,352 | 0,499 | 0,262 | 0,835 |
| kurz 1024 | int8 + 50k Cluster | 53 MB | 0,376 | 0,320 | 0,466 | 0,245 | 0,840 |
| kurz 512, großes Vokabular | float16 | 380 MB | 0,439 | 0,356 | 0,548 | 0,297 | 0,821 |
| kurz 512, großes Vokabular | int8 | 190 MB | 0,436 | 0,355 | 0,547 | 0,296 | 0,822 |
| kurz 512, großes Vokabular | int8 + 200k Cluster | 105 MB | 0,422 | 0,349 | 0,525 | 0,278 | 0,820 |
| kurz 512, großes Vokabular | int8 + 100k Cluster | 54 MB | 0,398 | 0,333 | 0,495 | 0,259 | 0,807 |
| kurz 512, großes Vokabular | int8 + 50k Cluster | 29 MB | 0,375 | 0,323 | 0,464 | 0,243 | 0,801 |
| kurz 512, großes Vokabular | int8 + 25k Cluster | 16 MB | 0,352 | 0,298 | 0,437 | 0,226 | 0,809 |

- **int8 ist praktisch kostenlos**: Abweichungen meist unter 0,005, höchstens etwa 0,01 beim Fach-F1, bei halber
  Größe.
- **Vokabular-Quantisierung tauscht Qualität ungefähr eins zu eins gegen Größe**: Bei gleicher Größe sind die
  quantisierten größeren Modelle nur wenig besser als kleinere ohne Quantisierung (512 mit 100k Clustern, 53 MB,
  liegt gleichauf mit oder leicht über dem kurzen 256er-Modell; dessen int8-Variante war 71 MB groß, gemessen am
  ersten Versuch). Unter etwa einem Drittel der Token-Zahl als Cluster fällt die Suche deutlich ab.
- Großes Vokabular und Vokabular-Quantisierung arbeiten gegeneinander: Die zusätzlichen seltenen Tokens landen in
  gemeinsamen Clustern.
- Unser k-Means rechnet 30 Iterationen; scikit-learn iteriert bis zur Konvergenz und könnte etwas besser abschneiden.

## 5. Geschwindigkeit auf der CPU

[bench_speed.py](../../scripts/experiments/bench_speed.py): `StaticModel.encode` auf der CPU, ein Prozess, bester
von 3 Durchläufen, 20.000 Texte je Satz. Texte pro Sekunde:

| Modell | Format | Anfragen (17 Zeichen) | Dokumente (832 Zeichen) | Lange Texte (1.026 Zeichen) |
|---|---|---|---|---|
| voller Lauf, 256 Dim., 479k Tokens | float32 | **46.124** | **4.605** | **3.010** |
| | float16 | 43.002 | 3.785 | 2.508 |
| | int8 | 45.410 | 4.174 | 2.734 |
| | *nur Tokenisierung* | *86.320* | *8.487* | *4.638* |
| kurz 512, großes Vokabular, 371k Tokens | float32 | 36.529 | 3.109 | 2.036 |
| | float16 | 31.883 | 2.564 | 1.655 |
| | **int8** | **37.554** | **3.897** | **2.466** |
| | int8 + 100k Cluster | 19.941 | 1.906 | 1.437 |
| | *nur Tokenisierung* | *86.115* | *7.849* | *4.252* |

- float16 ist immer am langsamsten: NumPy hat auf der CPU keine native float16-Arithmetik.
- int8 ist bei 512 Dimensionen am schnellsten (ein Viertel des Speicherverkehrs pro Token); bei 256 Dimensionen hebt
  die Umwandlung nach float32 das ungefähr auf.
- Vokabular-Quantisierung macht das Einbetten 40–50 % langsamer: Mit Token-Zuordnung bettet model2vec Text für Text
  statt in Blöcken ein.
- Die Tokenisierung macht in allen Fällen etwa die Hälfte der Zeit aus.
- model2vec selbst bettet nicht auf der GPU ein; sentence-transformers (StaticEmbedding) könnte das, hier nicht
  getestet.

## 6. Fach-Klassifikation

Der Fach-Wert ist eine logistische Regression auf den eingefrorenen Embeddings, trainiert auf höchstens 20.000
Trainingsdokumenten (`eval.max_probe_train`) und bewertet auf Testdokumenten mit genau einem Fach, sofern das Fach
mindestens 20 Trainingsbeispiele hat. Die Kurzläufe haben nur 35 solche Fächer (727 Testdokumente), der volle Lauf
269 (1.560 Testdokumente). Ihre F1-Werte sind deshalb nicht vergleichbar: 0,85 in den Kurzläufen ist die leichtere
Aufgabe.

Auf denselben Daten bleibt TF-IDF mit derselben logistischen Regression vorn: 0,862 gegenüber 0,855 (Kurzläufe) und
0,794 gegenüber 0,715 (voller Lauf, 269 Fächer). Zum Vergleich: TF-IDF mit logistischer Regression, trainiert auf
rund 300.000 echten Bildungsdatensätzen, erreicht etwa 0,85 F1 (externe Messung, andere Daten und Fächer). Beides
spricht dafür, dass der Klassifikator hier durch seine 20.000 Trainingsdokumente begrenzt ist und dass ein
Klassifikator auf Embeddings ebenso wie TF-IDF von mehr gelabelten Daten profitieren würde; eine Kombination beider
Merkmalsarten lohnt einen Test.

## 7. Fazit

| Ziel | Dimensionen | Format | Vokabular | Größe (volle Daten, geschätzt) |
|---|---|---|---|---|
| Maximale Qualität | 1024 | int8 | groß, wenn Suche wichtiger ist als Klassifikation | 550–600 MB |
| **Guter Kompromiss** | **512** | **int8** | normal oder leicht erhöht | **250–280 MB** |
| Klein (Browser, Mobilgeräte) | 512 | int8 + Cluster (etwa ein Drittel der Tokens) | normal | 80–100 MB |

- int8 sollte immer genutzt werden: halbe Größe, praktisch gleiche Qualität, und bei 512 Dimensionen das schnellste
  Format.
- Die größten Hebel sind Datenmenge und ausreichend Training, nicht das Format.
- Die Kurzlauf-Ergebnisse stammen aus Einzelläufen auf einem Ausschnitt; Unterschiede um 0,01 können Zufall sein,
  auch wenn die Trends über alle Suchaufgaben und beide Eingabearten übereinstimmen. Das Kompromissformat sollte mit
  einem vollen Lauf bestätigt werden (die Lehrer-Embeddings des vollen Laufs liegen im Cache; etwa 4–5 Stunden).

## Nachvollziehen

```bash
python -m m2vtrain extract-keywords --synthetic data/keywords.txt --min-docs 3
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_detached.ps1 configs/qwen3-4b-edu/full.json
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_detached.ps1 configs/experiments/short-256.json
```

`short-256` berechnet die Lehrer-Embeddings des Ausschnitts einmal; die übrigen Konfigurationen in
`configs/experiments/` nutzen sie danach mit (zwei Warteschlangen: `$env:CUDA_VISIBLE_DEVICES = "0"` bzw. `"1"` und
`scripts/run_queue.ps1 <Konfigurationen>`). Danach:

```bash
python scripts/experiments/eval_int8.py runs/<lauf>
python scripts/experiments/eval_vq.py runs/<lauf> 50000 100000 200000
python scripts/experiments/bench_speed.py models/<modell> [models/<variante>]
python scripts/experiments/collect_results.py docs/results/<datei>.json runs/<lauf> [runs/<lauf> ...]
```
