# Experimentierjournal – Koloniezählung auf Agarplatten (AGAR)

Das Journal ist das Gedächtnis des Projekts und Teil der Abgabe («Experimentierjournal direkt im Notebook»,
Folien Woche 1/2). Das Notebook `notebooks/cfu_counting.ipynb` liest diese Datei ein und zeigt sie an.

## Regeln

1. **Jeder Lauf bekommt einen Eintrag** – auch gescheiterte oder abgebrochene. Ein Lauf ohne Eintrag hat nicht stattgefunden.
2. **Fakten kommen automatisch:** `python -m cfu.train` schreibt nach dem Training den Eintrag mit allen Parametern,
   Resultaten und Artefakt-Pfaden (erkennbar am Marker `<!-- run:NAME -->`). Nichts davon abtippen.
3. **Der Mensch ergänzt die Interpretation:** Hypothese bestätigt oder nicht? Was zeigen die Lernkurven? Wo liegt das
   Modell daneben (Dichte, Spezies, Hintergrund)? Was folgt daraus? Das ist der eigentliche Wert des Journals.
4. **Hypothese vor dem Lauf:** `scripts/new_experiment.py --why "..."` legt Config und einen Eintrag «geplant» an.
   Ohne Hypothese kein Experiment – sonst wissen wir nachher nicht, was wir gelernt haben.
5. **Nie löschen, nur ergänzen.** Korrekturen als neuen Absatz («Nachtrag 2026-11-02: ...»).
6. **Namensschema:** `E<Nr>_<faktor>` (z.B. `E03_no_augment`); Varianten mit Suffix (`E02_res512`). Wiederholungen
   mit anderem Seed: `_s7` usw. Die Nummer entspricht der Reihenfolge im Experimentplan, nicht der Ausführung.
7. **Entscheide auf der Validierung.** Das Testset (`split = test`) wird erst ganz am Schluss einmal ausgewertet
   (`python -m cfu.evaluate --run <bester Lauf> --split test --final`) und im Abschnitt «Finaler Test» dokumentiert.
8. Jeder Eintrag endet mit **Nächster Schritt** – so weiss die Gruppe, wer was als Nächstes probiert.

## Vorlage (von cfu.train automatisch erzeugt, Interpretation ausfüllen)

```
## E0X_name — Kurztitel
<!-- run:E0X_name -->
- **Datum / Autor:** ...  (Git ...)
- **Hypothese / Warum:** ...
- **Setup:** basiert auf `...` · Split `...` · Subsets ... · Modell ... · px · Ziel · Loss · Augment · lr · Batch · Epochen · Seed
- **Resultat (Val, beste Epoche x/y):** MAE ... · RMSE ... · sMAPE ... · R² ... · Bias ... · Minuten
- **Artefakte:** `experiments/runs/E0X_name/`
- **Interpretation:** ...
- **Nächster Schritt:** ...
```

---

## Phase 0 – Daten und Protokoll (Oktober 2026)

### 2026-10-09 · Datensatz-Recherche (Jeremy)
- Kandidaten: AGAR (18'000 Bilder, 5 Spezies, Boxen, Registrierung nötig), Makrai et al. 2023 (369 Smartphone-Bilder,
  24 Spezies, frei), Rodrigues 2022 (nur Gesamtzahl), MCount, Mikulić. Rangfolge: Makrai, Rodrigues, AGAR.

### 2026-10-14 · Erste Pipeline mit Makrai (Jeremy)
- Makrai vorverarbeitet (EXIF-Orientierung!, 1024 px, Platten-Paare schwarz/weiss erkannt, gruppierter Split 70/15/15).
- Statistik: Label-Rauschen aus 146 unabhängig annotierten Platten-Paaren: Differenz im Mittel 4.9 Kolonien, Median 1 →
  Untergrenze für sinnvoll messbare MAE auf Makrai.
- Dozent: Statistik zu Verteilungen einbauen; Platten-Paare nie über Train/Test verteilen.

### 2026-10-16 bis 21 · Wechsel auf AGAR als Hauptdatensatz (Jeremy)
- Vollständiger AGAR-Datensatz erhalten (31 GB tar). Entpackung war bei 81 % abgebrochen – 6'861 Dateien inkl.
  `training_lists/` nachgezogen, alle 36'008 Dateien gegen das Archiv geprüft (Grössen stimmen).
- **Entscheid:** AGAR ist Haupt- und Testdatensatz; Makrai wird externer Generalisierungstest ganz am Schluss.
- **Befund Datensatz** (`scripts/build_index.py`): 12'273 countable (0–300 Kolonien), 1'216 empty, 4'511 uncountable
  (Zahl = -1, keine Boxen → unbrauchbar für Regression). Subsets: dark 9'649, bright 2'088, vague 994 (DSLR ~3500×4000),
  lower-res 5'269 (2048×2048). 3'232 Mischkulturen. Koloniezahl stark rechtsschief (Median 13–18, 95 % < 55 bzw. 118).
  Kolonie-Grösse: Median 1.9 % (bright) / 3.1 % (dark) / 4.3 % (lower-res) der Bildbreite.
- **Befund offizieller Split:** nur Train/Val (75/25, zufällig pro Subset), kein Testset – im Paper diente Val als Test.
  Spezies- und Zahl-Verteilung Train/Val gut balanciert.
- **Befund Leakage** (`scripts/find_duplicates.py`): Dieselbe Schale wurde oft mehrfach fotografiert (gedreht, andere
  Beleuchtung, zweite Kamera dark↔lower-res). Erkannt über die Kolonie-Geometrie (sortierte paarweise Abstände,
  Schwellen gegen Null-Verteilung validiert, 0 % falsch positiv; drei Paare visuell bestätigt – gleicher Aufdruck auf
  der Schale). Ergebnis: 955 sichere Paare, 1'407 Bilder, 648 Schalen-Gruppen; **278 der 3'067 offiziellen
  Val-Bilder (9 %) haben ein Foto derselben Schale im offiziellen Train.**
- **Entscheid Split** (`scripts/make_splits.py`, Details in `data/splits/*_report.md`):
  - `official_v1`: 1:1 wie im Paper – nur für das Vergleichs-Experiment E01.
  - `grouped_v1` (Hauptprotokoll): Test = offizielle Val-Liste ohne Schalen, die auch im Train fotografiert wurden;
    Train/Val = offizielle Train-Liste 85/15 nach Schalen-Gruppen, stratifiziert nach Subset × Spezies × Dichteklasse;
    leere Platten (Zahl 0) mit denselben Regeln verteilt; uncountable nicht verwendet.
- **Entscheid Hauptdaten:** lower-res-Subset (4'686 Bilder, grösste Kolonien, 0.9 GB bei 1024 px als
  `agar_lowres_1024.zip`) für alle Faktor-Experimente; dark als zweites Subset für Cross-Domain-Experimente (E10/E11).
  Daten werden als ZIP per Link geteilt (Drive-Datei oder GitHub-Release), kein geteilter Ordner nötig.
- **Entscheid Protokoll:** git-basiert (Config pro Experiment mit Hypothese, automatische results.csv + Run-Ordner +
  Journal-Eintrag), Weights & Biases optional.

### Experimentplan (Stand 2026-10-21)

| Nr. | Faktor | Config | Status |
|---|---|---|---|
| E00 | Baseline ResNet18, lower-res, 384 px, log1p, L1, Augmentation | `E00_baseline` | geplant |
| E01 | 1:1 Paper-Protokoll (offizieller Split, Leakage-Effekt) | `E01_paper_split` | geplant |
| E02 | Eingabeauflösung 224 / 512 px | `E02_res224`, `E02_res512` | geplant |
| E03 | Augmentation aus | `E03_no_augment` | geplant |
| E04 | Ohne Vortraining | `E04_scratch` | geplant |
| E05 | Nur Kopf trainieren (Variante A) | `E05_head_only` | geplant |
| E06 | Loss MSE statt L1 | `E06_loss_mse` | geplant |
| E07 | Ziel Koloniezahl statt log1p | `E07_target_count` | geplant |
| E08 | Eigenes kleines CNN | `E08_small_cnn` | geplant |
| E09 | Lernrate 1e-3 / 1e-4 | `E09_lr_1e-3`, `E09_lr_1e-4` | geplant |
| E10 | Subset dark + Cross-Domain | `E10_dark` | geplant |
| E11 | lower-res + dark kombiniert | `E11_lowres_dark` | geplant |
| F | Finaler Test (bestes Modell) + Makrai extern | `cfu.evaluate --final` / `--external makrai` | ganz am Schluss |

---

## Phase 1 – Läufe

_(Einträge folgen automatisch durch `python -m cfu.train`)_

## E00_baseline — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline -->
- **Status:** Pilotlauf zum Ausprobieren der Pipeline (Colab, T4).
- **Datum / Autor:** 2026-10-21 13:22 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 17/20):** MAE **1.48** · RMSE 3.29 · sMAPE 14.2 % · R² 0.971 · Bias -0.55 · 23.3 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:**
  - Hypothese bestätigt: MAE 1.48 Kolonien (trivialer Median-Schätzer ≈ 12), sMAPE 14 % (< 30 %), R² 0.97; 96 % der
    Platten landen in der richtigen Dichteklasse, 91 % der Vorhersagen liegen innerhalb ±3 Kolonien bzw. ±10 %.
  - Lernkurven: Val-MAE fällt von 4.6 (Epoche 1) auf 1.5 (ab Epoche 14). Ausreisser in Epoche 3, 7 und 12, solange die
    Lernrate hoch ist; ab Epoche 14 (Cosine-LR < 1e-4) stabil. Train-Loss sinkt weiter, Val-Loss ist ab Epoche 16 flach
    → Plateau erreicht, kein Overfitting (Val-Loss liegt unter Train-Loss, weil Train mit Augmentation und Dropout
    gemessen wird). Mehr Epochen bringen bei dieser Konfiguration wenig.
  - Wo das Modell danebenliegt: systematische **Unterzählung bei dichten Platten** – Bias −0.65 (11–50), −2.4 (51–100),
    −18 (>100, nur 3 Bilder). Recall der Klasse 51–100 nur 78 % (9 von 41 als 11–50 eingestuft). Die 8 schlechtesten
    Val-Bilder sind fast alle Mischkulturen mit 40–107 Kolonien, Vorhersage ~30 % zu tief (z.B. 15009: 47 → 16;
    15346: 104 → 74) – verschmelzende Kolonien und zwei Spezies pro Platte. B. subtilis (n = 13) am schwächsten (MAE 3.8).
  - Dünne und leere Platten sehr gut: 1–10 Kolonien MAE 0.45, 70 % exakt, 92 % innerhalb ±1; alle 29 leeren Platten
    erkannt (Sensitivität 1.0), 2 Platten mit 1–2 Kolonien fälschlich als leer (Spezifität 0.997). Zählbarer Bereich
    25–250: Sensitivität 0.96, Spezifität 0.97.
  - Einordnung Paper (Detektion, lower-res, offizielles Val mit Leakage): MAE 1.57–1.83 – unsere Regression liegt
    absolut gleichauf, beim sMAPE (14 % vs. 3.8–4.7 %) klar dahinter, weil bei 1–10 Kolonien schon ±1 Kolonie 15–30 %
    Fehler bedeutet. Für die Verdünnungsreihe zählt genau dieser relative Fehler → Fokus der nächsten Experimente.
- **Nächster Schritt:** E01 (Paper-Split: wie gross ist der Leakage-Effekt?), E02_res512 (hilft mehr Auflösung bei
  dichten Platten / Mischkulturen?), E07_target_count (verschwindet die Unterzählung ohne log-Ziel?), E00_baseline_s7
  (Seed-Schwankung messen, bevor kleine Unterschiede interpretiert werden). Fehleranalyse Teil 11: die schlechtesten
  Bilder (Mischkulturen) anschauen.

## baseline_smoke_smoke — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:baseline_smoke_smoke -->
- **Datum / Autor:** 2026-10-21 21:16 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 1/2):** MAE **13.69** · RMSE 23.78 · sMAPE 154.4 % · R² -0.490 · Bias -13.69 · 1.4 min auf mps
- **Artefakte:** `experiments/runs/baseline_smoke_smoke/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Pipeline-Test (2 Epochen à 2 Batches auf MPS), keine inhaltliche Aussage. Zeigt nur, dass Daten, Modell und Protokoll durchlaufen.
- **Nächster Schritt:** Keiner – nicht in Vergleiche einbeziehen.

## E00_baseline_smoke — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_smoke -->
- **Datum / Autor:** 2026-12-08 20:12 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 2/2):** MAE **13.67** · RMSE 23.74 · sMAPE 154.3 % · R² -0.484 · Bias -13.67 · 0.2 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_smoke/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Pipeline-Test von scripts/cscs/setup.sh auf Clariden (2 Epochen à 2 Batches). Bestätigt: Container, venv, GPU (GH200), Datenpfade und Protokoll funktionieren. Keine inhaltliche Aussage.
- **Nächster Schritt:** Keiner – nicht in Vergleiche einbeziehen; Run-Ordner wird nicht committet.

## E03_no_augment — Faktor Augmentation: keine Augmentation
<!-- run:E03_no_augment -->
- **Datum / Autor:** 2026-12-08 20:19 / Jeremy  (Git -)
- **Hypothese / Warum:** Ohne Flips/Drehungen/Farbjitter sieht das Netz jede Platte in jeder Epoche identisch. Erwartung: Train-Loss sinkt schneller, Val-MAE wird schlechter und steigt früher wieder an (Overfitting, Woche 4).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment False · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 3/9):** MAE **2.19** · RMSE 4.57 · sMAPE 26.5 % · R² 0.944 · Bias +0.15 · 0.5 min auf cuda
- **Artefakte:** `experiments/runs/E03_no_augment/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Hypothese bestätigt:** MAE 2.19, Δ +0.69 [+0.49, +0.90] – der grösste Effekt eines einzelnen Trainingsfaktors. Lernkurve: beste Epoche 3, danach steigt der Val-Fehler, Early Stopping nach Epoche 9 → klassisches Overfitting bei ~3'000 Bildern ohne Augmentation. Schlechter in allen Dichteklassen (1–10: 0.90 vs. 0.48), am stärksten bei >100. Leere Platten werden schlechter erkannt (Bias +0.15).
- **Nächster Schritt:** Augmentation beibehalten; stärkere Farbvariation testen (→ E12_jitter04).

## E00_baseline_s7 — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_s7 -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 18/20):** MAE **1.50** · RMSE 3.63 · sMAPE 20.2 % · R² 0.965 · Bias -0.56 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung der Referenz: MAE 1.499 vs. 1.505, Δ −0.01 [−0.11, +0.09]. Der MAE schwankt durch Zufall (Initialisierung, Batch-Reihenfolge) kaum, sMAPE dagegen stark (13.9–20.2 %), weil er von den wenigen Bildern mit 1–3 Kolonien dominiert wird. Folgerung: MAE ist unsere stabile Hauptmetrik; Unterschiede unter ~0.1 Kolonien sind nicht interpretierbar.
- **Nächster Schritt:** Effekte der Faktor-Experimente nur deuten, wenn das KI die 0 ausschliesst.

## E00_baseline_s123 — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_s123 -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 17/20):** MAE **1.51** · RMSE 3.27 · sMAPE 16.8 % · R² 0.971 · Bias -0.38 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Zweite Seed-Wiederholung: MAE 1.508, Δ +0.00 [−0.12, +0.11]. Zusammen mit s7: Seed-Streuung des MAE ≈ ±0.005 (drei Läufe), die Bootstrap-KIs pro Bild (~±0.1) sind die ehrlichere Unsicherheitsangabe.
- **Nächster Schritt:** Siehe E00_baseline_s7.

## E00_baseline_cscs — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_cscs -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.51** · RMSE 3.55 · sMAPE 13.9 % · R² 0.966 · Bias -0.71 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_cscs/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Neue **Referenz** für alle Cluster-Läufe: gleiche Config wie E00, aber auf GH200 statt T4. MAE 1.505 vs. 1.48 auf T4 – gleiche Grössenordnung, aber andere Hardware und Datenlade-Reihenfolge ändern das Ergebnis leicht; deshalb vergleichen wir nur Läufe derselben Hardware. Lernkurve: Val-MAE fällt von 3.9 (Epoche 1) bis Epoche 20 kontinuierlich, kein Overfitting (Val-Loss 0.092 < Train-Loss 0.131 wegen Augmentation/Dropout im Training). Fehler wie in E00 vor allem bei dichten Platten (51–100: MAE 4.5, Bias −2.8).
- **Nächster Schritt:** Seeds 7/123 laufen lassen, um die Zufallsschwankung zu kennen (→ E00_baseline_s7/_s123).

## E02_res224_cscs — Faktor Eingabeauflösung: 224 px statt 384 px
<!-- run:E02_res224_cscs -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Kolonien sind klein; bei 224 px ist eine Median-Kolonie nur ~9 px gross. Erwartung: spürbar schlechterer MAE als E00 – vor allem bei dichten Platten (>50 Kolonien), wo Kolonien verschmelzen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 224 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.70** · RMSE 4.18 · sMAPE 16.3 % · R² 0.953 · Bias -0.36 · 0.9 min auf cuda
- **Artefakte:** `experiments/runs/E02_res224_cscs/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Hypothese bestätigt:** MAE 1.70, Δ +0.19 [+0.06, +0.34]; bestätigt Katharinas T4-Lauf E02_res224 (1.65) auf anderer Hardware. Der Verlust ist bei dichten Platten am grössten (>100: 37 vs. 22), bei 1–10 Kolonien klein (0.57 vs. 0.48): Bei 224 px ist eine Median-Kolonie ~9 px – benachbarte Kolonien verschmelzen im Eingabebild.
- **Nächster Schritt:** Höhere Auflösung testen (→ E02_res512).

## E06_loss_mse — Faktor Loss: MSE statt L1 (auf log1p-Ziel)
<!-- run:E06_loss_mse -->
- **Datum / Autor:** 2026-12-08 20:21 / Jeremy  (Git -)
- **Hypothese / Warum:** MSE bestraft grosse Fehler quadratisch. Erwartung: ähnlicher MAE, evtl. besserer RMSE bei dichten Platten, aber empfindlicher auf Ausreisser/Label-Rauschen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.42** · RMSE 2.97 · sMAPE 15.5 % · R² 0.976 · Bias -0.47 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E06_loss_mse/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. MAE 1.42, Δ −0.08 [−0.21, +0.03] – leicht besser, aber das KI schliesst 0 ein. Seeds 7/123 (1.46/1.48) zeigen: der Vorteil war grösstenteils Zufall. Hinweis: Loss-Werte sind wegen MSE nicht mit L1-Läufen vergleichbar (0.02 vs. 0.09). Folgerung: Auf dem log1p-Ziel ist die Wahl L1 vs. MSE praktisch egal – das log-Ziel bestimmt mehr als der Loss.
- **Nächster Schritt:** L1 beibehalten (robuster gegen Ausreisser, gleich gut).

## E08_small_cnn — Eigenes Modell: kleines VGG-artiges CNN (2.4 Mio. Parameter) von Grund auf
<!-- run:E08_small_cnn -->
- **Datum / Autor:** 2026-12-08 20:21 / Jeremy  (Git -)
- **Hypothese / Warum:** Eigenes Netz-Design. Ein kleines CNN mit Global Average Pooling kann lokale Kolonie-Muster summieren. Erwartung: schlechter als das vortrainierte ResNet18, aber deutlich besser als der triviale Median-Schätzer; braucht mehr Epochen und Train-Statistik zur Normalisierung.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · small_cnn (pretrained=False, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 30 Epochen · Seed 42
- **Resultat (Val, beste Epoche 7/15):** MAE **3.34** · RMSE 6.86 · sMAPE 30.2 % · R² 0.874 · Bias -2.25 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E08_small_cnn/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Eigenes CNN deutlich schlechter:** MAE 3.34, Δ +1.83 [+1.51, +2.18]. Beste Epoche 7, Early Stopping nach 15. Lernkurve: Train- und Val-Loss bleiben hoch (0.23/0.25) → Unteranpassung, nicht Overfitting: 2.4 Mio. Parameter ohne Vortraining lernen aus ~3'000 Bildern keine ausreichend guten Merkmale. Bei 51–100 Kolonien MAE 12.9, B. subtilis 15.5. Bestätigt den Nutzen von Transfer Learning (vgl. E04).
- **Nächster Schritt:** Eigenes Modell anders angehen: Dichtekarte statt kleineres Netz (→ E14_density).

## E09_lr_1e-3 — Faktor Lernrate: 1e-3 (3x höher)
<!-- run:E09_lr_1e-3 -->
- **Datum / Autor:** 2026-12-08 20:21 / Jeremy  (Git -)
- **Hypothese / Warum:** Höhere Lernrate beim Feintunen kann vortrainierte Gewichte «zerstören». Erwartung: unruhigere Val-Kurve, evtl. schlechterer MAE als E00.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.63** · RMSE 3.91 · sMAPE 16.3 % · R² 0.959 · Bias -0.97 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E09_lr_1e-3/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. MAE 1.63, Δ +0.12 [+0.04, +0.21]. Zu hohe Lernrate: erste Epoche Val-MAE 7.7 (Baseline 3.9), die vortrainierten Gewichte werden anfangs «zerschossen»; Bias −0.97. 3e-4 bleibt besser.
- **Nächster Schritt:** Lernrate 3e-4 beibehalten.

## E02_res512 — Faktor Eingabeauflösung: 512 px statt 384 px
<!-- run:E02_res512 -->
- **Datum / Autor:** 2026-12-08 20:22 / Jeremy  (Git -)
- **Hypothese / Warum:** Mehr Pixel pro Kolonie (~22 px) sollten das Zählen dichter Platten verbessern. Erwartung: besserer MAE als E00, aber ~1.8x längere Epochen und mehr GPU-Speicher (Batch evtl. auf 16 reduzieren).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 18/20):** MAE **1.50** · RMSE 3.47 · sMAPE 19.8 % · R² 0.968 · Bias -0.39 · 2.0 min auf cuda
- **Artefakte:** `experiments/runs/E02_res512/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. MAE 1.50, Δ −0.01 [−0.10, +0.09] – kein Gewinn gegenüber 384 px. Batch 32 wie E00 (reiner Ein-Faktor-Vergleich). Seeds: 1.36 (s7), 1.98 (s123, Early Stopping in Epoche 11) → bei 512 px instabil. Folgerung: 384 px reichen; mehr Auflösung löst das Kernproblem (verschmolzene Kolonien) nicht.
- **Nächster Schritt:** 384 px beibehalten; Fehleranalyse statt mehr Pixel (→ scripts/inspect_images.py).

## E07_target_count — Faktor Zielvariable: Koloniezahl direkt statt log1p
<!-- run:E07_target_count -->
- **Datum / Autor:** 2026-12-08 20:22 / Jeremy  (Git -)
- **Hypothese / Warum:** Ohne log-Transformation dominieren dichte Platten (bis 225) den Loss. Erwartung: besserer absoluter MAE bei dichten Platten, schlechterer relativer Fehler (sMAPE) bei dünnen Platten (1–10 Kolonien).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel count · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 3/9):** MAE **1.97** · RMSE 4.31 · sMAPE 27.1 % · R² 0.950 · Bias -0.24 · 0.7 min auf cuda
- **Artefakte:** `experiments/runs/E07_target_count/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Hypothese (Unterzählung verschwindet ohne log) nicht bestätigt:** MAE 1.97, Δ +0.46 [+0.31, +0.63]. Beste Epoche 3, Early Stopping nach 9: auf der rohen Zahl dominieren dichte Platten den Loss, das Training ist instabil. Leere Platten werden schlechter (MAE 1.29). Der Bias wird zwar kleiner (−0.24), aber auf Kosten der Genauigkeit überall. log1p-Ziel bestätigt.
- **Nächster Schritt:** log1p beibehalten.

## E05_head_only — Variante A der Folien: Backbone eingefroren, nur Regressionskopf trainieren
<!-- run:E05_head_only -->
- **Datum / Autor:** 2026-12-08 20:23 / Jeremy  (Git -)
- **Hypothese / Warum:** Der Kopf allein (512 -> 1) kann die ImageNet-Features nur linear kombinieren. Erwartung: schneller pro Epoche, aber klar schlechterer MAE als Feintuning (E00), weil ImageNet-Features nicht «zählen».
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=True) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **4.18** · RMSE 8.58 · sMAPE 37.7 % · R² 0.802 · Bias -1.80 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E05_head_only/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Variante A (nur Kopf) deutlich schlechter:** MAE 4.18, Δ +2.67 [+2.25, +3.16] – das schlechteste Ergebnis. Train- und Val-Loss bleiben hoch (0.34/0.28): ImageNet-Merkmale allein unterscheiden Kolonien nicht gut genug, weil Agarplatten weit weg von ImageNet-Bildern sind. Feintuning des ganzen Netzes (Variante B) ist nötig.
- **Nächster Schritt:** Volles Feintuning beibehalten.

## E04_scratch — Faktor Vortraining: ResNet18 ohne ImageNet-Gewichte
<!-- run:E04_scratch -->
- **Datum / Autor:** 2026-12-08 20:24 / Jeremy  (Git -)
- **Hypothese / Warum:** Vortrainierte Filter (Kanten, Flecken) helfen auch bei Agarplatten. Erwartung: von Grund auf trainiert ist der Val-MAE bei 20 Epochen deutlich schlechter und die Lernkurve unruhiger. Normalisierung mit Train-Statistik statt ImageNet-Werten (Prinzip: Vorverarbeitung nur auf Train fitten).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=False, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **2.19** · RMSE 4.84 · sMAPE 26.3 % · R² 0.937 · Bias -0.36 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E04_scratch/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Vortraining hilft klar:** ohne ImageNet-Gewichte MAE 2.19, Δ +0.69 [+0.49, +0.88]. Achtung: zusätzlich andere Normalisierung und lr 1e-3 (für Training von Grund auf nötig) → kein reiner Ein-Faktor-Vergleich. Zusammen mit E05: Vortraining ist wertvoll als Startpunkt, muss aber feingetunt werden.
- **Nächster Schritt:** Vortrainierte Gewichte beibehalten.

## E09_lr_1e-4 — Faktor Lernrate: 1e-4 (3x tiefer)
<!-- run:E09_lr_1e-4 -->
- **Datum / Autor:** 2026-12-08 20:24 / Jeremy  (Git -)
- **Hypothese / Warum:** Tiefere Lernrate = vorsichtigeres Feintuning. Erwartung: langsamere Konvergenz, in 20 Epochen evtl. noch nicht am Optimum, dafür stabil.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 18/20):** MAE **1.66** · RMSE 3.70 · sMAPE 15.6 % · R² 0.963 · Bias -0.34 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E09_lr_1e-4/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. MAE 1.66, Δ +0.16 [+0.02, +0.28]. Zu tiefe Lernrate: das Modell ist nach 20 Epochen noch nicht ausgelernt (beste Epoche 18). Mit E09_lr_1e-3 zusammen: 3e-4 liegt im optimalen Bereich – eine typische U-Kurve.
- **Nächster Schritt:** Lernrate 3e-4 beibehalten.

## E01_paper_split — 1:1 Paper-Protokoll: gleiches Modell wie E00, aber offizieller AGAR-Split (Val = Test wie im Paper)
<!-- run:E01_paper_split -->
- **Datum / Autor:** 2026-12-08 20:25 / Jeremy  (Git -)
- **Hypothese / Warum:** Vergleichbarkeit mit Majchrowska et al. 2021: offizielle Train/Val-Listen (lower-res), zufällig 75/25, Val dient wie im Paper zugleich als Test. Erwartung: Der Val-MAE ist OPTIMISTISCHER als in E00, weil ~9 % der Val-Bilder dieselbe Schale zeigen wie ein Trainingsbild (Leakage). cfu.analysis.leakage_effect zeigt, ob das Netz bei geleakten Schalen besser abschneidet («wiedererkennen statt zählen»). Referenz Paper (Detektion, lower-res): MAE 1.83 (Faster R-CNN) / 1.57 (Cascade R-CNN) – nicht direkt vergleichbar (Detektion vs. Regression).
- **Setup:** basiert auf `E00_baseline` · Split `official_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.49** · RMSE 3.60 · sMAPE 9.1 % · R² 0.968 · Bias -0.72 · 1.7 min auf cuda
- **Artefakte:** `experiments/runs/E01_paper_split/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Anderes Val-Set (offizielles AGAR-Val, n=1'106, ohne leere Platten) → MAE 1.49 ist **nicht** direkt mit 1.505 vergleichbar. Leakage-Messung innerhalb von E01: Bilder von Schalen, die auch im Training vorkommen (n=160), MAE 1.30 vs. 1.53 ohne Duplikat (n=946). Der Effekt ist klein und in den Dichteklassen uneinheitlich (1–10: 0.63 vs. 0.39) → das Netz erkennt Schalen kaum wieder, es zählt. Der gruppierte Split bleibt trotzdem richtig (saubere Messung), aber das Paper-Protokoll überschätzt die Leistung nur wenig.
- **Nächster Schritt:** Befund im Notebook Teil 3 zeigen (Leakage gefunden, Effekt gemessen).

## E12_jitter04 — Stärkerer Farb-/Kontrast-Jitter (0.4 statt 0.2)
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Fehleranalyse E00 (Bild 13358): kontrastarme B. subtilis auf dunklem Grund werden stark unterzählt. Mehr Helligkeits-/Kontrastvariation im Training soll das Netz robuster gegen schwachen Kontrast machen. Erwartung: kleinerer Fehler bei B. subtilis, Gesamt-MAE gleich oder besser; Risiko: zu starker Jitter verwischt schwache Kolonien.
- **Abweichung von `E00_baseline`:** data.augment_params.color_jitter=0.4
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 15.12.2026:** Gelaufen. Dieser Plan-Eintrag wurde nicht automatisch ersetzt, weil ihm die Lauf-Markierung fehlte. Resultat und Interpretation stehen im Eintrag «E12_jitter04» weiter unten (dort `<!-- run:E12_jitter04 -->`).

## E13_resnet34 — Tieferes Backbone: ResNet34
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Der Fehler konzentriert sich auf dichte Platten (51-100 Kolonien: MAE ~4.5). Ein tieferes Netz (21 statt 11 Mio. Parameter) könnte komplexere Muster wie verschmolzene Kolonien besser auflösen. Erwartung: kleinerer MAE bei >50 Kolonien; bei ~3000 Trainingsbildern aber Overfitting-Risiko.
- **Abweichung von `E00_baseline`:** model.arch=resnet34
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 15.12.2026:** Gelaufen. Dieser Plan-Eintrag wurde nicht automatisch ersetzt, weil ihm die Lauf-Markierung fehlte. Resultat und Interpretation stehen im Eintrag «E13_resnet34» weiter unten (dort `<!-- run:E13_resnet34 -->`).

## E13_resnet50 — Tieferes Backbone: ResNet50
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Abweichung von `E00_baseline`:** model.arch=resnet50
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 15.12.2026:** Gelaufen. Dieser Plan-Eintrag wurde nicht automatisch ersetzt, weil ihm die Lauf-Markierung fehlte. Resultat und Interpretation stehen im Eintrag «E13_resnet50» weiter unten (dort `<!-- run:E13_resnet50 -->`).

## E14_density — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Abweichung von `E00_baseline`:** model.arch=resnet18_density, data.target=density, train.loss=density
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 15.12.2026:** Gelaufen. Dieser Plan-Eintrag wurde nicht automatisch ersetzt, weil ihm die Lauf-Markierung fehlte. Resultat und Interpretation stehen im Eintrag «E14_density» weiter unten (dort `<!-- run:E14_density -->`).

## E15_mse_res512 — Kandidat bestes Modell: MSE-Loss + 512 px
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Kombination der zwei Faktoren, die in Welle 1 nicht schlechter als die Baseline waren (E06 MSE 1.42, E02_res512 1.50). Kein Ein-Faktor-Experiment, sondern Kandidat für das finale Modell; Entscheid erst nach den Seed-Wiederholungen von E06/E02_res512.
- **Abweichung von `E00_baseline`:** train.loss=mse, data.input_size=512
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 15.12.2026:** Gelaufen. Dieser Plan-Eintrag wurde nicht automatisch ersetzt, weil ihm die Lauf-Markierung fehlte. Resultat und Interpretation stehen im Eintrag «E15_mse_res512» weiter unten (dort `<!-- run:E15_mse_res512 -->`).

## E16_density_r50 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Abweichung von `E00_baseline`:** model.arch=resnet50_density, data.target=density, train.loss=density
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 15.12.2026:** Gelaufen. Dieser Plan-Eintrag wurde nicht automatisch ersetzt, weil ihm die Lauf-Markierung fehlte. Resultat und Interpretation stehen im Eintrag «E16_density_r50» weiter unten (dort `<!-- run:E16_density_r50 -->`).

## E02_res512_s123 — Faktor Eingabeauflösung: 512 px statt 384 px
<!-- run:E02_res512_s123 -->
- **Datum / Autor:** 2026-12-08 21:43 / Josip  (Git -)
- **Hypothese / Warum:** Mehr Pixel pro Kolonie (~22 px) sollten das Zählen dichter Platten verbessern. Erwartung: besserer MAE als E00, aber ~1.8x längere Epochen und mehr GPU-Speicher (Batch evtl. auf 16 reduzieren).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 5/11):** MAE **1.98** · RMSE 4.42 · sMAPE 24.3 % · R² 0.948 · Bias -1.02 · 1.2 min auf cuda
- **Artefakte:** `experiments/runs/E02_res512_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E02_res512: MAE 1.98, beste Epoche 5, Early Stopping nach Epoche 11 – Val-Fehler schwankt bei hoher Lernrate stark, Geduld 6 bricht zu früh ab. Zusammen: 512 px = 1.50/1.36/1.98 → sehr instabil.
- **Nächster Schritt:** Protokoll-Befund festhalten: Early Stopping mit Geduld 6 ist für einige Configs zu knapp.

## E06_loss_mse_s7 — Faktor Loss: MSE statt L1 (auf log1p-Ziel)
<!-- run:E06_loss_mse_s7 -->
- **Datum / Autor:** 2026-12-08 21:43 / Josip  (Git -)
- **Hypothese / Warum:** MSE bestraft grosse Fehler quadratisch. Erwartung: ähnlicher MAE, evtl. besserer RMSE bei dichten Platten, aber empfindlicher auf Ausreisser/Label-Rauschen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 19/20):** MAE **1.46** · RMSE 3.06 · sMAPE 17.3 % · R² 0.975 · Bias -0.26 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E06_loss_mse_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E06: MAE 1.46, Δ −0.04 [−0.20, +0.08].
- **Nächster Schritt:** Siehe E06_loss_mse.

## E06_loss_mse_s123 — Faktor Loss: MSE statt L1 (auf log1p-Ziel)
<!-- run:E06_loss_mse_s123 -->
- **Datum / Autor:** 2026-12-08 21:43 / Josip  (Git -)
- **Hypothese / Warum:** MSE bestraft grosse Fehler quadratisch. Erwartung: ähnlicher MAE, evtl. besserer RMSE bei dichten Platten, aber empfindlicher auf Ausreisser/Label-Rauschen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.48** · RMSE 3.09 · sMAPE 16.7 % · R² 0.974 · Bias -0.49 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E06_loss_mse_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E06: MAE 1.48, Δ −0.02 [−0.13, +0.08]. Drei Seeds MSE: 1.42/1.46/1.48 (Mittel 1.46) vs. L1 1.50/1.50/1.51 → höchstens ein kleiner Vorteil, nicht signifikant.
- **Nächster Schritt:** Siehe E06_loss_mse.

## E02_res512_s7 — Faktor Eingabeauflösung: 512 px statt 384 px
<!-- run:E02_res512_s7 -->
- **Datum / Autor:** 2026-12-08 21:44 / Josip  (Git -)
- **Hypothese / Warum:** Mehr Pixel pro Kolonie (~22 px) sollten das Zählen dichter Platten verbessern. Erwartung: besserer MAE als E00, aber ~1.8x längere Epochen und mehr GPU-Speicher (Batch evtl. auf 16 reduzieren).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 19/20):** MAE **1.36** · RMSE 2.91 · sMAPE 16.1 % · R² 0.977 · Bias -0.29 · 2.0 min auf cuda
- **Artefakte:** `experiments/runs/E02_res512_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E02_res512: MAE 1.36, Δ −0.15 [−0.32, −0.02].
- **Nächster Schritt:** Siehe E02_res512.

## E14_density — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
<!-- run:E14_density -->
- **Datum / Autor:** 2026-12-08 21:45 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.20** · RMSE 3.16 · sMAPE 14.8 % · R² 0.973 · Bias -0.17 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E14_density/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Hypothese bestätigt:** Dichtekarte statt einer Zahl senkt den MAE auf 1.20, Δ −0.31 [−0.50, −0.17]. Der Gewinn liegt genau bei verschmolzenen/dichten Platten: 51–100 Kolonien MAE 1.89 statt 4.48, 11–50 1.55 statt 2.01; bei 1–10 leicht schlechter (0.57 vs. 0.48). Bias −0.17 statt −0.71. Lernkurve: startet schlechter (Epoche 1 MAE 8.9, der Decoder ist neu), holt bis Epoche 20 auf. Loss-Werte nicht mit Regression vergleichbar (anderer Loss). >100 Kolonien (n=3) weiterhin stark unterzählt.
- **Nächster Schritt:** Seeds prüfen (→ _s7, _s123) und mit grösserem Encoder kombinieren (→ E16).

## E12_jitter04 — Stärkerer Farb-/Kontrast-Jitter (0.4 statt 0.2)
<!-- run:E12_jitter04 -->
- **Datum / Autor:** 2026-12-08 21:45 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00 (Bild 13358): kontrastarme B. subtilis auf dunklem Grund werden stark unterzählt. Mehr Helligkeits-/Kontrastvariation im Training soll das Netz robuster gegen schwachen Kontrast machen. Erwartung: kleinerer Fehler bei B. subtilis, Gesamt-MAE gleich oder besser; Risiko: zu starker Jitter verwischt schwache Kolonien.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 18/20):** MAE **1.47** · RMSE 3.34 · sMAPE 13.8 % · R² 0.970 · Bias -0.28 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E12_jitter04/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. MAE 1.47, Δ −0.03 [−0.21, +0.11] – kein messbarer Effekt. Bei B. subtilis sinkt der MAE zwar (2.4 vs. 5.8), aber n=13 Bilder. Hypothese (Kontrast-Robustheit) nicht belegt; das kontrastarme Bild 13358 wird erst vom Dichtemodell besser gezählt (11 → 45).
- **Nächster Schritt:** Jitter 0.2 beibehalten.

## E13_resnet34 — Tieferes Backbone: ResNet34
<!-- run:E13_resnet34 -->
- **Datum / Autor:** 2026-12-08 21:45 / Josip  (Git -)
- **Hypothese / Warum:** Der Fehler konzentriert sich auf dichte Platten (51-100 Kolonien: MAE ~4.5). Ein tieferes Netz (21 statt 11 Mio. Parameter) könnte komplexere Muster wie verschmolzene Kolonien besser auflösen. Erwartung: kleinerer MAE bei >50 Kolonien; bei ~3000 Trainingsbildern aber Overfitting-Risiko.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet34 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.35** · RMSE 3.07 · sMAPE 18.1 % · R² 0.975 · Bias -0.62 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet34/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. MAE 1.35, Δ −0.15 [−0.26, −0.05] – tieferes Netz hilft etwas (ein Seed).
- **Nächster Schritt:** ResNet50 testen (→ E13_resnet50).

## E13_resnet50 — Tieferes Backbone: ResNet50
<!-- run:E13_resnet50 -->
- **Datum / Autor:** 2026-12-08 21:46 / Josip  (Git -)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.19** · RMSE 2.60 · sMAPE 12.0 % · R² 0.982 · Bias -0.29 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet50/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. MAE 1.19, Δ −0.31 [−0.48, −0.17]; bei >100 Kolonien MAE nur 2.8 (n=3). Aber Seeds 7/123: 1.45/1.31 → Mittel 1.32, grosse Streuung. Grösseres Netz hilft im Mittel, ist aber weniger stabil als das Dichtemodell.
- **Nächster Schritt:** Mit Dichtekarte kombinieren (→ E16_density_r50).

## E14_density_s7 — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
<!-- run:E14_density_s7 -->
- **Datum / Autor:** 2026-12-08 21:46 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 20/20):** MAE **1.20** · RMSE 3.08 · sMAPE 14.6 % · R² 0.975 · Bias -0.48 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E14_density_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E14: MAE 1.20, Δ −0.31 [−0.47, −0.17].
- **Nächster Schritt:** Siehe E14_density.

## E14_density_s123 — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
<!-- run:E14_density_s123 -->
- **Datum / Autor:** 2026-12-08 21:46 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.21** · RMSE 3.13 · sMAPE 15.1 % · R² 0.974 · Bias -0.24 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E14_density_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E14: MAE 1.21, Δ −0.29 [−0.45, −0.17]. Drei Seeds 1.20/1.20/1.21 → sehr stabil; der Effekt ist robust.
- **Nächster Schritt:** Siehe E14_density.

## E15_mse_res512 — Kandidat bestes Modell: MSE-Loss + 512 px
<!-- run:E15_mse_res512 -->
- **Datum / Autor:** 2026-12-08 21:48 / Josip  (Git -)
- **Hypothese / Warum:** Kombination der zwei Faktoren, die in Welle 1 nicht schlechter als die Baseline waren (E06 MSE 1.42, E02_res512 1.50). Kein Ein-Faktor-Experiment, sondern Kandidat für das finale Modell; Entscheid erst nach den Seed-Wiederholungen von E06/E02_res512.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 17/20):** MAE **1.43** · RMSE 3.34 · sMAPE 17.2 % · R² 0.970 · Bias -0.51 · 2.0 min auf cuda
- **Artefakte:** `experiments/runs/E15_mse_res512/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. Kombination MSE + 512 px: MAE 1.43, Δ −0.07 [−0.17, +0.02] – keine Addition der (ohnehin nicht signifikanten) Einzeleffekte. Kein Ein-Faktor-Experiment, nur Kandidat.
- **Nächster Schritt:** Verworfen zugunsten der Dichtekarte.

## E16_density_r50_s7 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
<!-- run:E16_density_r50_s7 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 20/20):** MAE **0.99** · RMSE 2.74 · sMAPE 11.1 % · R² 0.980 · Bias -0.34 · 1.7 min auf cuda
- **Artefakte:** `experiments/runs/E16_density_r50_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E16: MAE 0.99, Δ −0.51 [−0.71, −0.37] – bester Einzellauf, wurde aber bewusst nicht als finales Modell gewählt (kein nachträgliches Seed-Picking).
- **Nächster Schritt:** Siehe E16_density_r50.

## E16_density_r50 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
<!-- run:E16_density_r50 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.02** · RMSE 2.69 · sMAPE 14.9 % · R² 0.981 · Bias -0.22 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E16_density_r50/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Referenz E00_baseline_cscs (GH200, Val-MAE 1.505; Seeds 1.499/1.508). Δ = gepaarter Bootstrap über dieselben 621 Val-Bilder, 95 %-KI. **Bestes Modell auf Val:** MAE 1.02, Δ −0.49 [−0.66, −0.35]; 51–100 Kolonien 1.89, 11–50 1.36. Dichtekarte und grösserer Encoder ergänzen sich (E14 −0.31, E13 −0.31 einzeln, zusammen −0.49 – teilweise additiv). Seeds: 1.02/0.99/1.48 – s123 bricht früh ab. **Als finales Modell gewählt (Seed 42, Standard-Seed, vor dem Test festgelegt).**
- **Nachtrag 2026-12-09 (Seed-Mittel):** Die Effekte oben vergleichen je Seed 42. Über drei Seeds gemittelt (Referenz 1.50): E14 1.20 (Δ −0.30), E13_resnet50 1.32 (Δ −0.19), E16 1.16 (Δ −0.34; ohne den früh abgebrochenen Seed 123: −0.50). Die Kombination bleibt die beste, die Additivität ist mit Seed-Mitteln aber schwächer als oben formuliert. Das Notebook (Teile 9, 10, 15) berichtet jetzt Mittel und Spannweite.
- **Nächster Schritt:** Einmaliger Test (→ Abschnitt «Finaler Test»: Test-MAE 0.99).

## E13_resnet50_s123 — Tieferes Backbone: ResNet50
<!-- run:E13_resnet50_s123 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.31** · RMSE 2.92 · sMAPE 11.4 % · R² 0.977 · Bias -0.24 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet50_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E13_resnet50: MAE 1.31, Δ −0.19 [−0.33, −0.07]. ResNet50: 1.19/1.45/1.31.
- **Nächster Schritt:** Siehe E13_resnet50.

## E13_resnet50_s7 — Tieferes Backbone: ResNet50
<!-- run:E13_resnet50_s7 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 17/20):** MAE **1.45** · RMSE 3.06 · sMAPE 13.3 % · R² 0.975 · Bias -0.31 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet50_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E13_resnet50: MAE 1.45, Δ −0.05 [−0.19, +0.09].
- **Nächster Schritt:** Siehe E13_resnet50.

## E16_density_r50_s123 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
<!-- run:E16_density_r50_s123 -->
- **Datum / Autor:** 2026-12-08 22:00 / Josip  (Git -)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 7/13):** MAE **1.48** · RMSE 3.49 · sMAPE 17.1 % · R² 0.967 · Bias -0.59 · 1.1 min auf cuda
- **Artefakte:** `experiments/runs/E16_density_r50_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung von E16: MAE 1.48, beste Epoche 7, Early Stopping nach Epoche 13 (Val-Loss 2.2 schwankt stark bei hoher Lernrate). Gleiches Muster wie E02_res512_s123. **Protokoll-Befund:** Early Stopping mit Geduld 6 ist für grössere Modelle zu knapp; mit Cosine-Schedule wäre volles Training über 20 Epochen sinnvoller.
- **Nächster Schritt:** Als Grenze im Bericht nennen (Seed-Streuung E16: 0.99–1.48).

---

## Finaler Test — E16_density_r50 (Seed 42), einmalig am 2026-12-08
<!-- final:E16_density_r50 -->
- **Modellwahl vorher festgelegt (nur Val):** Dichtekarten-Modell mit ResNet50-Encoder, Seed 42 (unsere Standard-Seed jeder Config, nicht der beste Seed). Val-MAE 1.02; Seeds 7/123: 0.99 / 1.48 (Seed 123 vom Early Stopping bei Epoche 13 abgebrochen). Baseline E00_baseline_cscs nur als Referenz mitgetestet; keine Entscheidung stützt sich auf den Test.
- **Ausführung:** `python -m cfu.evaluate --run E16_density_r50 --split test --final` (und `--run E00_baseline_cscs`), Clariden-Job 4139217, Split `grouped_v1` Test, lower-res, n = 1'012 Bilder, die kein Lauf zuvor gesehen hat. Dateien: `experiments/final_test/`.
- **Resultat (Test):**

| | MAE | RMSE | sMAPE | R² | Bias | ±3 bzw. ±10 % | exakt ±1 |
|---|---|---|---|---|---|---|---|
| **E16_density_r50** | **0.99** | 2.71 | 13.7 % | 0.982 | −0.22 | 96.7 % | 74.8 % |
| E00_baseline_cscs | 1.41 | 2.88 | 13.0 % | 0.980 | −0.59 | 92.2 % | 60.7 % |

- **Differenz (gepaarter Bootstrap, 5'000 Ziehungen):** −0.42 Kolonien [95 %-KI −0.52, −0.32]. Pro Bild: 30 % besser (um > 0.5), 59 % gleich, 11 % schlechter.
- **Nach Dichteklasse (Test, MAE E16 vs. Baseline):** 0: 0.08 vs. 0.03 (n=66) · 1–10: 0.39 vs. 0.41 (n=448) · 11–50: 1.26 vs. 2.02 (n=428) · 51–100: **2.71 vs. 4.55** (n=65) · >100: 20.9 vs. 14.8 (n=5).
- **Interpretation:**
  - **Keine Überanpassung an Val:** Test-MAE 0.99 liegt auf Val-Niveau (1.02); die Baseline ebenso (Test 1.41 vs. Val 1.51). Das Protokoll (gruppierter Split, Test erst jetzt) hat gehalten.
  - **Der Gewinn entsteht dort, wo die Hypothese ihn erwartet:** bei 11–100 Kolonien, wo Kolonien verschmelzen (−0.76 bzw. −1.84). Bei 0–10 Kolonien sind beide Modelle praktisch gleich gut; der Bias halbiert sich (−0.59 → −0.22).
  - **Grenzen, ehrlich:** (1) >100 Kolonien: nur 5 Testbilder, dort unterzählt E16 stärker als die Baseline (Bias −20.9) – keine belastbare Aussage, aber ein Warnsignal für sehr dichte Platten. (2) sMAPE ist bei E16 leicht höher (13.7 vs. 13.0 %), getrieben von leeren Platten (2 leere Platten mit kleiner Vorhersage > 0). (3) Seed-Streuung: eine von drei E16-Wiederholungen brach früh ab (Val 1.48) – das Trainingsprotokoll (Early Stopping, Geduld 6) ist für dieses Modell nicht robust. (4) Bei einigen Mischkulturen (z.B. Val 15009/15844) bleibt die Vorhersage bei der Zahl sichtbarer Flecken statt der AGAR-Zahl; ob dort echte Teilkolonien oder Mehrfach-Annotationen vorliegen, lässt sich am Bild nicht entscheiden. (5) Nur lower-res-Subset; Cross-Domain (dark) und externer Datensatz (Makrai) nicht getestet.
  - Schwächste Spezies im Test: B. subtilis (MAE 5.4, n=21, dichte und kontrastarme Platten), danach Mischkulturen (1.3, n=375).
- **Danach:** Testset wird nicht mehr verwendet. Keine Modelländerung auf Basis dieser Zahlen.

## E10_dark — Anderes Subset: Training auf dark (DSLR, 3456x4000 -> 1024 px) statt lower-res
<!-- run:E10_dark -->
- **Datum / Autor:** 2026-12-08 23:18 / Josip  (Git -)
- **Hypothese / Warum:** Dark hat 1.4x mehr Bilder, aber kleinere Kolonien (~3 % der Bildbreite) und einen grösseren Dichtebereich (bis 300). Erwartung: höherer absoluter MAE als E00. Zusätzlich Cross-Domain-Test: dieses Modell auf lower-res Val auswerten und E00 auf dark Val (python -m cfu.evaluate --run ... --subsets ...).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['dark'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **2.58** · RMSE 7.74 · sMAPE 11.8 % · R² 0.969 · Bias -1.10 · 2.0 min auf cuda
- **Artefakte:** `experiments/runs/E10_dark/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Eigenes Val-Set (dark, n=700) → MAE 2.58 ist **nicht** mit lower-res (1.505) vergleichbar. dark ist dichter (76 Platten mit 51–100, 49 mit >100 Kolonien; lower-res: 41 bzw. 3) und die Kolonien sind kleiner (Median 3.9 % statt 5.2 % der Bildbreite). Hypothese «höherer absoluter MAE» bestätigt, der relative Fehler ist aber gut (sMAPE 11.8 %, R² 0.969). Lernkurve: beste Epoche 20 von 20 – noch nicht ausgelernt, mehr Epochen könnten helfen. Fehler wie bei lower-res bei dichten Platten (51–100: 4.67, >100: 18.0, Unterzählung). Cross-Domain (siehe Abschnitt unten): auf lower-res-Val MAE 11.2 – das dark-Modell überträgt sich nicht.
- **Nächster Schritt:** Cross-Domain-Matrix (Abschnitt «Cross-Domain» unten); dark-Modell nicht für lower-res verwenden.

## E11_lowres_dark — Beide Subsets kombiniert (lower-res + dark)
<!-- run:E11_lowres_dark -->
- **Datum / Autor:** 2026-12-08 23:18 / Josip  (Git -)
- **Hypothese / Warum:** Mehr und vielfältigere Daten (zwei Kameras, zwei Beleuchtungen). Erwartung: pro Subset mindestens so gut wie die Einzelmodelle (E00, E10), robuster gegenüber Domänenwechsel – und das beste Modell für den Makrai-Test.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres', 'dark'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 15 Epochen · Seed 42
- **Resultat (Val, beste Epoche 12/15):** MAE **2.35** · RMSE 8.47 · sMAPE 17.7 % · R² 0.941 · Bias -1.10 · 2.4 min auf cuda
- **Artefakte:** `experiments/runs/E11_lowres_dark/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Gemischtes Val-Set (n=1'321) → MAE 2.35 nur als Mittelwert; aussagekräftig ist die Aufteilung: lower-res 1.62 (Spezialist E00_baseline_cscs: 1.505), dark 3.00 (Spezialist E10: 2.58). **Hypothese «pro Subset mindestens so gut wie die Einzelmodelle» nicht bestätigt:** auf beiden Subsets etwas schlechter (+0.11 bzw. +0.42). Aber: ein einziges Modell funktioniert auf beiden Kameras, während jeder Spezialist auf dem fremden Subset versagt (MAE 11–28). Einschränkung: E11 lief nur 15 statt 20 Epochen (Config, wegen ~2.5× mehr Bildern) und hat bei Epoche 12 sein Bestes – kein reiner Ein-Faktor-Vergleich. Bias −1.10, vor allem dichte dark-Platten unterzählt.
- **Nächster Schritt:** Für den Einsatz mit unbekannter Kamera ist das gemischte Modell die robustere Wahl; Kombination mit der Dichtekarte wäre der nächste Schritt (nicht mehr durchgeführt).

---

## Cross-Domain (Val, keine Testdaten) — trainiert auf × ausgewertet auf
<!-- crossdomain -->
- **Ausführung:** `python -m cfu.evaluate --run <RUN> --split val --subsets <lowres|dark> --prepared agar_lowres_dark_1024`, Clariden-Job 4139642. Dateien: `experiments/runs/<RUN>/val_<subset>_predictions.csv`. Nur Val – das Testset wird nicht verwendet.
- **Matrix (Val-MAE in Kolonien; fett = eigenes Subset):**

| trainiert auf ↓ / ausgewertet auf → | lower-res (n=621) | dark (n=700) |
|---|---|---|
| E00_baseline_cscs (lower-res, ResNet18-Regression) | **1.51** | 27.86 |
| E16_density_r50 (lower-res, Dichtekarte ResNet50) | **1.02** | 23.07 |
| E10_dark (dark, ResNet18-Regression) | 11.16 | **2.58** |
| E11_lowres_dark (beide, ResNet18-Regression) | **1.62** | **3.00** |

- **Interpretation:**
  - **Starker Domänenbruch in beide Richtungen:** Ein Modell, das nur eine Kamera gesehen hat, zählt auf der anderen 4–18× schlechter. E00 auf dark sagt fast immer ~0 voraus (Bias −27.8; «zählbar» nur in 2.4 % der Fälle erkannt).
  - **Nicht nur ein Dichte-Effekt:** dark-Val ist zwar dichter (76 Platten mit 51–100, 49 mit >100 Kolonien), aber auch bei **dünnen Platten (1–10 Kolonien)** versagt E00 auf dark (MAE 3.0, Bias −3.0 – Kolonien werden schlicht übersehen) und E10 auf lower-res (MAE 2.7). Ursache sind Aussehen und Aufnahme: dunkler Hintergrund vs. heller, andere Kamera/Beleuchtung, kleinere Kolonien (Median 3.9 % vs. 5.2 % der Bildbreite).
  - **Dichtekarte überträgt sich etwas besser:** E16 auf dark 23.1 statt 27.9, bei 1–10 Kolonien 1.8 statt 3.0 und kaum Bias (+0.35) – lokales Zählen generalisiert besser als die globale Zahl. Aber leere dark-Platten bekommen ~3 Kolonien (Fehlalarm), dichte werden weiter massiv unterzählt.
  - **Gemischtes Training (E11) löst das Problem weitgehend:** ein Modell für beide Kameras, mit kleinem Preis gegenüber den Spezialisten (+0.11 bzw. +0.42).
  - **Folgerung für den Einsatz:** Das finale Modell E16 (nur lower-res) ist **nur für diese Kamera** gültig. Für eine neue Aufnahmesituation müssten Daten dieser Domäne ins Training (wie E11) – das gilt auch für den externen Makrai-Datensatz (Smartphone-Fotos), der nicht getestet wurde.


---

## Nachtrag 09.12.2026 — Code-Stand pro Lauf (git_commit fehlte)
<!-- nachtrag:git_commit -->
- **Befund:** Die Spalte `git_commit` in `results.csv` und `summary.json` ist bei allen Läufen leer. Ursache war ein Bug in `cfu.utils.git_commit()` (`git rev-parse --short` ohne `HEAD` → Fehler → leerer String), nicht fehlendes `.git` auf CSCS. Behoben in `abc71ba` mit Regressionstest; neue Läufe schreiben den Commit wieder.
- **Rekonstruktion (Näherung):** Die bestehenden Zeilen bleiben unverändert (Regel 3). Die Tabelle nennt pro Lauf den letzten Commit, der `src/` oder `configs/` vor dem Laufende verändert hat, und den Commit, mit dem die Artefakte ins Repo kamen. Einschränkungen: Code wurde per `rsync` nach CSCS kopiert, nicht committete Änderungen sind also nicht ausgeschlossen; das «Ende» der CSCS-Läufe ist der Zeitpunkt des Zusammenführens (`merge_results.py`), nicht des Trainings; Commit-Zeiten können durch Rebase verschoben sein. Die Configs der Läufe liegen zusätzlich als `experiments/runs/<RUN>/config.yaml` vor – sie sind die verlässliche Quelle für die Einstellungen.

| Lauf | Ende | letzter Code-Commit (`src/`, `configs/`) vor Laufende | Artefakte committet in |
|---|---|---|---|
| E00_baseline | 2026-10-21 13:22 | `e1612cf` | `3435468` |
| baseline_smoke_smoke | 2026-10-21 21:16 | `b055931` | `c61836b` |
| E00_baseline_smoke | 2026-12-08 20:12 | `b055931` | `4af8c07` |
| E03_no_augment | 2026-12-08 20:19 | `b055931` | `f3a00d2` |
| E00_baseline_s7 | 2026-12-08 20:20 | `b055931` | `f3a00d2` |
| E00_baseline_s123 | 2026-12-08 20:20 | `b055931` | `f3a00d2` |
| E00_baseline_cscs | 2026-12-08 20:20 | `b055931` | `f3a00d2` |
| E02_res224_cscs | 2026-12-08 20:20 | `b055931` | `f3a00d2` |
| E06_loss_mse | 2026-12-08 20:21 | `b055931` | `f3a00d2` |
| E08_small_cnn | 2026-12-08 20:21 | `b055931` | `f3a00d2` |
| E09_lr_1e-3 | 2026-12-08 20:21 | `b055931` | `f3a00d2` |
| E02_res512 | 2026-12-08 20:22 | `b055931` | `f3a00d2` |
| E07_target_count | 2026-12-08 20:22 | `b055931` | `f3a00d2` |
| E05_head_only | 2026-12-08 20:23 | `b055931` | `f3a00d2` |
| E04_scratch | 2026-12-08 20:24 | `b055931` | `f3a00d2` |
| E09_lr_1e-4 | 2026-12-08 20:24 | `b055931` | `f3a00d2` |
| E01_paper_split | 2026-12-08 20:25 | `b055931` | `f3a00d2` |
| E02_res512_s123 | 2026-12-08 21:43 | `4414582` | `ac0e1e4` |
| E06_loss_mse_s7 | 2026-12-08 21:43 | `4414582` | `ac0e1e4` |
| E06_loss_mse_s123 | 2026-12-08 21:43 | `4414582` | `ac0e1e4` |
| E02_res512_s7 | 2026-12-08 21:44 | `4414582` | `ac0e1e4` |
| E14_density | 2026-12-08 21:45 | `4414582` | `ac0e1e4` |
| E12_jitter04 | 2026-12-08 21:45 | `4414582` | `ac0e1e4` |
| E13_resnet34 | 2026-12-08 21:45 | `4414582` | `ac0e1e4` |
| E13_resnet50 | 2026-12-08 21:46 | `4414582` | `ac0e1e4` |
| E14_density_s7 | 2026-12-08 21:46 | `4414582` | `ac0e1e4` |
| E14_density_s123 | 2026-12-08 21:46 | `4414582` | `ac0e1e4` |
| E15_mse_res512 | 2026-12-08 21:48 | `4414582` | `ac0e1e4` |
| E16_density_r50_s7 | 2026-12-08 21:59 | `433f634` | `ac0e1e4` |
| E16_density_r50 | 2026-12-08 21:59 | `433f634` | `ac0e1e4` |
| E13_resnet50_s123 | 2026-12-08 21:59 | `433f634` | `ac0e1e4` |
| E13_resnet50_s7 | 2026-12-08 21:59 | `433f634` | `ac0e1e4` |
| E16_density_r50_s123 | 2026-12-08 22:00 | `433f634` | `ac0e1e4` |
| E10_dark | 2026-12-08 23:18 | `cdcaa92` | `3bafb0d` |
| E11_lowres_dark | 2026-12-08 23:18 | `cdcaa92` | `3bafb0d` |


## Nachtrag 09.12.2026 — Smoke-Läufe in results.csv
<!-- nachtrag:smoke -->
- `baseline_smoke_smoke` (21.10.) und `E00_baseline_smoke` (08.12.) sind **Pipeline-Tests** (`--smoke`, 2 Epochen, Val-MAE ~13.7) und keine Experimente. Sie bleiben in `results.csv` und `experiments/runs/` stehen (Regel 3), werden aber von `cfu.analysis.results_table()` standardmässig ausgeblendet (`include_smoke=True` zeigt sie) und erscheinen nicht in `RESULTS.md`.

## E17_bs16 — Faktor Batchgrösse: 16 statt 32
- **Status:** geplant (2026-12-09, Josip)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Kleinere Batches = doppelt so viele, verrauschtere Gradientenschritte pro Epoche (implizite Regularisierung). Erwartung: Val-MAE gleich oder leicht besser (innerhalb ±0.1 der Seed-Streuung), unruhigere Lernkurve, längere Laufzeit.
- **Abweichung von `E00_baseline`:** train.batch_size=16
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 16.12.2026:** Nicht auf Clariden gerechnet, sondern auf Apple-GPUs: `E17_bs16_studio` (+ `_s7`, `_s123`, Mac Studio) und `E17_bs16_mps` (MacBook), je mit eigener Referenz vom selben Gerät. Resultat im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.

## E17_bs64 — Faktor Batchgrösse: 64 statt 32
- **Status:** geplant (2026-12-09, Josip)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Grössere Batches = halb so viele Optimierungsschritte in 20 Epochen bei gleicher Lernrate. Erwartung: glattere Lernkurve, aber Val-MAE leicht schlechter (Netz nach 20 Epochen weniger weit trainiert, ähnlich E09_lr_1e-4).
- **Abweichung von `E00_baseline`:** train.batch_size=64
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_
- **Nachtrag 16.12.2026:** Nicht auf Clariden gerechnet, sondern auf Apple-GPUs: `E17_bs64_studio` (+ `_s7`, `_s123`, Mac Studio) und `E17_bs64_mps` (MacBook), je mit eigener Referenz vom selben Gerät. Resultat im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.


## Integrationsnachtrag 13.12.2026 – Katharinas unabhängige Colab-Läufe
- E02_res224: 224 px, Val-MAE 1.6466, importiert von exp/E02_res224. Der Gruppenlauf E02_res224_cscs bleibt separat; Geräte-/Umgebungsunterschiede nicht als Seed-Effekt interpretieren.
- E08_small_cnn_katharina: unabhängiger Lauf, Val-MAE 3.3009, beste Epoche 6/14; ursprünglich ebenfalls E08_small_cnn genannt. Zur Vermeidung einer Kollision mit Jeremys E08_small_cnn (MAE 3.3372, Epoche 7/15) ist nur der Importname ergänzt. Config-Snapshot und Vorhersagen bleiben unverändert; Herkunft steht in IMPORT_SOURCE.json. Gleicher Seed bedeutet bei anderer Hardware/Umgebung keine unabhängige Seed-Wiederholung.
- Beide Zusatzläufe dienen der Dokumentation und verändern nicht die bereits am 08.12. getroffene finale Modellauswahl. Keine erneute Testauswertung.
- Korrigierte Grad-CAM-Karten des Katharina-Laufs samt ausführlicher Interpretation liegen unter experiments/runs/E08_small_cnn_katharina/explainability_corrected_20261213_142019_756150. Alte unkorrekte Karten sind ausdrücklich nicht Interpretationsgrundlage.
- Noch ausstehend: Review/Merge der Integrationsänderungen und formaler Abgabeabgleich mit den separaten Moodle-Projektvorgaben.

- Abschlussprüfung Integration: 37 gespeicherte Läufe und zwei finale Testtabellen nachgerechnet ohne Abweichungen. 10 CPU-Tests bestanden. Korrigierte Grad-CAM-Vorhersagen des Katharina-Laufs zusätzlich mit echtem Checkpoint auf CPU geprüft. Der vollständige Abgabe-Notebook-Neulauf auf Zielhardware bleibt ausstehend; keine neue Testset-Modellauswahl.


## Erweiterter Folien-Bonus: Grad-CAM, Integrated Gradients und Occlusion

Die W07-Methoden wurden auf drei vorab festgelegten Validierungsbeispielen des unveränderten SmallCNN verglichen: Einzelkolonie 16129, dichte Mischkultur 15346 und Beleuchtungs-Ausreisser 13358. Keine neuen Trainingsläufe, keine neue Testauswertung und keine Änderung der bereits final festgelegten Gruppen-Modellwahl.

**Methode:** Alle Erklärungen beziehen sich auf die log1p-Ausgabe, nicht auf eine Klassenwahrscheinlichkeit. IG verwendet 64 Trapezschritte mit schwarzer und verschwommener Baseline (GaussianBlur-Radius 16 vor der Eingabeskalierung). Die signierten RGB-Attributionen werden summiert; ihre Summe wird gegen f(Input)-f(Baseline) geprüft. Occlusion verwendet 96×96-Patches bei Schrittweite 48 (49 Positionen) und vergleicht Trainings-Mittelfarbe mit Schwarz. Positive Occlusion-Werte bedeuten sinkende Ausgabe nach Maskierung, negative bedeuten steigende Ausgabe.

**Interpretation:**
- 16129: Grad-CAM und IG betonen die einzelne Kolonie. Die Occlusion mit Mittelfarbe senkt die Vorhersage beim Abdecken dieser Region. Schwarze Patches verändern auch Hintergrundbereiche und können die Ausgabe erhöhen. Der Füllwert beeinflusst die Erklärung sichtbar.
- 15346: IG hebt lokale Koloniestrukturen hervor, Grad-CAM zeigt breite Bereiche, Occlusion grosse Regionen. Das Modell unterschätzt dennoch stark (104 → 46.1). Eine plausible Erklärungskarte beweist keine korrekte Zählung; die Methoden haben unterschiedliche räumliche Auflösung.
- 13358: Grad-CAM zeigt positive Beiträge überwiegend an Rand/Umgebung. Occlusion im Inneren kann die Ausgabe erhöhen; IG zeigt dort auch negative Beiträge. Dies ist mit einer Fehlreaktion auf diese Bildkonstellation vereinbar. Es beweist weder eine isolierte Farbursache noch einen systematischen Effekt für die gesamte Spezies.

**Numerische Prüfung:** Der grösste absolute IG-Completeness-Rest beträgt rund 0.0093 log1p-Einheiten. Nahezu vollständige numerische Attribution ist kein Nachweis einer kausalen Erklärung. Rohdaten und Restfehler liegen in integrated_gradients_completeness.csv und den NPZ-Dateien.

**Visualisierung und Grenzen:** IG-Farbskalen sind pro Karte symmetrisch am 99.5-Perzentil des absoluten Werts abgeschnitten; gesättigte Extremwerte sind mit Pfeilen an der Farbskala gekennzeichnet. Die unveränderten Rohattributionen bleiben gespeichert. Farben zwischen Methoden/Bildern sind wegen unterschiedlicher Einheiten und Skalen nicht absolut vergleichbar. Schwarze Baseline, Blur und maskierte Bilder können ausserhalb der Trainingsverteilung liegen; ein verdecktes Bild hat zudem keine unveränderte echte Koloniezahl. Drei ausgewählte Beispiele sind kein repräsentativer Robustheitsnachweis. Übervertrauen in überzeugende Heatmaps vermeiden (W07).

### Untergruppen und Fairness-Einordnung
AGAR enthält keine Menschen und keine geschützten demografischen Merkmale. Demographic Parity oder Equalized Odds werden deshalb nicht als erfüllte soziale Fairnesskriterien behauptet. Stattdessen werden Fehler nach Spezies/Dichte, die Häufigkeit des Zählbereichs 25–250 sowie Vorhersagerate, TPR, FPR und PPV ausgewiesen. Wahrheitslabels werden für kategoriale Entscheidungen zur Vermeidung numerischer log1p-Rücktransformationsfehler auf ganze Zahlen gerundet.

Beim finalen Gruppenmodell E16 liegt der Val-MAE bei B. subtilis bei 2.209 (n=13), bei Mischkulturen bei 1.644 (n=203). Die Häufigkeit des Bereichs 25–250 unterscheidet sich stark; gleiche Vorhersageraten pro Spezies wären daher kein sinnvolles pauschales Ziel. Ein TPR von 1 bei nur elf positiven B.-subtilis-Beispielen beweist keine perfekte Robustheit. Fehlende Nenner werden als NaN statt als perfekte Werte ausgegeben. Dies ist eine Leistungs-/Verteilungsanalyse, kein demografischer Fairnessnachweis.

### Unsicherheit und Referenzen
Für sechs Modellvergleiche wurde ein gepaarter Bootstrap mit 2000 Wiederholungen über die 607 Petrischalen-Gruppen der 621 Val-Bilder gerechnet. Negative MAE-Differenz bedeutet Vorteil gegenüber E00_baseline_cscs. Diese Intervalle berücksichtigen die Auswahl der Schalen, nicht die Trainingsseed-Streuung; sie sind explorativ und keine mehrfachtestkorrigierten Signifikanzbelege. Finale Testdaten wurden dafür nicht verwendet.

Eine ausschliesslich auf Train bestimmte konstante Median-Referenz (12 Kolonien) erreicht Val-MAE 14.754. Das SmallCNN hat 2,354,145 Parameter (rund 8.98 MiB FP32-Gewichte), der ResNet18-Regressor 11,177,025 (42.64 MiB). Diese Zahlen enthalten keine Aktivierungen, Optimiererzustände oder gemessenen Geschwindigkeitsvorteile. Pruning oder Distillation wurden damit nicht durchgeführt.

---

## Externer Test — Makrai et al. 2023 mit E00_baseline (nur Auswertung), 15.12.2026
<!-- external:makrai:E00_baseline -->
- **Warum:** Schon zwischen zwei AGAR-Kameras bricht die Leistung ein (Cross-Domain oben). Makrai ist der realistische Einsatzfall: anderes Labor, Handyfotos (Nexus 5X, iPhone 6, Huawei P30 lite), 24 Spezies, 2–747 Kolonien, schwarzer oder weisser Hintergrund. Drei Spezies gibt es auch in AGAR (sp11 *E. coli*, sp18 *P. aeruginosa*, sp21 *S. aureus*), und 146 Platten wurden auf beiden Hintergründen fotografiert. Damit lassen sich «neue Spezies» und «neue Aufnahme» trennen.
- **Hypothese:** Der Fehler steigt stark. Liegt es an den Spezies, sind die drei bekannten Spezies deutlich besser als die 21 neuen.
- **Ausführung:** `python -m cfu.evaluate --run E00_baseline --external makrai` (CPU, Code-Stand `02be4f6`). Checkpoint des Colab-Laufs E00_baseline; geprüft: Vorhersagen auf sechs Val-Bildern identisch mit `val_predictions.csv`. Makrai-Bilder wie im Oktober vorbereitet (`makrai_prep`: EXIF-Orientierung, längere Seite 1024 px), danach dieselbe Vorverarbeitung wie AGAR-Val (Letterbox auf Quadrat, 384 px, Normalisierung aus Train). Kein Training, keine Anpassung, alle 369 Bilder als ein Testsatz. Dateien: `experiments/runs/E00_baseline/external_makrai_predictions.csv` (mit Kamera und Platten-Paar), `external_makrai_metrics.json`.
- **Warum E00 und nicht E16:** Nur der E00-Checkpoint war ausserhalb von Clariden verfügbar. Die Modellwahl vom 08.12. (E16) bleibt unverändert; Makrai beeinflusst keinen Entscheid. Das AGAR-Testset wurde nicht verwendet.
- **Resultat:** MAE 77.8 · sMAPE 54.5 % · R² 0.29 · Bias −37.1 (gleiches Modell auf AGAR-Val: MAE 1.48, sMAPE 14.2 %).
  - Zahlbereich des Trainings (≤ 225 Kolonien, n = 278): sMAPE 48.8 %. 101–225 Kolonien: Median vorhergesagt/wahr 1.18; über 225 (n = 91, mehr als jede Trainingsplatte): 0.55.
  - Spezies (≤ 225): bekannte 48.6 %, neue 48.8 %. Dieselben drei Spezies auf AGAR-Val: 8.1 / 10.8 / 14.4 %.
  - Hintergrund (≤ 225): schwarz 32.8 %, weiss 68.3 %. **Gepaart, dieselben 146 Platten:** schwarz 37.6 %, weiss 77.0 %, Differenz +39.4 Prozentpunkte [95 %-KI 29.0, 49.8] (Bootstrap über Platten, 5'000 Ziehungen); Median vorhergesagt/wahr 1.02 gegenüber 0.56. Weniger als 20 % der wahren Zahl: 36 Bilder auf Weiss, 3 auf Schwarz.
  - Koloniegrösse (Boxbreite / Bildbreite, Median pro Bild, gleiche Definition wie `box_median_rel`): Makrai 2.7 %, AGAR lower-res 5.2 %.
- **Interpretation:**
  - «Fehler steigt stark» bestätigt. «Die Spezies ist der Grund» **verworfen**: Die bekannten Spezies sind auf Makrai gleich schlecht wie die neuen.
  - Der stärkste der geprüften Faktoren ist der Hintergrund, gemessen an denselben Platten – also kein Effekt unterschiedlicher Platten. Auf Weiss unterzählt das Modell massiv.
  - Dazu kommen halb so grosse Kolonien (bei 384 px etwa 10 statt 20 Pixel) und ein Zahlbereich über dem Training. Ein Regressionsnetz extrapoliert nicht über die grösste gesehene Zahl hinaus.
  - Label-Rauschen erklärt den Fehler nicht: Die 146 unabhängig annotierten Paare unterscheiden sich im Median um 1 Kolonie (Phase 0).
  - Folgerung wie bei Cross-Domain: Das Modell gilt nur für die AGAR-Aufnahmesituation. Für einen Einsatz bräuchte es Trainingsbilder aus der Zielsituation (z.B. ein Teil der Makrai-Platten im Training, gruppiert nach Platten-Paaren) oder Augmentation von Hintergrund und Massstab.
- **Grenzen:** Nur die Baseline, ein Seed. E16 (Dichtekarte) und E11 (beide Subsets) nicht getestet, ihre Checkpoints liegen auf Clariden. Makrai wurde nach einem anderen Protokoll annotiert.
- **Nächster Schritt (optional, nur Auswertung):** `python -m cfu.evaluate --run E16_density_r50 --external makrai` und `--run E11_lowres_dark` auf Clariden.
- **Nachtrag 16.12.2026:** E16 wurde auf dem Mac Studio neu trainiert und auf Makrai ausgewertet, zusammen mit drei weiteren Baseline-Seeds (Eintrag «Externer Test — Makrai mit E16 (Studio)» weiter unten). Zwei Punkte dieses Eintrags gelten danach nur eingeschränkt: (1) Der relative Fehler dieses Laufs (54.5 %) liegt am oberen Rand; drei weitere Seeds derselben Konfiguration erreichen 40.9–48.0 %. (2) «Bekannte Spezies gleich schlecht wie neue» gilt nur für diesen Lauf; mit den Studio-Seeds sind die bekannten Spezies 9–11 Prozentpunkte besser, in keinem Lauf messbar. «Spezies verworfen» heisst darum: nicht der Hauptgrund. Der gepaarte Hintergrund-Effekt bestätigt sich in allen Läufen (+20 bis +39 Prozentpunkte).

## Erklärbarkeit — Integrated Gradients gegen Grad-CAM, mit Sanity Check (E00_baseline), 15.12.2026
<!-- explain:E00_baseline -->
- **Warum:** Grad-CAM zeigt Regionen in 12×12 Zellen (32 px pro Zelle bei 384 px); eine Kolonie ist im Median rund 20 px gross. Ob das Netz auf einzelne Kolonien schaut, lässt sich damit kaum beantworten. Integrated Gradients (W07) gibt jedem Pixel einen Beitrag – eine Karte aus Punkten statt einer Heatmap –, und die Beiträge summieren sich zur Ausgabe, wie bei einer Zählung. Entscheid (Jeremy, 15.12.): IG zusätzlich zu Grad-CAM. Nicht gewählt: Saliency/SmoothGrad (keine Summeneigenschaft, unruhiger), LIME (Segmente grösser als Kolonien, stark abhängig von der Segmentierung).
- **Hypothese:** IG legt deutlich mehr Attribution in die Kolonie-Boxen als Grad-CAM und deutlich mehr als dasselbe Netz mit Zufallsgewichten (Sanity Check nach Adebayo et al. 2018).
- **Ausführung:** `python scripts/explain_baseline.py --run E00_baseline --images <agar_lowres_1024/images> --n 30 --steps 32` (CPU, rund 15 min). Bilder: vier vorab festgelegte aus der Fehleranalyse (16129, 13358, 15346, 15009) und 30 zufällige Val-Bilder, geschichtet nach Dichteklasse (Seed 42). IG mit stark verwischtem Vergleichsbild (Gauss, Radius 16), 32 Schritte, bei grossem Summenrest 64. Grad-CAM auf `layer4`. Mass: Anteil der positiven Attribution in den AGAR-Boxen im Verhältnis zu deren Flächenanteil (Lift, 1 = Zufall). Zufallsnetz: gleiche Architektur, zufällige Gewichte (Seed 0). Nur Val, kein Test. Dateien: `experiments/explainability/E00_baseline/` (summary.json, explanations_in_boxes.csv, gradcam_vs_ig.png).
- **Resultat (Median über 34 Bilder):** Boxen bedecken 4.5 % des Bildes. Davon in den Boxen: Grad-CAM 7.0 % (Lift 1.39), IG 42.7 % (Lift 6.7). Zufallsnetz: Grad-CAM 5.0 % (Lift 1.11), IG 5.8 % (Lift 1.23). IG vor Grad-CAM und trainiert vor Zufall bei 34 von 34 Bildern (Wilcoxon p ≈ 1e-10). Rangkorrelation der Karten trainiert gegen Zufall: Grad-CAM 0.20, IG 0.72. IG-Summenrest im Median 2.3 % der Ausgabedifferenz, bei 4 Bildern über 5 % (max. 20 %).
- **Interpretation:**
  - Hypothese bestätigt: Die Baseline schaut auf die Kolonien, und das ist gelernt – das Zufallsnetz liegt auf Zufallsniveau.
  - Grad-CAM ist für diese Aufgabe zu grob: Es zeigt, dass das Netz die Schale nutzt, nicht welche Kolonie.
  - Der Sanity Check zeigt eine Schwäche von IG: Die Rangfolge der Pixel ist beim Zufallsnetz ähnlich (0.72), weil «Bild minus verwischtes Bild» an allen Kanten gross ist (Schalenrand, Schrift, Kolonien). Eine IG-Karte muss gemessen und mit einem Zufallsnetz verglichen werden, nicht nur angeschaut.
  - Fehlerfälle: Bei 15009 und 15844 bilden die 47 bzw. 43 AGAR-Boxen 15 bzw. 16 Gruppen sich überlappender Boxen (IoU > 0.1). Das Netz sagt 16 bzw. 17 voraus, und IG markiert die sichtbaren Flecken. Das Netz zählt Flecken, die Annotation Teilkolonien; ob diese echt sind, lässt sich am Bild nicht entscheiden. Bei der dichten Mischkultur 15346 (104 → 74) tragen viele der kleinsten Kolonien kaum Attribution – passend zur Unterzählung dichter Platten.
- **Grenzen:** Ein Modell, ein Seed, 34 Bilder. Die Boxen sind nur eine Näherung für «richtig hinschauen».

## Integrationsnachtrag 15.12.2026 — Zusammenführung für die Abgabe
<!-- nachtrag:integration-15-12 -->
- **Branch `abgabe/integration`:** `feat/abgabe-fazit` (Josip, 15.12.) und `feat/abgabe-audit` (Katharina, 14.12.) zusammengeführt, dazu `feat/docs-cleanup` (Josip, 09.12.; war in keinem der beiden enthalten – das Journal verwies schon auf `include_smoke`). Aus `exp/E02_res224` zusätzlich `scripts/compare_resolution.py`, das die Dateien in `experiments/comparisons/E00_vs_E02_res224/` erzeugt hat. Nicht übernommen: `jeremynathan/sandbox` (Mac-Studio-Test).
- **Notebook:** Katharinas angehängte Abschnitte an die passenden Stellen verschoben (Modellgrösse/Aufwand und Bootstrap über Petrischalen → Teil 9, Colab-Wiederholungen → Teile 9/10, Untergruppen → Teil 11, SmallCNN-Gegenprobe → Teil 13). Neu: absolute Zahlen pro Spezies und Split mit ECDF (Teil 3), externer Test Makrai (Teil 12), IG mit Sanity Check (Teil 13).
- **Code:** `cfu.evaluate.load_run` setzt beim Laden eines Checkpoints `pretrained = False` (sonst würden vorher die ImageNet-Gewichte heruntergeladen; die geladenen Gewichte sind identisch). Makrai-Vorhersagen enthalten Kamera und Platten-Paar. Neu: `scripts/explain_baseline.py`, `scripts/mac/run_batch_mps.sh`.
- **Keine** neue Testauswertung, keine Änderung der Modellwahl.

---

## Nachtrag 15.12.2026 — Katharinas Original-Einträge zu ihren Colab-Läufen
<!-- nachtrag:katharina-original -->
_(Übernommen von Claude aus `exp/E02_res224` und `exp/E08_small_cnn`, 15.12.2026 – Katharina bitte prüfen.)_
- **Warum:** Beim Zusammenführen kam nur die Kurzfassung ins Journal (Integrationsnachtrag 13.12.). Damit jeder Lauf aus `results.csv` einen vollständigen Eintrag hat, folgen Katharinas Original-Einträge – inklusive abgebrochenem Vorversuch und korrigierter Grad-CAM-Normalisierung.
- **Änderungen am Text:** keine, ausser Run-Name `E08_small_cnn` → `E08_small_cnn_katharina` samt Pfaden (Namenskollision mit Jeremys Lauf), Lauf-Name in einer Überschrift und ein entfernter Verweis auf die interne Abgabe-Checkliste. Der Ordner des abgebrochenen Vorversuchs (`experiments/interrupted/E08_20261209_124434/`) ist ebenfalls übernommen.
- **Weiterer Ordner ohne Resultat:** `experiments/runs/E00_baseline_juk/` enthält nur eine `config.yaml` vom 21.10.2026 (Einrichtungstest von Josip, Commit `c61836b`). Kein abgeschlossener Lauf, darum keine Zeile in `results.csv`.

## E02_res224 — Faktor Eingabeauflösung: 224 px statt 384 px
<!-- run:E02_res224 -->
- **Datum / Autor:** 2026-12-07 20:26 / Katharina  (Git -)
- **Hypothese / Warum:** Kolonien sind klein; bei 224 px ist eine Median-Kolonie nur ~9 px gross. Erwartung: spürbar schlechterer MAE als E00 – vor allem bei dichten Platten (>50 Kolonien), wo Kolonien verschmelzen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 224 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.65** · RMSE 3.86 · sMAPE 19.2 % · R² 0.960 · Bias -0.55 · 18.8 min auf cuda
- **Artefakte:** `experiments/runs/E02_res224/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Die Hypothese wird durch diesen einzelnen Lauf gestützt: Gegenüber E00 (384 px) steigt der Val-MAE von 1.4825 auf 1.6466 (+11.1 %), RMSE von 3.2899 auf 3.8649 und sMAPE von 14.193 auf 19.246 %. R² sinkt von 0.9709 auf 0.9599. Die gemessene Laufzeit sinkt von 23.3 auf 18.8 min (-19.3 %); Colab-Auslastung und Laufzeitumgebung können den Zeitvergleich beeinflussen. Kleinere Eingaben sparen hier Rechenzeit, kosten aber Genauigkeit. Der vermutete Mechanismus (weniger erkennbare Koloniedetails) ist damit noch nicht nachgewiesen. Ein Seed pro Konfiguration erlaubt keine Aussage zur statistischen Signifikanz.
- **Nächster Schritt:** 384 px vorläufig als Referenz beibehalten; Fehler nach Dichte vergleichen und Seed-Wiederholungen bzw. E02_res512 planen. Testset bleibt unberührt.

- **Import / Herkunft:** Am 2026-12-07 aus dem vollständigen Colab-Backup `E02_res224_20261207_202641_913318.zip` übernommen; vorheriges Teilbackup unverändert aufbewahrt. Codebasis laut COLAB_SOURCE.json: aad47c90fcebddfb4ec561176125d97d23ac92ce (exp/E02_res224). Checkpoint separat ausserhalb des Repositories gesichert.

- **Nachprüfung nach Dichte:** Dieselben 621 Val-Bild-IDs in beiden Läufen. MAE steigt bei 1–10 Kolonien von 0.448 auf 0.582 (n=272), bei 11–50 von 2.061 auf 2.112 (n=276), bei 51–100 von 4.016 auf 4.309 (n=41) und bei >100 von 21.699 auf 34.438 (n=3). Der stärkste absolute Anstieg liegt bei >100, ist wegen nur drei Bildern aber unsicher.

## Arbeitsstand 2026-12-08 – Auftrag und Bonus

Die Planungstabelle vom Oktober ist historisch. Aktueller Stand:
- E00_baseline und E02_res224 abgeschlossen; 512-px-Variante weiterhin offen.
- E08_small_cnn, E03_no_augment und E06_loss_mse als nächste Läufe vorgesehen; noch keine abgeschlossenen Resultate.
- GPU-freier E00/E02-Vergleich: `scripts/compare_resolution.py`, Bericht und Tabellen unter `experiments/comparisons/E00_vs_E02_res224/`.
- Testset und externe Makrai-Daten wurden dabei nicht ausgewertet.
- Bonus Grad-CAM ist vorbereitet, aber noch nicht erzeugt und interpretiert. Keine Bonus-Erfüllung allein durch vorhandenen Code.
- Separates Moodle-Dokument mit vorgegebener Notebook-Struktur fehlt weiterhin.
- Trainingslaufzeiten sind beobachtete Werte, keine kontrollierten Geschwindigkeitsmessungen.

- **Visuelle Nachprüfung (08.12.2026):** Fünf der sechs grössten E02-Fehler sind Mischkulturen. Bei 14665/15346 sind unterschiedlich grosse und kontrastarme Koloniestrukturen sichtbar; bei 15009 ist die Unterzählung bei beiden Auflösungen ähnlich stark. Auflösung allein erklärt folglich nicht alle Ausreisser. Beleuchtung und heterogene Koloniegrössen sind weitere Hypothesen. Diagramme und Fehlerbilder sind im Abgabe-Notebook eingebettet.

## E08 – abgebrochener Vorversuch
Teilversuch mit zehn Epochen aus Colab-Backup unter experiments/interrupted/ aufbewahrt; Ursache des Abbruchs nicht belegt. Kein abgeschlossener Vergleichslauf. Neuer Lauf separat von Epoche 1 gestartet.

## E08_small_cnn_katharina — Eigenes Modell: kleines VGG-artiges CNN (2.4 Mio. Parameter) von Grund auf
<!-- run:E08_small_cnn_katharina -->
- **Datum / Autor:** 2026-12-09 13:05 / Katharina  (Git -)
- **Hypothese / Warum:** Ein kleines CNN mit Global Average Pooling kann lokale Kolonie-Muster summieren. Erwartung: schlechter als das vortrainierte ResNet18, aber deutlich besser als der triviale Median-Schätzer; braucht mehr Epochen und Train-Statistik zur Normalisierung.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · small_cnn (pretrained=False, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 30 Epochen · Seed 42
- **Resultat (Val, beste Epoche 6/14):** MAE **3.30** · RMSE 6.43 · sMAPE 35.3 % · R² 0.889 · Bias -1.60 · 20.8 min auf cuda
- **Artefakte:** `experiments/runs/E08_small_cnn_katharina/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Das eigene CNN erreicht Val-MAE 3.3009 gegenüber 1.4825 bei ResNet18 (+122.7 %). RMSE 6.4279, sMAPE 35.256 %, R² 0.8889 und Bias -1.5999 zeigen stärkere Fehler und Unterzählung. Der aus den Trainingsdaten bestimmte konstante Median-Schätzer (Median 12) erreicht auf Val MAE 14.7536; das CNN ist besser als diese triviale Referenz. Beste Epoche 6; acht weitere Epochen ohne niedrigeren Val-MAE führten nach Epoche 14 zum vorgesehenen Early Stopping, nicht zu einem Abbruch. Die spätere Verbesserung des Val-Loss allein bestimmt den Checkpoint nicht, da Val-MAE die Auswahlmetrik ist. Architektur, Vortraining, Lernrate, Dropout, Normalisierung und Trainingsbudget unterscheiden sich; daher kein isolierter Nachweis eines Architektur- oder Vortrainingseffekts. Nur ein Seed pro Modell; Laufzeitwerte nicht kontrolliert.
- **Nächster Schritt:** E03 und E06 auf demselben Split durchführen; Baseline vorläufig beibehalten; Grad-CAM-Beispiele unten einordnen. Testset bleibt unberührt.


### E08 Bonus – Grad-CAM (09.12.2026)
- Sechs gespeicherte Original/Heatmap-Paare aus dem vollständigen Backup geprüft: drei grösste und drei kleinste Validierungsfehler, nicht repräsentativ für die gesamte Verteilung.
- 16129 und 13155: deutliche lokale Aktivierung nahe der einzelnen Kolonie; Vorhersage jeweils etwa 1. Das passt zur richtigen Vorhersage, beweist aber keine allgemeine Zählstrategie.
- 14816: starke Aktivierung im unteren Bereich nahe der kleinen Kolonie, zusätzliche Aktivierung am Rand. Richtige Zahl kann mit breiter/teilweise kontextbezogener Aktivierung einhergehen.
- 14665/15346: breite Aktivierungen im oberen und rechten Schalenbereich statt einzeln aufgelöster Kolonien. Starke Unterzählung (107 → 48.4 bzw. 104 → 46.1). Ein Teil der Aktivierungen liegt nahe am Rand; Kontextabhängigkeit ist eine Hypothese.
- 13358: auffällige grüne Beleuchtung und sehr starke Unterzählung (54 → 0.66); die Karte hebt dennoch mehrere Regionen hervor. Beleuchtung als möglicher Einfluss ist nicht kausal belegt.
- Grenzen: Grad-CAM des letzten Blocks ist räumlich grob (bei fünf Poolings und 384 px etwa 12×12), auf jedes Bild separat normiert und zeigt positive Beiträge zur transformierten Ausgabe. Farbintensitäten sind nicht zwischen Bildern absolut vergleichbar; blaue Regionen sind kein Beweis für irrelevante Pixel. Keine kausale Erklärung allein aus der Heatmap.
- Normalisierung für die Erklärung: gespeicherte Trainingsstatistik mean=[0.2565,0.227,0.149], std=[0.1328,0.1221,0.0952], keine Augmentation. Bonusartefakte unter `experiments/runs/E08_small_cnn_katharina/explainability/`.
- Herkunft: E08_small_cnn_bonus_20261209_131342_676124.zip; vollständiger Lauf und zehn Epochen des Vorversuchs separat aufbewahrt. Checkpoints ausserhalb des Git-Repositories gesichert.


### Korrektur Bonus-Normalisierung (09.12.2026)
Die oben beschriebenen Heatmaps sind VORLÄUFIG und kein gültiger Explainability-Nachweis: Der gespeicherte Config-Snapshot enthält bei diesem alten Lauf keine normalize_values. Die Colab-Vorlage fiel deshalb auf ImageNet-Werte zurück, obwohl E08 mit train_stats trainiert wurde. Titel/Vorhersagen stammen aus der gültigen Val-Tabelle, die Grad-CAM-Berechnung lief jedoch auf anders normalisierten Inputs. Aussagen über Modellfokus dürfen aus diesen alten Karten nicht übernommen werden. Artefakte zur Nachvollziehbarkeit erhalten; korrigierte Karten separat unter explainability_corrected erzeugen und zuerst die neu berechneten Vorhersagen gegen val_predictions.csv prüfen. Trainingskennzahlen unverändert gültig.


## Bonus abgeschlossen: korrigierte Grad-CAM-Auswertung E08_small_cnn_katharina (13.12.2026)

Die sechs Karten in explainability_corrected_20261213_142019_756150 ersetzen die vorherigen, falsch normalisierten Bonuskarten als Interpretationsgrundlage. Die alten Dateien bleiben ausschliesslich zur Nachvollziehbarkeit erhalten.

Methode und Prüfung:
- Modell: E08 SmallCNN, bestes Checkpoint (Epoche 6); keine erneute Modelloptimierung.
- Input 384 px, ohne Augmentation, Trainingsnormalisierung mean=[0.2565,0.227,0.149], std=[0.1328,0.1221,0.0952]. normalization.json stimmt exakt mit summary.json überein.
- Letzter Feature-Block, Gradienten der log1p-Ausgabe, kanalweise gemittelt, ReLU und bilineare Hochskalierung. Korrekturzelle prüft vor jeder Karte die neu berechnete Koloniezahl gegen die gespeicherte Validierungsvorhersage (Toleranz 0.05). Laut übergebener Colab-Abschlussmeldung lief diese Zelle bis zur ZIP-Sicherung durch; hier lokal wurden Bilder und Metadaten geprüft, nicht das Modell erneut ausgeführt.
- Auswahl: deterministisch drei grösste und drei kleinste Fehler der gespeicherten Validierungsvorhersagen. Keine Testbilder, kein repräsentativer Querschnitt.

Beobachtungen:
1. 16129 und 13155: starke lokale Aktivierung nahe der einzelnen Kolonie, Vorhersage jeweils etwa 1. Dies passt zur korrekten Vorhersage; Rand und Aufdruck sind überwiegend schwächer hervorgehoben.
2. 14816: stärkste Aktivierung nahe der kleinen Kolonie im unteren Bildteil. Die Karte ist wesentlich gröber als die Kolonie selbst.
3. 14665 und 15346: breite Aktivierungen im oberen und rechten Bereich der Schale, teilweise nahe dem Rand; keine getrennte Abbildung aller Kolonien. Gleichzeitig starke Unterzählung (107 → 48.4; 104 → 46.1). Die Karten sind vereinbar mit einer groben, unvollständigen Erfassung dichter Mischkulturen, beweisen den Fehlermechanismus aber nicht.
4. 13358: wahre Zahl 54, Vorhersage etwa 0.66. Die korrigierte Karte hebt vor allem Umgebung und Rand hervor, während der kolonienreiche Innenbereich überwiegend blau bleibt. Dies legt als Hypothese eine unerwünschte Empfindlichkeit gegenüber Beleuchtung oder Kontext nahe. Farbe, Spezies und Morphologie sind in diesem Einzelbeispiel nicht getrennt kontrolliert.

Grenzen und Folgerung:
- Grad-CAM ist eine lokale Empfindlichkeitsvisualisierung, kein kausaler Beweis und keine Zähldichtekarte. Blau bedeutet nicht automatisch irrelevant; die ReLU blendet negative Beiträge aus.
- Räumliche Basis etwa 12×12 bei fünf Pooling-Stufen; hochskalierte Farben suggerieren keine Pixelgenauigkeit. Jede Karte ist separat normiert, daher keine absoluten Farbvergleiche zwischen Bildern.
- Nur sechs gezielt ausgewählte Bilder und ein trainierter Seed. Keine allgemeine Robustheitsaussage.
- Konsequenz: ResNet18 bleibt aufgrund der Validierungsmetriken die bessere Referenz. Beleuchtungsrobustheit und Kontextabhängigkeit könnten mit kontrollierter Farbstörung/Occlusion auf Validierungsdaten untersucht werden. Keine Anpassung anhand des Testsets.

Herkunft: E08_small_cnn_bonus_corrected_20261213_142019_756150.zip. Bonuskarten erzeugt, visuell geprüft und mit dieser begrenzten Interpretation dokumentiert. Andere offene Projektaufgaben bleiben davon unberührt.

## Hypothesen aus der Laborpraxis — Defekte/Kontamination und Randkolonien (Val), 15.12.2026
<!-- analyse:laborpraxis -->
- **Warum:** Jeremy hat früher als Biologielaborant Kolonien von Hand gezählt (`docs/08_laborpraxis.md`). Zwei seiner typischen Fehlerquellen lassen sich mit den AGAR-Annotationen prüfen: Eine Luftblase oder Kontamination wird als Kolonie gezählt; Kolonien am Rand sind schwieriger.
- **Hypothesen:** (1) Platten mit Defekt- oder Kontaminationsboxen (zählen laut AGAR nicht als Kolonie) werden zu hoch gezählt. (2) Platten mit vielen Kolonien am Rand haben einen grösseren relativen Fehler.
- **Ausführung:** Nur Val (lower-res, n = 621), gespeicherte Vorhersagen von `E00_baseline_cscs` und `E16_density_r50`, kein Training, kein Test. (1) Mann-Whitney-Test des Fehlers mit Vorzeichen, Platten mit/ohne solche Boxen, getrennt nach Dichte. (2) Anteil der Kolonien in den äusseren 15 % des Agar-Radius (Radius = 99.5 %-Quantil des Abstands Koloniemitte–Bildmitte über alle lower-res-Kolonien; Schalen liegen zentriert), Vergleich ≥ 25 % gegen < 25 % und Spearman. Code im Notebook Teil 11; Beispielbilder mit `scripts/defect_examples.py` → `experiments/fehleranalyse/defekte_kontamination/`.
- **Resultat:**
  - (1) 1–10 Kolonien, 11 Platten mit Defekt/Kontamination gegenüber 261 ohne: Bias Baseline +1.40 gegenüber −0.22, finales Modell +2.18 gegenüber +0.01 (beide p < 0.001). 11–50 Kolonien (7 gegenüber 269): −0.47 gegenüber −0.87 (p = 0.02) bzw. −1.46 gegenüber −0.28 (p = 0.20).
  - (2) 1–10 Kolonien: Baseline relativer Fehler 17.3 % (92 Platten mit ≥ 25 % Randkolonien) gegenüber 14.7 % (180), ρ = 0.21, p = 0.001; finales Modell 15.2 % gegenüber 17.4 %, ρ = −0.03. 11–50: Baseline ρ = 0.09 (p = 0.16), finales Modell ρ = −0.04.
- **Interpretation:**
  - (1) bestätigt: Beide Modelle machen den menschlichen Fehler, das finale (lokal zählende) Modell sogar stärker. Kritisch, weil dünne Platten im Labor die stark verdünnten sind (Fehler × Verdünnungsfaktor). Vermutlich zu wenige solche Beispiele im Training.
  - (2) nur schwach und nur für die Baseline auf dünnen Platten; die Dichtekarte zeigt keinen Randeffekt.
  - Expertensicht auf die grössten Fehlerfälle 15009/15844: Auch ein Laborant kann am Foto nicht sicher sagen, ob die gelappten *S.-aureus*-Flecken eine oder mehrere Kolonien sind; die drei grossen *E.-coli*-Kolonien würde er gleich zählen. Das Label folgt dem AGAR-Protokoll (jeder Lappen einzeln).
- **Grenzen:** Wenige betroffene Platten (11), mehrere Vergleiche auf denselben Val-Daten, Randgrenze geschätzt. Explorativ, keine Modelländerung.

## Nachtrag 15.12.2026 — Makrai: Ist eine Platte auf weissem Hintergrund schwerer zu zählen?
<!-- nachtrag:makrai-hintergrund -->
- **Anlass:** Einwand aus der Laborpraxis (Jeremy): Im Labor wählt man den Hintergrund nur, weil man auf einem besser sieht – unzählbar wird eine Platte dadurch nicht, ein Modell sollte beides können. Zu prüfen war, ob die weissen Makrai-Fotos wirklich schwerer zu zählen sind.
- **Prüfung:** Annotation derselben Platte auf beiden Hintergründen (146 Paare, `external_makrai_predictions.csv`) und Sichtprüfung zweier Paare, bei denen das Modell auf Weiss fast null vorhersagt (sp18_p03: wahr 25 auf beiden Fotos, Modell 28.4 auf Schwarz, 0.5 auf Weiss; sp08_p01: wahr 12, Modell 10.8 bzw. 0.4).
- **Resultat:** Weiss minus Schwarz: Median 0 Kolonien, mittlere absolute Abweichung 4.9, relativ im Median 0.7 %, kein systematischer Unterschied (Wilcoxon p = 0.08). Die Kolonien sind auf beiden Fotos sichtbar. Laut Makrai et al. (Tabelle 1) sind die meisten Platten Blutagar (rot); die weissen Fotos sind zudem dunkler (Median-RGB der Plattenmitte 105/26/18 gegenüber 146/55/47 auf Schwarz).
- **Interpretation:** Für Menschen sind die Platten auf Weiss genauso zählbar. Das Versagen ist eine Grenze des Modells (Domänenwechsel: Hintergrund, Nährboden, Belichtung), nicht der Bilder. Die frühere Formulierung im Notebook, die den Hintergrundwechsel im Labor als Erklärung nahm, ist korrigiert.
- **Hinweis Lizenz:** Makrai-Bilder werden nicht ins Repo übernommen (Lizenz der figshare-Daten nicht geprüft); nur Zahlen und Vorhersagen.

## E00_baseline_mps — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_mps -->
- **Datum / Autor:** 2026-12-15 23:08 / Jeremy  (Git f8e0075)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.49** · RMSE 3.54 · sMAPE 11.9 % · R² 0.966 · Bias -0.61 · 18.2 min auf mps
- **Artefakte:** `experiments/runs/E00_baseline_mps/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Geräte-Referenz für E17 auf Jeremys MacBook (Apple-GPU, fp32, ein Seed). Val-MAE 1.49 liegt auf dem Niveau der Baseline auf Clariden (1.50) und Colab (1.48); beste Epoche 20/20 – wie bei den anderen Baseline-Läufen noch nicht ganz ausgelernt. Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner; dient nur als Referenz für E17_bs16_mps und E17_bs64_mps.

## E17_bs16_mps — Faktor Batchgrösse: 16 statt 32
<!-- run:E17_bs16_mps -->
- **Datum / Autor:** 2026-12-15 23:25 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Kleinere Batches = doppelt so viele, verrauschtere Gradientenschritte pro Epoche (implizite Regularisierung). Erwartung: Val-MAE gleich oder leicht besser (innerhalb ±0.1 der Seed-Streuung), unruhigere Lernkurve, längere Laufzeit.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 16 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.54** · RMSE 3.52 · sMAPE 18.3 % · R² 0.967 · Bias -1.03 · 16.8 min auf mps
- **Artefakte:** `experiments/runs/E17_bs16_mps/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Gegenüber der Referenz auf demselben Gerät (E00_baseline_mps, 1.49) +0.05 – im Rauschen (95 %-KI −0.11 bis +0.18). Val-Kurve unruhiger, Laufzeit nicht länger (50 statt 54 s pro Epoche). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner; Batch 32 bleibt.

## E17_bs64_mps — Faktor Batchgrösse: 64 statt 32
<!-- run:E17_bs64_mps -->
- **Datum / Autor:** 2026-12-15 23:44 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Grössere Batches = halb so viele Optimierungsschritte in 20 Epochen bei gleicher Lernrate. Erwartung: glattere Lernkurve, aber Val-MAE leicht schlechter (Netz nach 20 Epochen weniger weit trainiert, ähnlich E09_lr_1e-4).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 64 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 17/20):** MAE **1.47** · RMSE 3.19 · sMAPE 20.7 % · R² 0.973 · Bias -0.21 · 18.6 min auf mps
- **Artefakte:** `experiments/runs/E17_bs64_mps/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Gegenüber E00_baseline_mps −0.03 – im Rauschen (95 %-KI −0.14 bis +0.07). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner; Batch 32 bleibt.

## E00_baseline_studio — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_studio -->
- **Datum / Autor:** 2026-12-15 23:27 / Jeremy  (Git 4220eee)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.45** · RMSE 3.33 · sMAPE 13.9 % · R² 0.970 · Bias -0.42 · 6.3 min auf mps
- **Artefakte:** `experiments/runs/E00_baseline_studio/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Geräte-Referenz für E17 auf dem Mac Studio, Seed 42. Die drei Seeds liegen bei 1.45 / 1.54 / 1.51 (Mittel 1.50, SD 0.05): gleiches Niveau wie auf Clariden (Mittel 1.50), aber zehnmal mehr Streuung als dort (SD 0.005). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner; Referenz für E17_bs16_studio und E17_bs64_studio.

## E00_baseline_studio_s7 — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_studio_s7 -->
- **Datum / Autor:** 2026-12-15 23:32 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 19/20):** MAE **1.54** · RMSE 3.30 · sMAPE 14.7 % · R² 0.971 · Bias -0.76 · 5.7 min auf mps
- **Artefakte:** `experiments/runs/E00_baseline_studio_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Geräte-Referenz Mac Studio, Seed 7 (1.54). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner.

## E00_baseline_studio_s123 — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_studio_s123 -->
- **Datum / Autor:** 2026-12-15 23:40 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 17/20):** MAE **1.51** · RMSE 3.36 · sMAPE 12.4 % · R² 0.970 · Bias -0.26 · 6.1 min auf mps
- **Artefakte:** `experiments/runs/E00_baseline_studio_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Geräte-Referenz Mac Studio, Seed 123 (1.51). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner.

## E17_bs64_studio — Faktor Batchgrösse: 64 statt 32
<!-- run:E17_bs64_studio -->
- **Datum / Autor:** 2026-12-15 23:27 / Jeremy  (Git 4220eee)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Grössere Batches = halb so viele Optimierungsschritte in 20 Epochen bei gleicher Lernrate. Erwartung: glattere Lernkurve, aber Val-MAE leicht schlechter (Netz nach 20 Epochen weniger weit trainiert, ähnlich E09_lr_1e-4).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 64 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 17/20):** MAE **1.49** · RMSE 3.20 · sMAPE 21.1 % · R² 0.973 · Bias -0.27 · 6.0 min auf mps
- **Artefakte:** `experiments/runs/E17_bs64_studio/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed 42: 1.49 gegenüber 1.45 mit Batch 32 (+0.04). Über drei Seeds gemittelt +0.03 (95 %-KI −0.03 bis +0.08). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner; Batch 32 bleibt.

## E17_bs64_studio_s7 — Faktor Batchgrösse: 64 statt 32
<!-- run:E17_bs64_studio_s7 -->
- **Datum / Autor:** 2026-12-15 23:33 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Grössere Batches = halb so viele Optimierungsschritte in 20 Epochen bei gleicher Lernrate. Erwartung: glattere Lernkurve, aber Val-MAE leicht schlechter (Netz nach 20 Epochen weniger weit trainiert, ähnlich E09_lr_1e-4).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 64 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 19/20):** MAE **1.48** · RMSE 3.12 · sMAPE 17.8 % · R² 0.974 · Bias -0.46 · 5.3 min auf mps
- **Artefakte:** `experiments/runs/E17_bs64_studio_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed 7: 1.48 gegenüber 1.54 mit Batch 32 (−0.06). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner.

## E17_bs64_studio_s123 — Faktor Batchgrösse: 64 statt 32
<!-- run:E17_bs64_studio_s123 -->
- **Datum / Autor:** 2026-12-15 23:40 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Grössere Batches = halb so viele Optimierungsschritte in 20 Epochen bei gleicher Lernrate. Erwartung: glattere Lernkurve, aber Val-MAE leicht schlechter (Netz nach 20 Epochen weniger weit trainiert, ähnlich E09_lr_1e-4).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 64 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.62** · RMSE 3.71 · sMAPE 13.8 % · R² 0.963 · Bias -0.91 · 5.5 min auf mps
- **Artefakte:** `experiments/runs/E17_bs64_studio_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed 123: 1.62 gegenüber 1.51 mit Batch 32 (+0.11). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner.

## E17_bs16_studio — Faktor Batchgrösse: 16 statt 32
<!-- run:E17_bs16_studio -->
- **Datum / Autor:** 2026-12-15 23:28 / Jeremy  (Git 4220eee)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Kleinere Batches = doppelt so viele, verrauschtere Gradientenschritte pro Epoche (implizite Regularisierung). Erwartung: Val-MAE gleich oder leicht besser (innerhalb ±0.1 der Seed-Streuung), unruhigere Lernkurve, längere Laufzeit.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 16 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 15/20):** MAE **1.58** · RMSE 3.91 · sMAPE 14.5 % · R² 0.959 · Bias -0.51 · 7.5 min auf mps
- **Artefakte:** `experiments/runs/E17_bs16_studio/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed 42: 1.58 gegenüber 1.45 mit Batch 32 (+0.13). Über drei Seeds gemittelt nur +0.04 (95 %-KI −0.03 bis +0.11) – dieser Seed ist der Ausreisser. Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner; Batch 32 bleibt.

## E17_bs16_studio_s7 — Faktor Batchgrösse: 16 statt 32
<!-- run:E17_bs16_studio_s7 -->
- **Datum / Autor:** 2026-12-15 23:36 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Kleinere Batches = doppelt so viele, verrauschtere Gradientenschritte pro Epoche (implizite Regularisierung). Erwartung: Val-MAE gleich oder leicht besser (innerhalb ±0.1 der Seed-Streuung), unruhigere Lernkurve, längere Laufzeit.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 16 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 19/20):** MAE **1.53** · RMSE 3.33 · sMAPE 19.2 % · R² 0.970 · Bias -0.97 · 6.9 min auf mps
- **Artefakte:** `experiments/runs/E17_bs16_studio_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed 7: 1.53 gegenüber 1.54 mit Batch 32 (−0.01). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner.

## E17_bs16_studio_s123 — Faktor Batchgrösse: 16 statt 32
<!-- run:E17_bs16_studio_s123 -->
- **Datum / Autor:** 2026-12-15 23:42 / Jeremy  (Git 4220eee+dirty)
- **Hypothese / Warum:** Die Batchgrösse ist ein klassischer Trainings-Hyperparameter. Nur die Batchgrösse ändert sich (lr bleibt 3e-4, keine Skalierung), damit es ein Ein-Faktor-Vergleich gegen E00_baseline_cscs ist. Kleinere Batches = doppelt so viele, verrauschtere Gradientenschritte pro Epoche (implizite Regularisierung). Erwartung: Val-MAE gleich oder leicht besser (innerhalb ±0.1 der Seed-Streuung), unruhigere Lernkurve, längere Laufzeit.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 16 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.49** · RMSE 3.49 · sMAPE 13.6 % · R² 0.967 · Bias -0.76 · 4.7 min auf mps
- **Artefakte:** `experiments/runs/E17_bs16_studio_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed 123: 1.49 gegenüber 1.51 mit Batch 32 (−0.01). Auswertung im Eintrag «E17 Batchgrösse – Auswertung» weiter unten.
- **Nächster Schritt:** Keiner.

## Gemeinsamer Abgabestand – 15.12.2026
Josips neue redaktionelle Änderungen von feat/abgabe-fazit (4e6e22f) mit Katharinas Prüfstand zusammengeführt. Alle Gruppenresultate und beide unabhängigen Zusatzläufe bleiben erhalten. Ein Hauptteil und Anhänge A–D; keine neue Modellwahl und kein erneuter finaler Test. Vergleich und Datenerhalt unter docs/VERGLEICH_ABGABE_BRANCHES_20261215.txt dokumentiert.

---

## E17 Batchgrösse – Auswertung (Val), 16.12.2026
<!-- auswertung:E17 -->
- **Frage:** Ändert die Batchgrösse (16 / 32 / 64) bei gleicher Lernrate (3e-4) den Val-MAE? Hypothesen siehe Configs E17_bs16 und E17_bs64.
- **Ausführung:** Mac Studio (Apple M5 Ultra, mps, fp32) über den GitHub-Runner, je drei Seeds (42, 7, 123) mit `scripts/mac/seeds.sh`, drei Aufträge parallel (je ~5–8 min pro Lauf); zusätzlich Jeremys MacBook (M3 Pro, mps) mit je einem Seed (`scripts/mac/run_batch_mps.sh`, nacheinander, ~17–19 min pro Lauf). Jedes Gerät mit eigener Referenz Batch 32. Vergleich nur innerhalb eines Geräts auf denselben 621 Val-Bildern; Intervall aus einem Bootstrap über die 607 Petrischalen mit dem über die Seeds gemittelten Fehler pro Bild (5'000 Ziehungen). Code im Notebook Teil 10.
- **Resultat:**

| Gerät | Batch 16 | Batch 32 (Referenz) | Batch 64 |
|---|---|---|---|
| Mac Studio, Mittel ± SD über 3 Seeds | 1.537 ± 0.046 | 1.500 ± 0.047 | 1.529 ± 0.077 |
| Δ zu Batch 32 [95 %-KI] | +0.04 [−0.03, +0.11] | – | +0.03 [−0.03, +0.08] |
| MacBook, 1 Seed | 1.539 | 1.493 | 1.468 |
| Δ zu Batch 32 [95 %-KI] | +0.05 [−0.11, +0.18] | – | −0.03 [−0.14, +0.07] |

  Zum Vergleich Batch 32 auf Clariden: 1.504 ± 0.005 (E00_baseline_cscs, _s7, _s123). Trainings-Loss in Epoche 20 (Studio): 0.115 / 0.131 / 0.143. Mittlere Val-MAE-Sprünge ab Epoche 10: 0.33 / 0.22 / 0.20. MacBook pro Epoche: 50 / 54 / 56 s.
- **Interpretation:**
  - Kein messbarer Effekt der Batchgrösse im Bereich 16–64 bei fester Lernrate: Alle Intervalle schliessen 0 ein, die Unterschiede sind kleiner als die Seed-Streuung.
  - Hypothese Batch 16 «gleich oder leicht besser»: gleich. Unruhigere Lernkurve bestätigt; tieferer Trainings-Loss ohne Val-Gewinn; «längere Laufzeit» auf der Apple-GPU nicht beobachtet.
  - Hypothese Batch 64 «leicht schlechter, weil weniger Schritte»: nicht bestätigt; 48 Schritte pro Epoche reichen bei dieser Lernrate.
  - Gerät: Mittelwerte gleich (Clariden 1.50, Mac Studio 1.50, MacBook 1.49), aber auf dem Mac zehnmal grössere Seed-Streuung. Ursache nicht untersucht (Mixed Precision auf CUDA gegenüber fp32, nicht deterministische GPU-Operationen) – darum nur gleiche Geräte vergleichen.
- **Grenzen:** Lernrate nicht mit der Batchgrösse skaliert (lineare Skalierung nicht geprüft); MacBook nur ein Seed; die Studio-Laufzeiten sind wegen paralleler Läufe nicht vergleichbar.
- **Entscheid:** Batch 32 bleibt. Keine neue Modellwahl, kein Testset.

## Integrationsnachtrag 16.12.2026
<!-- nachtrag:integration-16-12 -->
- **Neu zusammengeführt:** `feat/abgabe-fazit` 5a43397 (Josip, 15.12. 21:20: Grad-CAM-Abbildung im Repo, `find_checkpoint`, Ersatzanzeige ohne Checkpoints) und `feat/abgabe-audit` 6af583d (Katharina, 15.12. 21:42: vorsichtigere Formulierungen, Grad-CAM-Diagnose, Vergleichsdokument). Notebook-Konflikte zentral gelöst; Katharinas Gliederung in Anhänge A–D ist im integrierten Notebook bereits in die Teile 9, 10, 11 und 13 eingeordnet (Inhalt erhalten, siehe ihr Eintrag «Gemeinsamer Abgabestand» oben).
- **Union-Merge des Journals:** Beim Zusammenführen der Studio- und MacBook-Läufe gingen in drei automatischen Einträgen die Platzhalterzeilen und Leerzeilen verloren (E17_bs64_mps, E00_baseline_studio_s123, E17_bs64_studio_s123); ergänzt beim Ausfüllen der Interpretationen. Keine Resultatzeile betroffen (`results.csv` vollständig, 49 Läufe).
- **Git-Stand der Läufe:** «4220eee+dirty» bei allen Läufen nach dem ersten eines Auftrags heisst nur, dass der vorherige Lauf `results.csv` und das Journal schon ergänzt hatte; der Code war unverändert (4220eee).

## Nachtrag 16.12.2026 — Frist verschoben, Makrai für das Dichtekarten-Modell vorbereitet
<!-- nachtrag:frist-16-12 -->
- **Frist:** Der Dozent hat die Abgabe auf Mittwoch, 23.12.2026, 12:00 verschoben (vorher 18.12.). Plan: Review bis Fr 18.12., Notebook-Neulauf auf Clariden Mo 21.12., Abgabe Di 22.12.
- **Code:** `cfu.evaluate.true_counts` – beim Dichtekarten-Ziel kommt die wahre Zahl aus der Tabelle (`n_colonies`). Grund: Die Zielkarte entsteht aus den AGAR-Boxen; für Makrai gibt es keine, ihre Summe wäre 0 gewesen. Für AGAR ändert sich nichts (die Kartensumme ist dort per Konstruktion gleich `n_colonies`). Test in `tests/test_density.py`.
- **Geplant (nur Auswertung, kein Training):** Makrai auch mit dem finalen Modell `E16_density_r50` und dem gemischt trainierten `E11_lowres_dark` (Checkpoints auf Clariden). Frage: Überträgt sich das lokal zählende bzw. auf zwei Kameras trainierte Modell besser auf Handyfotos als die Baseline?

## Plan 16.12.2026 — Finales Modell auf dem Mac Studio neu trainiert, Makrai mit dem finalen Modelltyp
<!-- plan:makrai-studio -->
- **Warum:** Der externe Test lief bisher nur mit der Baseline. Die Checkpoints des finalen Modells E16 liegen auf Clariden; damit niemand zusätzlich etwas tun muss, trainiert der Mac Studio den finalen Modelltyp einmal neu (`E16_density_r50_studio`, Seed 42, gleiche Config) und wertet Makrai mit diesem Modell und den drei Studio-Baselines aus – alles vom selben Gerät (`scripts/mac/makrai_studio.sh`).
- **Hypothesen:** (1) Replikation: Auch auf dem Studio liegt die Dichtekarte auf Val deutlich unter der Studio-Baseline (Clariden: 1.02 gegenüber 1.50). (2) Makrai: Das lokal zählende Modell überträgt sich etwas besser (wie im Cross-Domain-Test, E16 auf dark 23.1 statt 27.9), der Hintergrund-Effekt bleibt aber, weil auch E16 nur AGAR-Aufnahmen gesehen hat.
- **Regeln:** Kein AGAR-Testset, keine neue Modellwahl; das finale Modell bleibt `E16_density_r50` (Clariden). E11 wird nicht ausgewertet (dark-Bilder fehlen auf dem Studio).
- **Daten-Aufbereitung Makrai:** `scripts/prepare_makrai.py` (Oktober, bisher nur lokal) ist jetzt im Repo.
- **Resultat (Nachtrag 16.12.2026):** Hypothese (1) bestätigt, Hypothese (2) verworfen – siehe Einträge `E16_density_r50_studio` und «Externer Test — Makrai mit E16 (Studio)» unten.

## E16_density_r50_studio — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
<!-- run:E16_density_r50_studio -->
- **Datum / Autor:** 2026-12-16 12:21 / Jeremy  (Git 6acfd44)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **0.99** · RMSE 2.75 · sMAPE 15.1 % · R² 0.980 · Bias -0.21 · 7.3 min auf mps
- **Artefakte:** `experiments/runs/E16_density_r50_studio/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Replikation des finalen Modells auf einem anderen Gerät (Mac Studio, mps), gleiche Config und gleicher Seed wie `E16_density_r50` (Clariden). Hypothese aus dem Plan-Eintrag oben bestätigt: Val-MAE 0.99 gegenüber 1.02 auf Clariden (gepaart −0.03, 95 %-KI −0.08 bis +0.02, Bootstrap über 607 Schalen; Vorhersagen korrelieren mit r = 0.9995) und klar unter der Baseline vom selben Gerät (`E00_baseline_studio`, 3 Seeds 1.45/1.54/1.51; gepaart −0.51 [−0.63, −0.40]). Lernkurve wie auf Clariden: beste Epoche ist die letzte (20/20), Val-MAE schwankt bis Epoche 18 (1.08–1.27) und fällt erst in den letzten Epochen auf 0.99 – mehr Epochen könnten helfen, wie schon bei E16 vermerkt. Fehler pro Dichteklasse fast gleich wie auf Clariden (1–10: 0.41 statt 0.43; 11–50: 1.33 statt 1.36; 51–100: 1.75 statt 1.89; >100 nur 3 Platten, 20.6 statt 18.5). 21.5 s pro Epoche (Clariden 4.8 s). Die Modellwahl hängt also nicht an der Hardware. Kein Test, keine neue Modellwahl.
- **Nächster Schritt:** Makrai mit diesem Modell und den drei Studio-Baselines auswerten (Eintrag «Externer Test — Makrai mit E16 (Studio)» unten).

## Externer Test — Makrai mit E16 (Studio) und drei Baseline-Seeds, 16.12.2026
<!-- external:makrai:studio -->
- **Ausführung:** Mac Studio über GitHub Actions (`bash scripts/mac/makrai_studio.sh`, Lauf 6, Runner macstudio-4): `E16_density_r50_studio` trainiert, dann `python -m cfu.evaluate --run <RUN> --external makrai` für `E16_density_r50_studio` und `E00_baseline_studio` (Seeds 42/7/123). Code-Stand `6acfd44`; der Zusatz «+dirty» in den Metrik-Dateien heisst nur, dass das Training davor `results.csv` und dieses Journal verändert hatte, der Code war unverändert. Dieselben 369 Bilder wie im Eintrag vom 15.12., ohne Training und ohne Anpassung. Kein AGAR-Testset, keine neue Modellwahl. Auswertung im Notebook (Teil 12, Nachtrag) mit Bootstrap über Platten-Gruppen (138) bzw. Platten-Paare (146).
- **Neu im Repo:** `scripts/makrai_colony_size.py` → `experiments/fehleranalyse/makrai_koloniegroesse.csv` (Anzahl Boxen und mediane Boxbreite pro Bild aus den Makrai-Annotationen; nur Zahlen, keine Bilder).
- **Resultat:**
  - Makrai sMAPE: E16 **57.0 %**, Baseline Studio 45.3 / 40.9 / 48.0 % (Seeds 42/7/123), Baseline Colab (15.12.) 54.5 %. MAE 82.9 gegenüber 70.4 / 61.8 / 75.8 bzw. 77.8. Gepaart E16 minus Studio-Baseline (Fehler über die 3 Seeds gemittelt): **+12.3 Prozentpunkte [+6.4, +19.0]**.
  - Nach Zahlbereich (Δ sMAPE E16 − Baseline): 1–10 Kolonien +47.1 [+25.2, +70.1]; 11–50 +1.3 [−3.2, +5.5]; 51–100 +1.2 [−6.9, +8.6]; 101–225 −1.3 [−9.4, +10.8]; >225 +29.0 [+20.9, +35.6]. Median vorhergesagt/wahr E16 0.60 / 0.80 / 0.77 / 0.75 / 0.33, Baseline 1.03 / 0.92 / 0.84 / 1.01 / 0.52. E16 sagt auf 14 Bildern unter 0.5 Kolonien voraus, 10 davon mit 2–10 Kolonien (Baseline-Läufe: 0–7 Bilder, davon höchstens 2 dünne Platten).
  - Hintergrund gepaart (146 Platten, Weiss minus Schwarz): E16 +22.9 [+15.8, +30.0]; Baselines +33.6 / +20.1 / +27.4 (Studio) und +39.4 (Colab). E16 auf Schwarz 47.3 %, Baselines 31.2–37.8 %.
  - Koloniegrösse (Pixel bei 384 px, Median Makrai 10.5, AGAR-Val 19.9): Im Zahlbereich ≤ 225 unterzählt E16 auf Makrai in allen Grössenklassen ähnlich (Median 0.70 / 0.73 / 0.83 / 0.83 für < 8 / 8–12 / 12–20 / ≥ 20 px; Baseline 0.88–0.99). Auf AGAR-Val zählt E16 alle Klassen richtig (0.99–1.02, auch < 8 px mit 187 Platten).
  - Spezies (≤ 225, bekannte Spezies 42 Bilder): bekannte minus neue −11.0 / −8.7 / −8.6 Prozentpunkte (Studio-Seeds), −0.2 (Colab), −1.1 (E16); alle KIs schliessen 0 ein (Breite etwa ±20). *S. aureus* (28 Bilder) mit den Studio-Seeds 12.8–21.8 % (AGAR-Val 14.4 %), *P. aeruginosa* (9 Bilder) in allen Läufen 51.5–108.9 %.
  - Seeds: Dieselbe Baseline-Konfiguration liegt auf AGAR-Val bei MAE 1.45–1.54 (sMAPE 12.4–14.7 %), auf Makrai bei sMAPE 40.9–54.5 %.
- **Interpretation:**
  - Hypothese (1) Replikation **bestätigt** (Eintrag oben). Hypothese (2) «E16 überträgt sich etwas besser» **verworfen**: E16 liegt hinter allen vier Baseline-Läufen. Zwischen den AGAR-Kameras war es umgekehrt (E16 auf dark 23.1 statt 27.9); ein Vorteil in einer fremden Domäne gilt also nicht für jede andere.
  - Der Unterschied entsteht an den Rändern des Zahlbereichs: dünne Platten (E16 meldet teils null) und sehr dichte Platten (E16 zählt ein Drittel). Dazwischen gleich grosse Fehler, aber E16 zählt durchgehend etwa ein Viertel zu wenig.
  - Aus Laborsicht ist das Versagen auf dünnen Platten der heikelste Fehler (`docs/08_laborpraxis.md`: Fehler × Verdünnungsfaktor, wenige Kolonien am kritischsten). Ein Zähler, der dort null meldet, macht aus einer positiven Probe eine negative.
  - Der Hintergrund-Effekt bestätigt sich in allen fünf Läufen – der robusteste Befund des externen Tests.
  - Die Koloniegrösse erklärt das Unterzählen von E16 nicht: auf AGAR-Val zählt E16 auch kleine Kolonien richtig, auf Makrai unterzählt es grosse wie kleine. Es fehlt das bekannte Aussehen (Blutagar, Handykamera, Beleuchtung). Ungeprüfte Vermutung: Der lineare Ausgang der Karte lässt negative Werte zu, die auf fremdem Hintergrund die Summe drücken könnten.
  - Ausserhalb der Trainingsdomäne werden kleine Trainingsunterschiede gross (Seed-Spannweite 14 Prozentpunkte auf Makrai gegenüber 2 auf AGAR-Val). Einzelne externe Läufe sind darum unsicher; E16 hat nur einen Seed, liegt aber hinter allen vier Baseline-Läufen.
  - Spezies: Der Befund vom 15.12. («bekannte gleich schlecht wie neue») gilt nur für den Colab-Lauf. Haltbar ist: Die Spezies ist nicht der Hauptgrund; ein kleinerer Spezies-Effekt ist mit 42 Bildern nicht ausgeschlossen.
  - Folgerung: E16 bleibt das finale Modell für AGAR lower-res (Testset). Für ein anderes Labor ist keines der Modelle brauchbar, die Dichtekarte ist sogar empfindlicher. Es braucht Trainingsbilder aus der Zielsituation (beide Hintergründe, andere Nährböden) und eine Kontrolle am Bild.
- **Grenzen:** E16 nur ein Seed; E11 (beide AGAR-Kameras) nicht ausgewertet, die dark-Bilder fehlen auf dem Studio; Vergleich nur innerhalb desselben Geräts. Makrai wurde nach einem anderen Protokoll annotiert.
- **Nächster Schritt (optional):** Die Dichtekarten von E16 auf einigen Makrai-Platten ansehen (dünn, weiss, sehr dicht): Fehlen die Flecken, oder drücken negative Werte die Summe?

## Nachtrag 21.12.2026 — Entwurfsvermerke entfernt
<!-- nachtrag:vermerke-21-12 -->
- Die Vermerke «Entwurf Claude … zu prüfen» wurden auf Wunsch von Josip aus dem Journal und aus dem Notebook-Fazit entfernt. Inhalt und Zahlen der Einträge sind unverändert.
- Herkunft: Die so markierten Interpretationen wurden mit Claude (KI) entworfen.

## E18_ecoli_rein_studio — Idee aus der Laborpraxis: nur E.-coli-Reinkulturen im Training – zählt das Modell dann nur E. coli?
<!-- run:E18_ecoli_rein_studio -->
- **Datum / Autor:** 2026-12-22 12:21 / Jeremy  (Git db66565)
- **Hypothese / Warum:** Idee aus der Laborpraxis (Jeremy, 22.12.2026): Ein Modell nur auf Platten mit einer Spezies trainieren (hier E. coli, dazu leere Platten wie in der Baseline) und prüfen, ob es auf Mischplatten mit E. coli nur die E.-coli-Kolonien zählt. Erwartung: Das Modell lernt «Kolonie», nicht «E. coli». Auf E.-coli-Reinkulturen zählt es etwa so gut wie die Baseline; auf Reinkulturen anderer Spezies zählt es deren Kolonien zu einem grossen Teil mit, auf Mischplatten liegt es zwischen der E.-coli-Zahl und der Gesamtzahl. Ausgewertet zusätzlich auf allen Val-Platten (cfu.evaluate --all-species), kein Testset.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 6/12):** MAE **1.35** · RMSE 2.41 · sMAPE 34.5 % · R² 0.986 · Bias -0.05 · 0.6 min auf mps
- **Artefakte:** `experiments/runs/E18_ecoli_rein_studio/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Val dieses Laufs enthält nur E.-coli-Reinkulturen und leere Platten (n=128), darum nicht mit der Baseline vergleichbar. Early Stopping nach Epoche 12 (beste 6), Val-MAE springt stark (bis 3.5) – mit 619 Trainingsbildern unruhiger als die Baseline. Auf allen 621 Val-Platten (`val_alle_spezies_predictions.csv`): zählt fremde Kolonien zu 45 % mit (P. aeruginosa 74 %, B. subtilis 71 %, S. aureus 27 %, C. albicans 24 %); auf 37 % der Platten mit Kolonien sagt es fast null voraus. Auswertung im Eintrag «E18 – Auswertung» unten.
- **Nächster Schritt:** zwei weitere Seeds (7, 123), dann Auswertung auf allen Val-Platten.

## E18_ecoli_rein_studio_s7 — Idee aus der Laborpraxis: nur E.-coli-Reinkulturen im Training – zählt das Modell dann nur E. coli?
<!-- run:E18_ecoli_rein_studio_s7 -->
- **Datum / Autor:** 2026-12-22 12:23 / Jeremy  (Git db66565+dirty)
- **Hypothese / Warum:** Idee aus der Laborpraxis (Jeremy, 22.12.2026): Ein Modell nur auf Platten mit einer Spezies trainieren (hier E. coli, dazu leere Platten wie in der Baseline) und prüfen, ob es auf Mischplatten mit E. coli nur die E.-coli-Kolonien zählt. Erwartung: Das Modell lernt «Kolonie», nicht «E. coli». Auf E.-coli-Reinkulturen zählt es etwa so gut wie die Baseline; auf Reinkulturen anderer Spezies zählt es deren Kolonien zu einem grossen Teil mit, auf Mischplatten liegt es zwischen der E.-coli-Zahl und der Gesamtzahl. Ausgewertet zusätzlich auf allen Val-Platten (cfu.evaluate --all-species), kein Testset.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 18/20):** MAE **1.08** · RMSE 1.99 · sMAPE 54.4 % · R² 0.990 · Bias -0.23 · 1.3 min auf mps
- **Artefakte:** `experiments/runs/E18_ecoli_rein_studio_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung: Val-MAE 1.08 (beste Epoche 18/20). Auf allen Val-Platten zählt es fremde Kolonien zu 42 % mit (P. aeruginosa 79 %, B. subtilis 86 %, S. aureus 22 %, C. albicans 7 %) – gleiche Rangfolge wie Seed 42. Auswertung unten.
- **Nächster Schritt:** keiner – das Experiment ist mit drei Seeds abgeschlossen.

## E18_ecoli_rein_studio_s123 — Idee aus der Laborpraxis: nur E.-coli-Reinkulturen im Training – zählt das Modell dann nur E. coli?
<!-- run:E18_ecoli_rein_studio_s123 -->
- **Datum / Autor:** 2026-12-22 12:25 / Jeremy  (Git db66565+dirty)
- **Hypothese / Warum:** Idee aus der Laborpraxis (Jeremy, 22.12.2026): Ein Modell nur auf Platten mit einer Spezies trainieren (hier E. coli, dazu leere Platten wie in der Baseline) und prüfen, ob es auf Mischplatten mit E. coli nur die E.-coli-Kolonien zählt. Erwartung: Das Modell lernt «Kolonie», nicht «E. coli». Auf E.-coli-Reinkulturen zählt es etwa so gut wie die Baseline; auf Reinkulturen anderer Spezies zählt es deren Kolonien zu einem grossen Teil mit, auf Mischplatten liegt es zwischen der E.-coli-Zahl und der Gesamtzahl. Ausgewertet zusätzlich auf allen Val-Platten (cfu.evaluate --all-species), kein Testset.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 19/20):** MAE **1.04** · RMSE 2.10 · sMAPE 44.5 % · R² 0.989 · Bias -0.12 · 1.2 min auf mps
- **Artefakte:** `experiments/runs/E18_ecoli_rein_studio_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung: Val-MAE 1.04 (beste Epoche 19/20). Fremde Kolonien zu 35 % mitgezählt (P. aeruginosa 78 %, B. subtilis 67 %, S. aureus 15 %, C. albicans 2 %) – gleiche Rangfolge. Auswertung unten.
- **Nächster Schritt:** keiner – das Experiment ist mit drei Seeds abgeschlossen.

## E18_ecoli_zaehler_studio — Idee aus der Laborpraxis: Etikett pro Spezies – Ziel ist nur die Zahl der E.-coli-Kolonien
<!-- run:E18_ecoli_zaehler_studio -->
- **Datum / Autor:** 2026-12-22 12:25 / Jeremy  (Git db66565)
- **Hypothese / Warum:** Idee aus der Laborpraxis (Jeremy, 22.12.2026): Mischplatten nach Spezies getrennt zählen, also ein Etikett pro Spezies statt einer Zahl pro Platte (aus den AGAR-Boxen), damit ein Modell auch bei Mischkulturen oder Kontamination nur die gewünschte Spezies zählt. Hier für E. coli: alle lower-res-Platten wie in der Baseline, Ziel = Zahl der E.-coli-Kolonien (0 ohne E. coli). Erwartung: Auf Reinkulturen anderer Spezies sagt es nahe 0 voraus, auf Mischplatten nahe der E.-coli-Zahl; dort ist der Fehler höher als auf E.-coli-Reinkulturen, weil sich manche Spezies ähnlich sehen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 11/17):** MAE **0.70** · RMSE 1.87 · sMAPE 124.9 % · R² 0.980 · Bias -0.13 · 3.3 min auf mps
- **Artefakte:** `experiments/runs/E18_ecoli_zaehler_studio/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Val-MAE 0.70 gemessen an der E.-coli-Zahl (0 auf 400 der 621 Platten), darum nicht mit der Baseline vergleichbar. Early Stopping nach Epoche 17 (beste 11). Fremde Kolonien praktisch nie gezählt (0.2 %); Fehler zur E.-coli-Zahl auf E.-coli-Reinkulturen 1.89, auf Mischplatten mit E. coli 1.94. Auswertung im Eintrag «E18 – Auswertung» unten.
- **Nächster Schritt:** zwei weitere Seeds (7, 123), dann Auswertung auf allen Val-Platten.

## E18_ecoli_zaehler_studio_s7 — Idee aus der Laborpraxis: Etikett pro Spezies – Ziel ist nur die Zahl der E.-coli-Kolonien
<!-- run:E18_ecoli_zaehler_studio_s7 -->
- **Datum / Autor:** 2026-12-22 12:29 / Jeremy  (Git db66565+dirty)
- **Hypothese / Warum:** Idee aus der Laborpraxis (Jeremy, 22.12.2026): Mischplatten nach Spezies getrennt zählen, also ein Etikett pro Spezies statt einer Zahl pro Platte (aus den AGAR-Boxen), damit ein Modell auch bei Mischkulturen oder Kontamination nur die gewünschte Spezies zählt. Hier für E. coli: alle lower-res-Platten wie in der Baseline, Ziel = Zahl der E.-coli-Kolonien (0 ohne E. coli). Erwartung: Auf Reinkulturen anderer Spezies sagt es nahe 0 voraus, auf Mischplatten nahe der E.-coli-Zahl; dort ist der Fehler höher als auf E.-coli-Reinkulturen, weil sich manche Spezies ähnlich sehen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 18/20):** MAE **0.60** · RMSE 1.62 · sMAPE 132.5 % · R² 0.985 · Bias -0.27 · 3.1 min auf mps
- **Artefakte:** `experiments/runs/E18_ecoli_zaehler_studio_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung: Val-MAE 0.60 (beste Epoche 18/20). Fremde Kolonien 0.1 %; E.-coli-Reinkulturen 1.90, Mischplatten mit E. coli 1.45. Auswertung unten.
- **Nächster Schritt:** keiner – das Experiment ist mit drei Seeds abgeschlossen.

## E18_ecoli_zaehler_studio_s123 — Idee aus der Laborpraxis: Etikett pro Spezies – Ziel ist nur die Zahl der E.-coli-Kolonien
<!-- run:E18_ecoli_zaehler_studio_s123 -->
- **Datum / Autor:** 2026-12-22 12:33 / Jeremy  (Git db66565+dirty)
- **Hypothese / Warum:** Idee aus der Laborpraxis (Jeremy, 22.12.2026): Mischplatten nach Spezies getrennt zählen, also ein Etikett pro Spezies statt einer Zahl pro Platte (aus den AGAR-Boxen), damit ein Modell auch bei Mischkulturen oder Kontamination nur die gewünschte Spezies zählt. Hier für E. coli: alle lower-res-Platten wie in der Baseline, Ziel = Zahl der E.-coli-Kolonien (0 ohne E. coli). Erwartung: Auf Reinkulturen anderer Spezies sagt es nahe 0 voraus, auf Mischplatten nahe der E.-coli-Zahl; dort ist der Fehler höher als auf E.-coli-Reinkulturen, weil sich manche Spezies ähnlich sehen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 16/20):** MAE **0.61** · RMSE 1.75 · sMAPE 12.4 % · R² 0.983 · Bias +0.11 · 3.1 min auf mps
- **Artefakte:** `experiments/runs/E18_ecoli_zaehler_studio_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Seed-Wiederholung: Val-MAE 0.61 (beste Epoche 16/20). Fremde Kolonien 0.2 %; E.-coli-Reinkulturen 2.07, Mischplatten mit E. coli 1.32. Auswertung unten.
- **Nächster Schritt:** keiner – das Experiment ist mit drei Seeds abgeschlossen.

## E18 – Auswertung (Val): Zählt das Modell nur die gewünschte Spezies? 22.12.2026
<!-- auswertung:E18 -->
_(Idee und Versuchsplan: Jeremy aus der Laborpraxis; Umsetzung, Auswertung und Text mit Claude, 22.12.2026)_
- **Warum:** Im Labor hängt vom Zweck ab, was gezählt wird: Bei einer Reinkultur ist eine fremde Kolonie Kontamination, bei einer Lebensmittelprobe zählt alles (`docs/08_laborpraxis.md`). AGAR zählt auf Mischplatten alle Kolonien. Jeremys Vorschläge: (1) Mischplatten nach Spezies getrennt zählen, also ein Etikett pro Spezies; (2) ein Modell nur auf Reinkulturen einer Spezies trainieren und prüfen, ob es auf Mischplatten nur diese zählt.
- **Umsetzung:** `data.count_species` (Ziel = Zahl der Kolonien einer Spezies, aus den Spezies-Labels der AGAR-Boxen) → `E18_ecoli_zaehler`; `data.species_filter` (nur Reinkulturen plus leere Platten) → `E18_ecoli_rein`, ausgewertet mit `cfu.evaluate --all-species` auf allen Val-Platten. Sonst Baseline-Config. Je drei Seeds auf dem Mac Studio (`scripts/mac/e18_spezies.sh`, Läufe 7 und 8), Vergleich mit `E00_baseline_studio` (gleiches Gerät). Code und Hypothesen in Commit `db66565`, vor den Läufen. Nur Val (621 lower-res-Platten), kein Testset.
- **Resultat** (Mittel über 3 Seeds, in Klammern Spannweite; Notebook Teil 11):
  - Reinkulturen anderer Spezies (290), Anteil der fremden Kolonien, der mitgezählt wird: E18 rein 0.40 (0.35–0.45), E18 Zähler 0.00, Baseline 0.99. Pro Spezies bei E18 rein: P. aeruginosa 0.77, B. subtilis 0.75, S. aureus 0.21, C. albicans 0.11 – in allen Seeds dieselbe Rangfolge.
  - Mischplatten mit E. coli (122, davon 100 mit S. aureus), MAE zur E.-coli-Zahl: E18 Zähler 1.57 (1.32–1.94), E18 rein 3.13 (2.39–3.84), Baseline 8.26 (zählt alles). Gepaart Zähler − rein −1.56 [95 %-KI −2.22, −0.98] (Bootstrap über Schalen, Fehler über die Seeds gemittelt). Vorhersage ≈ a·E. coli + b·fremd: rein a 1.05 / b 0.20, Zähler 0.98 / −0.02.
  - Mischplatten ohne E. coli (81): rein zählt 0.41 mit, Zähler 0.00.
  - E.-coli-Reinkulturen (99), MAE: Baseline 1.07 (0.94–1.14), E18 rein 1.48 (1.33–1.74), E18 Zähler 1.95 (1.89–2.07). Zähler − Baseline +0.88 [+0.58, +1.21], rein − Baseline +0.41 [+0.18, +0.67].
  - Mischplatten mit 1–3 E. coli (32): Der Zähler meldet im Mittel auf 5.3 Platten null, E18 rein auf 1.7.
- **Interpretation:**
  - Hypothese 2 (Etikett pro Spezies → nur E. coli) **bestätigt**: Fremde Kolonien werden praktisch nie gezählt, auf Mischplatten halbiert sich der Fehler gegenüber dem Modell aus Reinkulturen.
  - Hypothese 1 (nur Reinkulturen → zählt fremde Kolonien grösstenteils mit) **teilweise bestätigt**: Das Modell zählt mit, was ähnlich aussieht (P. aeruginosa, B. subtilis), und übergeht eher, was anders aussieht (S. aureus, C. albicans). Es lernt weder «Kolonie» noch «E. coli», sondern Ähnlichkeit zu seinen Trainingskolonien. Dass das am Aussehen liegt, ist plausibel, aber nicht geprüft.
  - Laborsicht: Ein Modell aus Reinkulturen schützt nicht vor einer ähnlich aussehenden Kontamination. Mit Spezies-Etiketten lässt sich die Unterscheidung lernen; AGAR hat die Labels dafür.
  - Preis der Trennung: Auf reinen E.-coli-Platten ist der Zähler ungenauer als die Baseline, und wenige E. coli zwischen vielen fremden Kolonien übersieht er eher – gerade diese Proben wären im Labor heikel.
- **Grenzen:** nur E. coli als Ziel, nur Zwei-Spezies-Mischungen, nur Val, Baseline-Architektur statt Dichtekarte, drei Seeds; die Spezies-Labels der AGAR-Boxen sind nicht nachgeprüft; echte Kontaminationen (Contamination-Boxen) nicht separat getestet.
- **Nächster Schritt (offen):** ein Ausgang pro Spezies (fünf Zahlen pro Platte) oder eine Dichtekarte pro Spezies, die zeigt, welche Kolonie als welche Spezies gezählt wurde.

## Integrationsnachtrag 22.12.2026 — vor der Veröffentlichung
- Hinweise aus Josips Review im PR #6 umgesetzt: `.github/workflows/macstudio.yml` entfernt (selbst gehostete Runner gehören nicht in ein öffentliches Repo; die Runner werden in den Repo-Einstellungen abgemeldet), Zwischenstände der Abgabevorbereitung nach `docs/intern/` verschoben (nichts gelöscht, mit README). PR #10 (main → dev) gemergt.
- Die zwei Studio-Läufe 7 und 8 schrieben gleichzeitig ins Journal; beim Zusammenführen (union merge) gingen die zwei Platzhalter-Zeilen am Ende des Eintrags `E18_ecoli_rein_studio_s123` verloren. Sie wurden wiederhergestellt und wie die anderen ausgefüllt; Resultatzeilen sind unverändert.
- `scripts/results_table.py` und die Übersicht im Notebook (Teil 9) zählen E18 zu den anderen Protokollen: anderes Ziel bzw. andere Platten, nicht in der Rangliste.

## X01_yolo26n_detektion: Detektion statt Regression (Val, nach dem finalen Test), 22.12.2026
<!-- zusatz:X01_yolo -->
_(Idee: Stirling, Recherche zu aktuellen Zählmethoden; Umsetzung, Auswertung und Text mit Claude, 22.12.2026)_
- **Einordnung:** Zusatzexperiment nach dem einmaligen finalen Test. Nur Val, kein Testset (Testbilder nicht einmal verlinkt). Ändert die Modellwahl für den Test (E16) nicht. Läuft ausserhalb von `cfu.train`, deshalb keine Zeile in `results.csv`.
- **Hypothese (vor dem Training):** Ein auf COCO vortrainiertes YOLO, feingetunt auf die AGAR-Kolonie-Boxen, zählt dünne und mittlere Platten (1–50) mindestens so gut wie E16 und liefert Precision/Recall pro Kolonie; bei dichten Platten mit verschmolzenen Kolonien unterzählt es stärker als die Dichtekarte.
- **Setup:** Ultralytics 8.4.253, YOLO26n (COCO), eine Klasse, Defect/Contamination weggelassen · Split `grouped_v1`, lower-res, 1024 px · Train 3'053 Bilder (56'573 Boxen), Val 621 (11'466) · imgsz 1024, Batch 4, 30 Epochen, Seed 42, bestes Checkpoint nach Val-Fitness (Epoche 27) · Flips und HSV-Jitter, ohne Mosaic/translate/scale/Drehung · Zählung = Boxen über Schwelle, Schwelle cross-fitted über zwei Hälften der Val-Schalen (0.31 / 0.16) · MacBook Air M4 (MPS), 3.0 h.
- **Resultat (Val, n = 621):** MAE **0.59** · RMSE 2.29 · sMAPE 3.5 % · R² 0.986 · Bias −0.06 · acc@3 98.6 % (E16: 1.02, E00: 1.51). YOLO − E16 −0.43 [95 %-KI −0.53, −0.33], YOLO − E00 −0.92 [−1.09, −0.76] (Bootstrap über Schalen). Detektion: mAP50 0.967, Precision/Recall pro Kolonie 0.969 / 0.966. Über 100 Kolonien (n = 3) Recall 0.79.
- **Artefakte:** `experiments/extra/yolo/` (RESULT.md, Vorhersagen, Metriken, Plots), Code `scripts/extra/yolo_*.py`; Gewichte ausserhalb von Git.
- **Interpretation:** Erster Teil der Hypothese bestätigt, deutlicher als erwartet: YOLO ist in jeder Dichteklasse bis 100 besser als E16, 71 % der Platten exakt. Grund: jede Box ist ein Lernsignal, das Modell muss nur zählen. Precision und Recall zeigen, dass sich keine Fehler gegenseitig aufheben. Zweiter Teil nicht prüfbar (n = 3 über 100). Limit eher Auflösung (winzige Kolonien) als Verschmelzung.
- **Grenzen:** ein Seed, auf MPS nicht bitgenau reproduzierbar; nur Val und lower-res; reichere Annotation (Box statt Zahl) erklärt einen Teil des Vorsprungs; Cross-Domain nicht geprüft.
- **Nächster Schritt (offen):** weitere Seeds, YOLO auf dark und Makrai, Kacheln oder höhere Auflösung für dichte Platten.

## X02_vision_llm: Allgemeine KI statt spezialisiertes Netz (Val, nach dem finalen Test), 22.12.2026
<!-- zusatz:X02_vlm -->
_(Idee: Stirling; Umsetzung, Auswertung und Text mit Claude, 22.12.2026)_
- **Einordnung:** Zusatzexperiment nach dem finalen Test, nur Val, kein Training. Keine Zeile in `results.csv`.
- **Hypothese (vor dem Lauf):** Vision-LLMs zählen dünne Platten (unter 20) brauchbar, unterzählen ab etwa 50 Kolonien stark; das spezialisierte CNN ist klar besser.
- **Setup:** 50 Val-Bilder lower-res, höchstens eines pro Schale, Seed 42, geschichtet nach Dichteklasse (11/12/12/12/3) · `gpt-6.1-sol` und `claude-haiku-5-5` über einen OpenAI-kompatiblen Proxy, ein fester Prompt, Antwort als JSON · temperature 0 nicht möglich, deshalb zweiter Lauf · Vergleich mit den gespeicherten Val-Vorhersagen von E00 und E16, alle gerundet.
- **Resultat (n = 50, gerundet):** MAE E16 **1.90**, GPT 2.80, E00 2.88, Haiku 5.78 · Bias GPT −2.7, Haiku −5.7 · GPT − E16 +0.90 [0.14, 1.86], GPT − E00 −0.08 [−0.90, 0.84] · bei 1–10 Kolonien GPT 0.17 (E16 0.39) · über 100: GPT −27 %, Haiku −55 % · zweiter Lauf: 28 % / 26 % der Zählungen anders · Kosten zusammen 0.66 USD.
- **Artefakte:** `experiments/extra/vlm/` (RESULT.md, predictions.csv, metrics.json, Plots, Rohantworten), Code `scripts/extra/vlm_count.py`.
- **Interpretation:** Hypothese teilweise widerlegt: Dünne Platten zählen die LLMs sehr gut, das starke Unterzählen beginnt erst über 100. GPT erreicht ohne Training das Niveau der Baseline E00, nicht das von E16. Beide LLMs unterzählen systematisch. Für den Laboreinsatz ungeeignet (nicht reproduzierbar, langsam, externe Daten).
- **Grenzen:** n = 50 (3 Bilder über 100), Stichprobe nicht proportional (Werte nicht mit Teil 9 vergleichbar), ein Prompt ohne Tuning, Modellversionen vom 22.12.2026, AGAR evtl. in LLM-Trainingsdaten.
