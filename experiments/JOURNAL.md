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
- **Status:** Pilotlauf zum Ausprobieren der Pipeline (Colab, T4). Interpretation von Claude als Muster für die Einträge – ab E01 schreibt die Gruppe selbst.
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
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E00_baseline_smoke — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_smoke -->
- **Datum / Autor:** 2026-12-08 20:12 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 2/2):** MAE **13.67** · RMSE 23.74 · sMAPE 154.3 % · R² -0.484 · Bias -13.67 · 0.2 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_smoke/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E03_no_augment — Faktor Augmentation: keine Augmentation
<!-- run:E03_no_augment -->
- **Datum / Autor:** 2026-12-08 20:19 / Jeremy  (Git -)
- **Hypothese / Warum:** Ohne Flips/Drehungen/Farbjitter sieht das Netz jede Platte in jeder Epoche identisch. Erwartung: Train-Loss sinkt schneller, Val-MAE wird schlechter und steigt früher wieder an (Overfitting, Woche 4).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment False · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 3/9):** MAE **2.19** · RMSE 4.57 · sMAPE 26.5 % · R² 0.944 · Bias +0.15 · 0.5 min auf cuda
- **Artefakte:** `experiments/runs/E03_no_augment/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E00_baseline_s7 — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_s7 -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 18/20):** MAE **1.50** · RMSE 3.63 · sMAPE 20.2 % · R² 0.965 · Bias -0.56 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E00_baseline_s123 — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_s123 -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 17/20):** MAE **1.51** · RMSE 3.27 · sMAPE 16.8 % · R² 0.971 · Bias -0.38 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E00_baseline_cscs — Baseline: ResNet18 (ImageNet) feingetunt, lower-res, 384 px, log1p-Ziel, L1-Loss, Augmentation
<!-- run:E00_baseline_cscs -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Ein vortrainiertes ResNet18 mit Regressionskopf lernt die Koloniezahl aus dem Gesamtbild, wenn die Kolonien gross genug bleiben (lower-res: Median-Kolonie ~4 % der Bildbreite = ~16 px bei 384 px). Erwartung: Val-MAE deutlich unter dem trivialen Modell «immer Median» (~12 Kolonien) und sMAPE unter 30 %. Das log1p-Ziel soll die rechtsschiefe Verteilung (Median 13, max 225) entschärfen; L1 ist robust gegen Ausreisser.
- **Setup:** basiert auf `-` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.51** · RMSE 3.55 · sMAPE 13.9 % · R² 0.966 · Bias -0.71 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E00_baseline_cscs/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E02_res224_cscs — Faktor Eingabeauflösung: 224 px statt 384 px
<!-- run:E02_res224_cscs -->
- **Datum / Autor:** 2026-12-08 20:20 / Jeremy  (Git -)
- **Hypothese / Warum:** Kolonien sind klein; bei 224 px ist eine Median-Kolonie nur ~9 px gross. Erwartung: spürbar schlechterer MAE als E00 – vor allem bei dichten Platten (>50 Kolonien), wo Kolonien verschmelzen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 224 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.70** · RMSE 4.18 · sMAPE 16.3 % · R² 0.953 · Bias -0.36 · 0.9 min auf cuda
- **Artefakte:** `experiments/runs/E02_res224_cscs/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E06_loss_mse — Faktor Loss: MSE statt L1 (auf log1p-Ziel)
<!-- run:E06_loss_mse -->
- **Datum / Autor:** 2026-12-08 20:21 / Jeremy  (Git -)
- **Hypothese / Warum:** MSE bestraft grosse Fehler quadratisch. Erwartung: ähnlicher MAE, evtl. besserer RMSE bei dichten Platten, aber empfindlicher auf Ausreisser/Label-Rauschen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.42** · RMSE 2.97 · sMAPE 15.5 % · R² 0.976 · Bias -0.47 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E06_loss_mse/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E08_small_cnn — Eigenes Modell: kleines VGG-artiges CNN (2.4 Mio. Parameter) von Grund auf
<!-- run:E08_small_cnn -->
- **Datum / Autor:** 2026-12-08 20:21 / Jeremy  (Git -)
- **Hypothese / Warum:** Bewertungsraster Punkt 7. Ein kleines CNN mit Global Average Pooling kann lokale Kolonie-Muster summieren. Erwartung: schlechter als das vortrainierte ResNet18, aber deutlich besser als der triviale Median-Schätzer; braucht mehr Epochen und Train-Statistik zur Normalisierung.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · small_cnn (pretrained=False, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 30 Epochen · Seed 42
- **Resultat (Val, beste Epoche 7/15):** MAE **3.34** · RMSE 6.86 · sMAPE 30.2 % · R² 0.874 · Bias -2.25 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E08_small_cnn/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E09_lr_1e-3 — Faktor Lernrate: 1e-3 (3x höher)
<!-- run:E09_lr_1e-3 -->
- **Datum / Autor:** 2026-12-08 20:21 / Jeremy  (Git -)
- **Hypothese / Warum:** Höhere Lernrate beim Feintunen kann vortrainierte Gewichte «zerstören». Erwartung: unruhigere Val-Kurve, evtl. schlechterer MAE als E00.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.63** · RMSE 3.91 · sMAPE 16.3 % · R² 0.959 · Bias -0.97 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E09_lr_1e-3/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E02_res512 — Faktor Eingabeauflösung: 512 px statt 384 px
<!-- run:E02_res512 -->
- **Datum / Autor:** 2026-12-08 20:22 / Jeremy  (Git -)
- **Hypothese / Warum:** Mehr Pixel pro Kolonie (~22 px) sollten das Zählen dichter Platten verbessern. Erwartung: besserer MAE als E00, aber ~1.8x längere Epochen und mehr GPU-Speicher (Batch evtl. auf 16 reduzieren).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 18/20):** MAE **1.50** · RMSE 3.47 · sMAPE 19.8 % · R² 0.968 · Bias -0.39 · 2.0 min auf cuda
- **Artefakte:** `experiments/runs/E02_res512/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E07_target_count — Faktor Zielvariable: Koloniezahl direkt statt log1p
<!-- run:E07_target_count -->
- **Datum / Autor:** 2026-12-08 20:22 / Jeremy  (Git -)
- **Hypothese / Warum:** Ohne log-Transformation dominieren dichte Platten (bis 225) den Loss. Erwartung: besserer absoluter MAE bei dichten Platten, schlechterer relativer Fehler (sMAPE) bei dünnen Platten (1–10 Kolonien).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel count · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 3/9):** MAE **1.97** · RMSE 4.31 · sMAPE 27.1 % · R² 0.950 · Bias -0.24 · 0.7 min auf cuda
- **Artefakte:** `experiments/runs/E07_target_count/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E05_head_only — Variante A der Folien: Backbone eingefroren, nur Regressionskopf trainieren
<!-- run:E05_head_only -->
- **Datum / Autor:** 2026-12-08 20:23 / Jeremy  (Git -)
- **Hypothese / Warum:** Der Kopf allein (512 -> 1) kann die ImageNet-Features nur linear kombinieren. Erwartung: schneller pro Epoche, aber klar schlechterer MAE als Feintuning (E00), weil ImageNet-Features nicht «zählen».
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=True) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **4.18** · RMSE 8.58 · sMAPE 37.7 % · R² 0.802 · Bias -1.80 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E05_head_only/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E04_scratch — Faktor Vortraining: ResNet18 ohne ImageNet-Gewichte
<!-- run:E04_scratch -->
- **Datum / Autor:** 2026-12-08 20:24 / Jeremy  (Git -)
- **Hypothese / Warum:** Vortrainierte Filter (Kanten, Flecken) helfen auch bei Agarplatten. Erwartung: von Grund auf trainiert ist der Val-MAE bei 20 Epochen deutlich schlechter und die Lernkurve unruhiger. Normalisierung mit Train-Statistik statt ImageNet-Werten (Prinzip: Vorverarbeitung nur auf Train fitten).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=False, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **2.19** · RMSE 4.84 · sMAPE 26.3 % · R² 0.937 · Bias -0.36 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E04_scratch/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E09_lr_1e-4 — Faktor Lernrate: 1e-4 (3x tiefer)
<!-- run:E09_lr_1e-4 -->
- **Datum / Autor:** 2026-12-08 20:24 / Jeremy  (Git -)
- **Hypothese / Warum:** Tiefere Lernrate = vorsichtigeres Feintuning. Erwartung: langsamere Konvergenz, in 20 Epochen evtl. noch nicht am Optimum, dafür stabil.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0001 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 18/20):** MAE **1.66** · RMSE 3.70 · sMAPE 15.6 % · R² 0.963 · Bias -0.34 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E09_lr_1e-4/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E01_paper_split — 1:1 Paper-Protokoll: gleiches Modell wie E00, aber offizieller AGAR-Split (Val = Test wie im Paper)
<!-- run:E01_paper_split -->
- **Datum / Autor:** 2026-12-08 20:25 / Jeremy  (Git -)
- **Hypothese / Warum:** Vergleichbarkeit mit Majchrowska et al. 2021: offizielle Train/Val-Listen (lower-res), zufällig 75/25, Val dient wie im Paper zugleich als Test. Erwartung: Der Val-MAE ist OPTIMISTISCHER als in E00, weil ~9 % der Val-Bilder dieselbe Schale zeigen wie ein Trainingsbild (Leakage). cfu.analysis.leakage_effect zeigt, ob das Netz bei geleakten Schalen besser abschneidet («wiedererkennen statt zählen»). Referenz Paper (Detektion, lower-res): MAE 1.83 (Faster R-CNN) / 1.57 (Cascade R-CNN) – nicht direkt vergleichbar (Detektion vs. Regression).
- **Setup:** basiert auf `E00_baseline` · Split `official_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.49** · RMSE 3.60 · sMAPE 9.1 % · R² 0.968 · Bias -0.72 · 1.7 min auf cuda
- **Artefakte:** `experiments/runs/E01_paper_split/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E12_jitter04 — Stärkerer Farb-/Kontrast-Jitter (0.4 statt 0.2)
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Fehleranalyse E00 (Bild 13358): kontrastarme B. subtilis auf dunklem Grund werden stark unterzählt. Mehr Helligkeits-/Kontrastvariation im Training soll das Netz robuster gegen schwachen Kontrast machen. Erwartung: kleinerer Fehler bei B. subtilis, Gesamt-MAE gleich oder besser; Risiko: zu starker Jitter verwischt schwache Kolonien.
- **Abweichung von `E00_baseline`:** data.augment_params.color_jitter=0.4
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_

## E13_resnet34 — Tieferes Backbone: ResNet34
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Der Fehler konzentriert sich auf dichte Platten (51-100 Kolonien: MAE ~4.5). Ein tieferes Netz (21 statt 11 Mio. Parameter) könnte komplexere Muster wie verschmolzene Kolonien besser auflösen. Erwartung: kleinerer MAE bei >50 Kolonien; bei ~3000 Trainingsbildern aber Overfitting-Risiko.
- **Abweichung von `E00_baseline`:** model.arch=resnet34
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_

## E13_resnet50 — Tieferes Backbone: ResNet50
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Abweichung von `E00_baseline`:** model.arch=resnet50
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_

## E14_density — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Abweichung von `E00_baseline`:** model.arch=resnet18_density, data.target=density, train.loss=density
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_

## E15_mse_res512 — Kandidat bestes Modell: MSE-Loss + 512 px
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Kombination der zwei Faktoren, die in Welle 1 nicht schlechter als die Baseline waren (E06 MSE 1.42, E02_res512 1.50). Kein Ein-Faktor-Experiment, sondern Kandidat für das finale Modell; Entscheid erst nach den Seed-Wiederholungen von E06/E02_res512.
- **Abweichung von `E00_baseline`:** train.loss=mse, data.input_size=512
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_

## E16_density_r50 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
- **Status:** geplant (2026-12-08, Josip)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Abweichung von `E00_baseline`:** model.arch=resnet50_density, data.target=density, train.loss=density
- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_

## E02_res512_s123 — Faktor Eingabeauflösung: 512 px statt 384 px
<!-- run:E02_res512_s123 -->
- **Datum / Autor:** 2026-12-08 21:43 / Josip  (Git -)
- **Hypothese / Warum:** Mehr Pixel pro Kolonie (~22 px) sollten das Zählen dichter Platten verbessern. Erwartung: besserer MAE als E00, aber ~1.8x längere Epochen und mehr GPU-Speicher (Batch evtl. auf 16 reduzieren).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 5/11):** MAE **1.98** · RMSE 4.42 · sMAPE 24.3 % · R² 0.948 · Bias -1.02 · 1.2 min auf cuda
- **Artefakte:** `experiments/runs/E02_res512_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E06_loss_mse_s7 — Faktor Loss: MSE statt L1 (auf log1p-Ziel)
<!-- run:E06_loss_mse_s7 -->
- **Datum / Autor:** 2026-12-08 21:43 / Josip  (Git -)
- **Hypothese / Warum:** MSE bestraft grosse Fehler quadratisch. Erwartung: ähnlicher MAE, evtl. besserer RMSE bei dichten Platten, aber empfindlicher auf Ausreisser/Label-Rauschen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 19/20):** MAE **1.46** · RMSE 3.06 · sMAPE 17.3 % · R² 0.975 · Bias -0.26 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E06_loss_mse_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E06_loss_mse_s123 — Faktor Loss: MSE statt L1 (auf log1p-Ziel)
<!-- run:E06_loss_mse_s123 -->
- **Datum / Autor:** 2026-12-08 21:43 / Josip  (Git -)
- **Hypothese / Warum:** MSE bestraft grosse Fehler quadratisch. Erwartung: ähnlicher MAE, evtl. besserer RMSE bei dichten Platten, aber empfindlicher auf Ausreisser/Label-Rauschen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.48** · RMSE 3.09 · sMAPE 16.7 % · R² 0.974 · Bias -0.49 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E06_loss_mse_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E02_res512_s7 — Faktor Eingabeauflösung: 512 px statt 384 px
<!-- run:E02_res512_s7 -->
- **Datum / Autor:** 2026-12-08 21:44 / Josip  (Git -)
- **Hypothese / Warum:** Mehr Pixel pro Kolonie (~22 px) sollten das Zählen dichter Platten verbessern. Erwartung: besserer MAE als E00, aber ~1.8x längere Epochen und mehr GPU-Speicher (Batch evtl. auf 16 reduzieren).
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 19/20):** MAE **1.36** · RMSE 2.91 · sMAPE 16.1 % · R² 0.977 · Bias -0.29 · 2.0 min auf cuda
- **Artefakte:** `experiments/runs/E02_res512_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E14_density — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
<!-- run:E14_density -->
- **Datum / Autor:** 2026-12-08 21:45 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.20** · RMSE 3.16 · sMAPE 14.8 % · R² 0.973 · Bias -0.17 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E14_density/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E12_jitter04 — Stärkerer Farb-/Kontrast-Jitter (0.4 statt 0.2)
<!-- run:E12_jitter04 -->
- **Datum / Autor:** 2026-12-08 21:45 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00 (Bild 13358): kontrastarme B. subtilis auf dunklem Grund werden stark unterzählt. Mehr Helligkeits-/Kontrastvariation im Training soll das Netz robuster gegen schwachen Kontrast machen. Erwartung: kleinerer Fehler bei B. subtilis, Gesamt-MAE gleich oder besser; Risiko: zu starker Jitter verwischt schwache Kolonien.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 18/20):** MAE **1.47** · RMSE 3.34 · sMAPE 13.8 % · R² 0.970 · Bias -0.28 · 1.4 min auf cuda
- **Artefakte:** `experiments/runs/E12_jitter04/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E13_resnet34 — Tieferes Backbone: ResNet34
<!-- run:E13_resnet34 -->
- **Datum / Autor:** 2026-12-08 21:45 / Josip  (Git -)
- **Hypothese / Warum:** Der Fehler konzentriert sich auf dichte Platten (51-100 Kolonien: MAE ~4.5). Ein tieferes Netz (21 statt 11 Mio. Parameter) könnte komplexere Muster wie verschmolzene Kolonien besser auflösen. Erwartung: kleinerer MAE bei >50 Kolonien; bei ~3000 Trainingsbildern aber Overfitting-Risiko.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet34 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 19/20):** MAE **1.35** · RMSE 3.07 · sMAPE 18.1 % · R² 0.975 · Bias -0.62 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet34/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E13_resnet50 — Tieferes Backbone: ResNet50
<!-- run:E13_resnet50 -->
- **Datum / Autor:** 2026-12-08 21:46 / Josip  (Git -)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.19** · RMSE 2.60 · sMAPE 12.0 % · R² 0.982 · Bias -0.29 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet50/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E14_density_s7 — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
<!-- run:E14_density_s7 -->
- **Datum / Autor:** 2026-12-08 21:46 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 20/20):** MAE **1.20** · RMSE 3.08 · sMAPE 14.6 % · R² 0.975 · Bias -0.48 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E14_density_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E14_density_s123 — Eigenes Modell: Dichtekarte statt einer Zahl (ResNet18-Encoder + Decoder)
<!-- run:E14_density_s123 -->
- **Datum / Autor:** 2026-12-08 21:46 / Josip  (Git -)
- **Hypothese / Warum:** Fehleranalyse E00: Das Regressionsmodell zählt verschmolzene Kolonien als einen Klumpen (15009: 47 Kolonien, 15 Klumpen, Vorhersage 16; Bias -2.7 bei >40 % verschmolzenen Kolonien). Eine Dichtekarte aus den Kolonie-Mittelpunkten gibt dem Netz pro Ort eine Rückmeldung, wie viele Kolonien dort liegen. Erwartung: deutlich kleinere Unterzählung bei dichten/verschmolzenen Platten und tieferer Gesamt-MAE als E00. Nicht strikt ein Faktor (Ziel, Kopf und Loss ändern zusammen) – es ist ein anderer Modelltyp und wird als solcher verglichen.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.21** · RMSE 3.13 · sMAPE 15.1 % · R² 0.974 · Bias -0.24 · 1.5 min auf cuda
- **Artefakte:** `experiments/runs/E14_density_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E15_mse_res512 — Kandidat bestes Modell: MSE-Loss + 512 px
<!-- run:E15_mse_res512 -->
- **Datum / Autor:** 2026-12-08 21:48 / Josip  (Git -)
- **Hypothese / Warum:** Kombination der zwei Faktoren, die in Welle 1 nicht schlechter als die Baseline waren (E06 MSE 1.42, E02_res512 1.50). Kein Ein-Faktor-Experiment, sondern Kandidat für das finale Modell; Entscheid erst nach den Seed-Wiederholungen von E06/E02_res512.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet18 (pretrained=True, freeze=False) · 512 px · Ziel log1p · Loss mse · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 17/20):** MAE **1.43** · RMSE 3.34 · sMAPE 17.2 % · R² 0.970 · Bias -0.51 · 2.0 min auf cuda
- **Artefakte:** `experiments/runs/E15_mse_res512/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E16_density_r50_s7 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
<!-- run:E16_density_r50_s7 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 20/20):** MAE **0.99** · RMSE 2.74 · sMAPE 11.1 % · R² 0.980 · Bias -0.34 · 1.7 min auf cuda
- **Artefakte:** `experiments/runs/E16_density_r50_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E16_density_r50 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
<!-- run:E16_density_r50 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 42
- **Resultat (Val, beste Epoche 20/20):** MAE **1.02** · RMSE 2.69 · sMAPE 14.9 % · R² 0.981 · Bias -0.22 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E16_density_r50/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E13_resnet50_s123 — Tieferes Backbone: ResNet50
<!-- run:E13_resnet50_s123 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 20/20):** MAE **1.31** · RMSE 2.92 · sMAPE 11.4 % · R² 0.977 · Bias -0.24 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet50_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E13_resnet50_s7 — Tieferes Backbone: ResNet50
<!-- run:E13_resnet50_s7 -->
- **Datum / Autor:** 2026-12-08 21:59 / Josip  (Git -)
- **Hypothese / Warum:** Wie E13_resnet34, eine Stufe grösser (25 Mio. Parameter, Bottleneck-Blöcke). Zusammen mit E00/E13_resnet34 zeigt das den Effekt der Modellgrösse als Kurve statt als Einzelpunkt.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50 (pretrained=True, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 7
- **Resultat (Val, beste Epoche 17/20):** MAE **1.45** · RMSE 3.06 · sMAPE 13.3 % · R² 0.975 · Bias -0.31 · 1.8 min auf cuda
- **Artefakte:** `experiments/runs/E13_resnet50_s7/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

## E16_density_r50_s123 — Dichtekarte mit ResNet50-Encoder (Kombination der zwei stärksten Befunde)
<!-- run:E16_density_r50_s123 -->
- **Datum / Autor:** 2026-12-08 22:00 / Josip  (Git -)
- **Hypothese / Warum:** Welle 2: Dichtekarte (E14, 3 Seeds 1.20/1.20/1.21) und ResNet50 (E13, 1.19, ein Seed) senken den Val-MAE je um ~0.3 gegenüber der Baseline (1.50). Beide greifen das Kernproblem dichter/verschmolzener Platten an, aber auf verschiedene Art (Ziel vs. Kapazität). Erwartung: Kombination mindestens so gut wie das bessere der beiden; ob sich die Effekte addieren, ist offen. Kandidat für das finale Modell.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · resnet50_density (pretrained=True, freeze=False) · 384 px · Ziel density · Loss density · Augment True · lr 0.0003 · Batch 32 · max. 20 Epochen · Seed 123
- **Resultat (Val, beste Epoche 7/13):** MAE **1.48** · RMSE 3.49 · sMAPE 17.1 % · R² 0.967 · Bias -0.59 · 1.1 min auf cuda
- **Artefakte:** `experiments/runs/E16_density_r50_s123/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_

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
