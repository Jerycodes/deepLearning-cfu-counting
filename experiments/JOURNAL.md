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
