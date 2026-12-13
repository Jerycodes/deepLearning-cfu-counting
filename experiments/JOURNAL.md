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


## E08 – abgebrochener Vorversuch
Teilversuch mit zehn Epochen aus Colab-Backup unter experiments/interrupted/ aufbewahrt; Ursache des Abbruchs nicht belegt. Kein abgeschlossener Vergleichslauf. Neuer Lauf separat von Epoche 1 gestartet.

## E08_small_cnn — Eigenes Modell: kleines VGG-artiges CNN (2.4 Mio. Parameter) von Grund auf
<!-- run:E08_small_cnn -->
- **Datum / Autor:** 2026-12-09 13:05 / Katharina  (Git -)
- **Hypothese / Warum:** Bewertungsraster Punkt 7. Ein kleines CNN mit Global Average Pooling kann lokale Kolonie-Muster summieren. Erwartung: schlechter als das vortrainierte ResNet18, aber deutlich besser als der triviale Median-Schätzer; braucht mehr Epochen und Train-Statistik zur Normalisierung.
- **Setup:** basiert auf `E00_baseline` · Split `grouped_v1.csv` · Subsets ['lowres'] · small_cnn (pretrained=False, freeze=False) · 384 px · Ziel log1p · Loss l1 · Augment True · lr 0.001 · Batch 32 · max. 30 Epochen · Seed 42
- **Resultat (Val, beste Epoche 6/14):** MAE **3.30** · RMSE 6.43 · sMAPE 35.3 % · R² 0.889 · Bias -1.60 · 20.8 min auf cuda
- **Artefakte:** `experiments/runs/E08_small_cnn/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** Das eigene CNN erreicht Val-MAE 3.3009 gegenüber 1.4825 bei ResNet18 (+122.7 %). RMSE 6.4279, sMAPE 35.256 %, R² 0.8889 und Bias -1.5999 zeigen stärkere Fehler und Unterzählung. Der aus den Trainingsdaten bestimmte konstante Median-Schätzer (Median 12) erreicht auf Val MAE 14.7536; das CNN ist besser als diese triviale Referenz. Beste Epoche 6; acht weitere Epochen ohne niedrigeren Val-MAE führten nach Epoche 14 zum vorgesehenen Early Stopping, nicht zu einem Abbruch. Die spätere Verbesserung des Val-Loss allein bestimmt den Checkpoint nicht, da Val-MAE die Auswahlmetrik ist. Architektur, Vortraining, Lernrate, Dropout, Normalisierung und Trainingsbudget unterscheiden sich; daher kein isolierter Nachweis eines Architektur- oder Vortrainingseffekts. Nur ein Seed pro Modell; Laufzeitwerte nicht kontrolliert.
- **Nächster Schritt:** E03 und E06 auf demselben Split durchführen; Baseline vorläufig beibehalten; Grad-CAM-Beispiele unten einordnen. Testset bleibt unberührt.


### E08 Bonus – Grad-CAM (09.12.2026)
- Sechs gespeicherte Original/Heatmap-Paare aus dem vollständigen Backup geprüft: drei grösste und drei kleinste Validierungsfehler, nicht repräsentativ für die gesamte Verteilung.
- 16129 und 13155: deutliche lokale Aktivierung nahe der einzelnen Kolonie; Vorhersage jeweils etwa 1. Das passt zur richtigen Vorhersage, beweist aber keine allgemeine Zählstrategie.
- 14816: starke Aktivierung im unteren Bereich nahe der kleinen Kolonie, zusätzliche Aktivierung am Rand. Richtige Zahl kann mit breiter/teilweise kontextbezogener Aktivierung einhergehen.
- 14665/15346: breite Aktivierungen im oberen und rechten Schalenbereich statt einzeln aufgelöster Kolonien. Starke Unterzählung (107 → 48.4 bzw. 104 → 46.1). Ein Teil der Aktivierungen liegt nahe am Rand; Kontextabhängigkeit ist eine Hypothese.
- 13358: auffällige grüne Beleuchtung und sehr starke Unterzählung (54 → 0.66); die Karte hebt dennoch mehrere Regionen hervor. Beleuchtung als möglicher Einfluss ist nicht kausal belegt.
- Grenzen: Grad-CAM des letzten Blocks ist räumlich grob (bei fünf Poolings und 384 px etwa 12×12), auf jedes Bild separat normiert und zeigt positive Beiträge zur transformierten Ausgabe. Farbintensitäten sind nicht zwischen Bildern absolut vergleichbar; blaue Regionen sind kein Beweis für irrelevante Pixel. Keine kausale Erklärung allein aus der Heatmap.
- Normalisierung für die Erklärung: gespeicherte Trainingsstatistik mean=[0.2565,0.227,0.149], std=[0.1328,0.1221,0.0952], keine Augmentation. Bonusartefakte unter `experiments/runs/E08_small_cnn/explainability/`.
- Herkunft: E08_small_cnn_bonus_20261209_131342_676124.zip; vollständiger Lauf und zehn Epochen des Vorversuchs separat aufbewahrt. Checkpoints ausserhalb des Git-Repositories gesichert.


### Korrektur Bonus-Normalisierung (09.12.2026)
Die oben beschriebenen Heatmaps sind VORLÄUFIG und kein gültiger Explainability-Nachweis: Der gespeicherte Config-Snapshot enthält bei diesem alten Lauf keine normalize_values. Die Colab-Vorlage fiel deshalb auf ImageNet-Werte zurück, obwohl E08 mit train_stats trainiert wurde. Titel/Vorhersagen stammen aus der gültigen Val-Tabelle, die Grad-CAM-Berechnung lief jedoch auf anders normalisierten Inputs. Aussagen über Modellfokus dürfen aus diesen alten Karten nicht übernommen werden. Artefakte zur Nachvollziehbarkeit erhalten; korrigierte Karten separat unter explainability_corrected erzeugen und zuerst die neu berechneten Vorhersagen gegen val_predictions.csv prüfen. Trainingskennzahlen unverändert gültig.


## Bonus abgeschlossen: korrigierte Grad-CAM-Auswertung (13.12.2026)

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
