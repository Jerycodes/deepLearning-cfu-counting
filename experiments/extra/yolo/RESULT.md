# Zusatzexperiment: Detektion statt Regression (YOLO26n)

Stand: 22.12.2026. Nur Validierungsdaten (grouped_v1, lower-res, n = 621); das Testset wurde weder verwendet noch kopiert.

## Hypothese (vor dem Training festgelegt)

Ein auf COCO vortrainiertes YOLO, feingetunt auf die Kolonie-Boxen, zählt dünne und mittlere Platten (1–50 Kolonien)
mindestens so gut wie E16 (Dichtekarte, ResNet50) und liefert zusätzlich Precision und Recall pro Kolonie. Bei dichten
Platten mit verschmolzenen Kolonien unterzählt es stärker als die Dichtekarte, weil sich überlappende Kolonien nicht als
getrennte Boxen erkennen lassen.

## Aufbau

- **Modell:** Ultralytics 8.4.253 (aktuell auf PyPI am 22.12.2026), YOLO26n mit COCO-Gewichten (`yolo26n.pt`).
  YOLO26 ist die aktuell empfohlene Ultralytics-Familie; n statt s, weil s mit Batch 8 im Kurztest den Speicher des
  MacBooks (16 GB) gesprengt hat.
- **Daten:** dieselben 1024-px-Bilder wie die Regressionsexperimente (`agar_lowres_1024`), train 3'053 Bilder
  (56'573 Boxen, 167 leere Platten), val 621 (11'466 Boxen, 29 leer). Eine Klasse «colony» (Spezies zusammengefasst);
  Defect/Contamination-Boxen weggelassen, weil sie nicht zählen. Leere Platten mit leerer Label-Datei (Hintergrund).
  Kontrollbilder der Labels in `label_check/`.
- **Training:** imgsz 1024 (Kolonien auf dichten Platten nur ~10 px), Batch 4, max. 30 Epochen, Patience 10,
  Seed 42, `deterministic=True`, Optimizer und Lernrate Ultralytics-Standard. Bestes Checkpoint nach Val-Fitness.
- **Augmentation** (label-erhaltend, analog zu den Regressionsexperimenten): Flips horizontal/vertikal je 0.5, moderater
  HSV-Jitter. Bewusst aus: Mosaic (schneidet Kolonien an Kachelgrenzen ab, Modell sähe nie eine ganze Schale),
  translate und scale (schieben Kolonien aus dem Bild bzw. verändern die Koloniegrösse), Drehung (vergrössert
  achsenparallele Boxen), mixup/cutmix/copy_paste.
- **Zählung:** Anzahl Boxen mit Konfidenz über einer Schwelle. Die Schwelle ist eine **Val-Entscheidung**: Die Val-Schalen-Gruppen
  wurden zufällig (Seed 42) in zwei Hälften geteilt; die Schwelle wird auf Hälfte A gewählt (kleinste MAE, Gitter 0.01–0.95)
  und auf Hälfte B angewendet, und umgekehrt (Cross-Fitting). Jede Zählung stammt damit von einer Schwelle, die nicht
  auf der eigenen Schale gewählt wurde.
- **Vergleich:** dieselben 621 Val-Bilder wie `E00_baseline_cscs` und `E16_density_r50` (`val_predictions.csv` der Runs),
  Metriken aus `cfu.metrics`; 95-%-Bootstrap-KI der MAE-Differenz über Schalen-Gruppen (2'000 Wiederholungen).
- **Hardware:** MacBook Air M4 (16 GB), PyTorch 2.16 mit MPS.
- **Laufzeit:** 30 Epochen in 3.0 h (ca. 6 min pro Epoche, anfangs schneller; das MacBook Air drosselt unter Dauerlast).
  Kein Early Stopping ausgelöst; bestes Checkpoint nach Val-Fitness bei Epoche 27. Inferenz ca. 17 ms pro Bild.

## Resultate

### Detektion (Val, n = 621, 11'466 Kolonien)

| Metrik | Wert |
|---|---|
| mAP50 | 0.967 |
| mAP50-95 | 0.698 |
| Precision / Recall (Ultralytics, eigene Schwelle) | 0.976 / 0.958 |
| Precision / Recall pro Kolonie bei der Zähl-Schwelle (IoU ≥ 0.5) | 0.969 / 0.965 |

Precision/Recall pro Dichteklasse (`colony_precision_recall.csv`): 1–10: 0.96 / 0.99, 11–50: 0.97 / 0.97,
51–100: 0.96 / 0.96, über 100: 0.96 / **0.79** (nur 3 Bilder). Auf den 29 leeren Platten eine einzige falsche Box.

**Schwelle:** auf Hälfte A gewählt 0.31 (für B verwendet), auf Hälfte B 0.16 (für A verwendet). Die MAE ist zwischen
etwa 0.15 und 0.45 flach (≤ 0.61, `threshold_curve.csv`); die Wahl ist also unkritisch.

### Zählung im Vergleich (dieselben 621 Val-Bilder)

| Modell | MAE | RMSE | sMAPE | R² | Bias | acc@3 |
|---|---|---|---|---|---|---|
| **YOLO26n (Detektion)** | **0.59** | **2.29** | **3.5 %** | **0.986** | −0.06 | **98.6 %** |
| E16 Dichtekarte (ResNet50) | 1.02 | 2.69 | 14.9 % | 0.981 | −0.22 | 95.8 % |
| E00 Baseline (ResNet18) | 1.51 | 3.55 | 13.9 % | 0.966 | −0.71 | 91.6 % |

- Nur Hälfte B (Schwelle aus A): YOLO 0.59 / E16 1.03 / E00 1.56; nur Hälfte A: 0.59 / 1.00 / 1.45.
- MAE-Differenz YOLO − E16: −0.43, 95-%-KI [−0.53, −0.33]; YOLO − E00: −0.92, KI [−1.09, −0.76] (Bootstrap über Schalen).
- Median des absoluten Fehlers bei YOLO: 0; 71 % der Platten exakt gezählt.

MAE pro Dichteklasse (`mae_by_density.csv`, `mae_by_density.png`):

| Dichteklasse | n | YOLO | E16 | E00 |
|---|---|---|---|---|
| 0 | 29 | 0.03 | 0.11 | 0.01 |
| 1–10 | 272 | 0.15 | 0.43 | 0.48 |
| 11–50 | 276 | 0.76 | 1.36 | 2.01 |
| 51–100 | 41 | 1.20 | 1.89 | 4.48 |
| über 100 | 3 | 21.7 (Bias −19.7) | 18.5 (Bias −18.5) | 22.3 |

MAE pro Spezies (`mae_by_species.csv`): Reinkulturen 0.21–0.36 (E16 0.61–0.77), *B. subtilis* 1.69 (E16 2.21, n = 13),
Mischplatten 1.17 (E16 1.64, n = 203). Die grössten YOLO-Fehler liegen fast alle auf Mischplatten.

### Plots

- `true_vs_pred.png`: wahr gegen vorhergesagt für alle drei Modelle.
- `mae_by_density.png`: MAE pro Dichteklasse.
- `examples.png`: dünn, dicht, verschmolzen (stärkste Überlappung der Annotationen), grösster Fehler; rot Annotation,
  grün YOLO über Schwelle.
- `learning_curves.png`: Box- und Klassifikations-Loss (Train/Val), mAP50, mAP50-95, Precision, Recall pro Epoche.
- `label_check/`: Kontrolle der umgerechneten Labels auf Trainingsbildern.

## Interpretation

- **Erster Teil der Hypothese bestätigt, deutlicher als erwartet:** YOLO zählt nicht nur dünne und mittlere Platten
  mindestens so gut wie E16, sondern ist in jeder Dichteklasse bis 100 Kolonien besser (MAE 0.59 gegen 1.02 gesamt,
  KI der Differenz klar unter null). Ein kleines Netz (YOLO26n, 2.5 Mio. Parameter) schlägt das ResNet50 mit Dichtekarte.
- **Grund:** Detektion nutzt jede einzelne Box als Lernsignal (56'573 Kolonien statt 3'053 Zahlen) und muss am Ende
  nur zählen, nicht schätzen. Deshalb fällt auch der relative Fehler so stark: sMAPE 3.5 % gegen 14–15 %, vor allem weil
  dünne Platten oft exakt getroffen werden. Bei Regression und Dichtekarte bleibt auch bei 3 Kolonien ein Rest von
  ±0.5, der die sMAPE treibt.
- **Precision/Recall pro Kolonie** (je ca. 0.97) zeigen, dass die gute Zählung nicht aus sich aufhebenden Fehlern
  entsteht (falsche Boxen gegen übersehene Kolonien): Beide Fehlerarten sind selten. Das kann ein Regressionsmodell
  grundsätzlich nicht nachweisen.
- **Zweiter Teil der Hypothese nicht prüfbar:** Über 100 Kolonien gibt es im Val nur 3 Bilder. Dort unterzählt YOLO
  (Recall 0.79, Bias −20) ähnlich stark wie E16 (Bias −18); ein Unterschied lässt sich daraus nicht ableiten.
- **Fehlerursache ist eher Grösse als Verschmelzung:** Der grösste Fehler (Bild 14665, 107 statt 73) ist eine Mischplatte
  mit vielen winzigen Kolonien (ca. 5 px bei 1024 px) neben grossen; diese übersieht YOLO, E16 ebenso (79). Auf der Platte
  mit den am stärksten überlappenden Annotationen (Bild 15009, kleine Kolonien auf grossen) zählt YOLO 34 von 47,
  E16 nur 16. Detektion trennt überlappende Kolonien also besser als erwartet; ihr Limit ist die Auflösung.
- **Mischplatten und *B. subtilis*** bleiben für alle Modelle am schwierigsten (unregelmässige, ausfransende Kolonien,
  verschiedene Grössen auf einer Platte); der Abstand zwischen den Modellen bleibt dort aber erhalten.
- **Praktisch:** Detektion liefert neben der Zahl die Positionen, also eine überprüfbare Zählung: Eine Laborantin kann
  die Boxen ansehen und einzelne Fehler korrigieren. Die Lernkurven zeigen: Schon nach einer Epoche liegt mAP50 bei 0.95;
  danach steigt vor allem die Lokalisierungsgenauigkeit (mAP50-95), der Val-Box-Loss flacht ab Epoche 15 ab, während
  der Train-Loss weiter sinkt (beginnende Überanpassung, aber ohne Einbruch der Val-Metriken).

## Grenzen

- **Kein Testset:** Alle Zahlen sind Val-Zahlen. Das YOLO-Checkpoint (nach mAP, nicht nach MAE) und die Schwelle
  (cross-fitted über Schalen-Hälften) sind Val-Entscheidungen; E16 wurde ebenfalls auf Val ausgewählt. Der Vergleich ist
  deshalb fair, aber nicht mit der finalen Test-MAE von E16 (0.99) vergleichbar. Der finale Test bleibt abgeschlossen.
- **Ein Seed, nicht bitgenau reproduzierbar:** Seed 42 und `deterministic=True` gesetzt, aber PyTorch meldet auf MPS eine
  nicht deterministische Operation (`index_put_with_accumulate`). Keine Wiederholung mit weiteren Seeds (Zeit).
- **Ungleiche Labels:** YOLO braucht eine Box pro Kolonie, die Regressionsmodelle nur die Zahl. Der Vorsprung ist
  zum Teil der Vorsprung der reicheren Annotation; für neue Datensätze ist Box-Annotation viel teurer.
- **Nur lower-res-Subset** (Industriekamera, grosse Kolonien) und nur YOLO26n bei 1024 px. Ob die Detektion auf
  anderen Kameras (dark-Subset, Makrai-Smartphone-Fotos) ähnlich robust ist, wurde nicht geprüft; die Cross-Domain-Befunde
  der Hauptexperimente lassen dort einen grossen Einbruch erwarten.
- **Dichte Platten:** n = 3 über 100 Kolonien; die Aussage zu dichten Platten bleibt offen.
- **Zählt die Annotation nach:** Wo die AGAR-Annotation selbst Kolonien unterschiedlich aufteilt (verschachtelte Boxen in
  grossen Kolonien, siehe `examples.png` unten links), lernt YOLO diese Konvention mit.

## Reproduzieren

```bash
uv venv ~/.venvs/cfu-yolo --python 3.12 && VIRTUAL_ENV=~/.venvs/cfu-yolo uv pip install ultralytics==8.4.253 pandas matplotlib
~/.venvs/cfu-yolo/bin/python scripts/extra/yolo_dataset.py            # Symlinks + Labels, nur train/val
~/.venvs/cfu-yolo/bin/python scripts/extra/yolo_train.py --model yolo26n.pt --epochs 30 --batch 4 --workers 2 --name yolo26n_1024
~/.venvs/cfu-yolo/bin/python scripts/extra/yolo_evaluate.py --run yolo26n_1024
```

Gewichte und Ultralytics-Ausgaben liegen ausserhalb von Git (`data/prepared/yolo_runs/yolo26n_1024/`).
