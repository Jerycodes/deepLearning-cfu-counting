# Auftrag und Bewertung (aus den Modul-Unterlagen, Stand Oktober 2026)

Quellen: Folien Woche 1 (Organisatorisches), Woche 2 (Rahmenbedingungen Projekt), PDF «Projektbewertung Deep Learning HS 2026»,
«Vorschläge Projektthemen HS 2026», Moodle-Beschreibung «Upload Projekt – 18.12.2026, 12 Uhr».
Das separate Dokument «Projektvorgaben» (Notebook-Struktur) von Moodle ist noch nicht eingearbeitet –
sobald es vorliegt, Struktur des Notebooks damit abgleichen.

## Rahmen

- Gruppenarbeit à 2–3 Personen, 30 % der Modulnote (70 % schriftliche Prüfung).
- Ziel laut Dozent: «Durch die beschränkten Rechenressourcen ist das Ziel nicht, die bestmögliche Genauigkeit zu
  erreichen, sondern Einflüsse verschiedener Faktoren zu testen und Einblicke in Modellentscheidungen zu gewinnen.»
- Fokus: realer Datensatz, passende Verlustfunktion, sinnvolle Metriken, **wo macht das System Fehler und warum?**
- Rechenbudget: kostenlose Colab-GPU, wenige Stunden; Teilauswahl grosser Datensätze erlaubt und erwünscht;
  Zwischenresultate speichern; «wer drei Varianten vergleicht, trainiert dreimal».
- Eigener Datensatz (AGAR ist nicht auf der Vorschlagsliste) nur nach Rücksprache mit dem Dozenten (Y. Suter) –
  Peer-Feedback Projektmethoden am 21.10.2026.

## Abgabe (23.12.2026, 12:00, Moodle – vom Dozenten vom ursprünglich 18.12.2026 verschoben)

- Jupyter/Colab-Notebook «mit vorgegebener Struktur», Outputs stehen lassen (oder Plots in ein Dokument).
- **Experimentierjournal** direkt im Notebook (bei uns: `experiments/JOURNAL.md`, wird im Notebook angezeigt).
- GitHub-Link oder Colab-Link erlaubt; Repo muss **öffentlich** und für den Dozenten zugänglich sein.
- Es reicht, wenn ein Gruppenmitglied abgibt.

## Inhalt des Experimentierjournals (Folie «Abgabe», Woche 2) → wo im Repo

| Verlangt | Im Repo |
|---|---|
| Beschreibung des Datensatzes inkl. Verteilungen | `docs/02_datensatz_agar.md`, Notebook Teil 2, `data/index/` |
| Train/Val/Test-Split vorhanden? Sonst selber, ggf. stratifiziert nach Untergruppen | `docs/03_split_strategie.md`, `data/splits/*_report.md`, Notebook Teil 3 |
| Begründete Wahl der Metriken | `src/cfu/metrics.py` (Docstring), Notebook Teil 4 |
| Data-Augmentations-Strategie | `src/cfu/data/dataset.py`, Notebook Teil 5, Experimente E03/E12 |
| Sinnvolle Loss-Funktion | `src/cfu/engine.py`, Notebook Teil 6, Experimente E06/E07 |
| Auswahl eines existierenden Netzes | ResNet18 (`src/cfu/models/resnet_reg.py`), E00/E04/E05 |
| Design eines eigenen Netzes | SmallCNN (`src/cfu/models/small_cnn.py`), E08 |
| Analyse der Performance | `experiments/results.csv`, `RESULTS.md`, Notebook Teil 9 |
| Einfluss verschiedener Parameter | Experimente E02–E11, Notebook Teil 10 |
| Beispiele, wo das Netz danebenliegt, mit Gründen | `val_predictions.csv` je Lauf, `cfu.analysis`, Notebook Teil 11 |
| Bonus: welche Bildbereiche berücksichtigt das Netz | `src/cfu/explain.py` (Grad-CAM), Notebook Teil 13 |

## Bewertungsraster (PDF «Projektbewertung Deep Learning HS 2026», Moodle) → Abdeckung

Abgeglichen am 15.12.2026 mit dem offiziellen PDF (vorher nur aus den Folien Woche 2). Total 105 Punkte (inkl. 5 Bonus).

| # | Kriterium (Wortlaut PDF) | Pkt. | Abdeckung im Projekt |
|---|---|---|---|
| 1 | Datensatzanalyse: Beschreibung, Klassenverteilung, Visualisierung, Diskussion von Imbalancen | 15 | Notebook Teil 2, `docs/02`: count_class, Subsets, Spezies, Dichteklassen, Kolonie-Grösse, Beispielbilder; Imbalancen (rechtsschiefe Zahl, seltene *B. subtilis*, Mischkulturen) mit Folgen (log1p, Stratifizierung) |
| 2 | Datenaufbereitung & Splitting: Stratified Split, Begründung der Aufteilung, Berücksichtigung von Untergruppen | 10 | Teil 3, `docs/03`: Schalen-Gruppen (Leakage), stratifiziert nach Subset × Spezies × Dichteklasse, Chi²/KS, Vergleich mit offiziellem Split (E01) |
| 3 | Wahl & Begründung der Metriken: sinnvolle Metriken, Begründung bzgl. Ziel (Sensitivität, Spezifität, etc.) | 10 | Teil 4, `metrics.py`: MAE, RMSE, sMAPE, R², Bias, acc@3, pro Dichteklasse; Sensitivität/Spezifität für «leer?» und «zählbarer Bereich 25–250», Precision/Recall pro Dichteklasse |
| 4 | Data Augmentation Strategie: Auswahl geeigneter Methoden, Begründung, Umsetzung im Code | 10 | Teil 5, `data/dataset.py`: Flips, Drehungen, Farbjitter, keine Crops (label-erhaltend); E03, E12 |
| 5 | Wahl der Lossfunktion: passende Lossfunktion mit kurzer Begründung | 5 | Teil 6: L1 auf log1p; E06 (MSE), E07 (rohe Zahl); `DensityLoss` für die Dichtekarte |
| 6 | Modellwahl / Baseline-Netzwerk: Wahl und Begründung eines bestehenden Modells (ResNet, etc.) | 10 | Teil 7: ResNet18 (ImageNet); Varianten E04 (scratch), E05 (nur Kopf), E13 (ResNet34/50) |
| 7 | Eigenes Modell-Design: Aufbau & Begründung eines eigenen Netzwerks | 15 | Teil 7: SmallCNN (E08) und Dichtekarten-Netz (E14/E16, aus der Fehleranalyse abgeleitet) |
| 8 | Performanceanalyse & Vergleich: quantitativer Vergleich, Trainingskurven, Interpretation | 10 | Teil 9, `RESULTS.md`: gepaarter Bootstrap, Seed-Streuung, Lernkurven, Interpretation |
| 9 | Parameterstudien & Experimente: Variation von Parametern (LR, Batchgrösse, etc.), Analyse der Effekte | 10 | Teil 10: Auflösung, Augmentation, Loss, Ziel, Lernrate (E09), Backbone, Subsets. **Batchgrösse (E17): 16 / 32 / 64 am 15./16.12. auf Mac Studio (3 Seeds) und MacBook gerechnet – kein messbarer Effekt (Teil 10)** |
| 10 | Fehleranalyse: Beispiele von Fehlklassifikationen, Diskussion möglicher Ursachen | 5 | Teil 11: schlechteste Bilder, Fehler nach Dichte/Spezies, Ursache am Bild geprüft, Konfusionsmatrix der Dichteklassen |
| 11 | Bonus: Explainability / Visualisierung (optional, z.B. Grad-CAM) | 5 | Teil 13: Grad-CAM der Baseline, Dichtekarten von E16 |

**Ergebnis des Abgleichs:** Gegenüber der bisherigen Liste neu bzw. präziser im PDF: Punktgewichte (Datensatzanalyse und
eigenes Modell je 15), «Sensitivität, Spezifität» bei den Metriken (abgedeckt), «Umsetzung im Code» bei der Augmentation
(abgedeckt), «Batchgrösse» als Beispiel bei den Parameterstudien (**E17 durchgeführt am 15./16.12.; weitere Faktorstudien sind bereits durchgeführt**), «Trainingskurven» beim Vergleich (abgedeckt).

## Anspruch: Note 6 – was über «alles abgedeckt» hinausgeht

Abdeckung der 11 Punkte ist die Pflicht. Die Höchstnote entscheidet sich an der Tiefe, nicht an der Zahl der Läufe:

1. **Jedes Experiment mit Hypothese vorher und Interpretation nachher** – nicht «MAE 3.1 vs. 3.4», sondern *warum*,
   belegt mit Lernkurven, Fehlern pro Dichteklasse und Beispielbildern.
2. **Statistische Sorgfalt:** Seed-Wiederholung der Baseline (Schwankung kennen, bevor man Effekte behauptet),
   Effektgrössen statt nur p-Werte, Vergleiche immer auf demselben Split.
3. **Der Leakage-Befund** (Mehrfach-Fotos derselben Schale, E01 als Messung des Effekts) – eigene Erkenntnis über
   den Datensatz, die über das Paper hinausgeht. Sauber dokumentieren und im Notebook zeigen.
4. **Fehleranalyse mit Ursachen:** wo das Modell scheitert (dichte Platten, Mischkulturen, Unterzählung) und was
   daraus folgt (Auflösung, Zielvariable, Loss) – und mindestens ein Experiment, das die vermutete Ursache testet.
5. **Generalisierung ehrlich messen:** einmaliger Test, Cross-Domain (dark), externer Datensatz (Makrai) –
   inklusive dem, was nicht funktioniert.
6. **Bonus Grad-CAM mit Aussage:** schaut das Netz auf Kolonien oder auf Rand/Aufdruck? Mit Beispielen.
7. **Lesbarkeit:** Notebook führt den Leser durch die Geschichte (Daten → Split → Baseline → Faktoren → Fehler →
   Generalisierung → Fazit); Journal und Repo sind der Beleg. Grenzen und offene Fragen benennen.
