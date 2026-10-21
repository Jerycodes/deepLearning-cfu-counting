# Auftrag und Bewertung (aus den Modul-Unterlagen, Stand Oktober 2026)

Quellen: Folien Woche 1 (Organisatorisches), Woche 2 (Rahmenbedingungen Projekt, Bewertungsraster),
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

## Abgabe (18.12.2026, 12:00, Moodle)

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

## Bewertungsraster (Folien Woche 2) → Abdeckung

| # | Kriterium | Abdeckung |
|---|---|---|
| 1 | Datensatzanalyse: Beschreibung, Verteilungen, Visualisierung, Imbalancen | Index + Statistik (Klassen, Subsets, Spezies, Dichte, Kolonie-Grösse, Mischkulturen) |
| 2 | Datenaufbereitung & Splitting: stratifiziert, begründet, Untergruppen | Schalen-Gruppen (Leakage-Befund), gruppierter stratifizierter Split, Tests, Vergleich mit offiziellem Split |
| 3 | Wahl & Begründung der Metriken | MAE (Haupt), RMSE, sMAPE, R², Bias, acc@3, MAE pro Dichteklasse, Konfusionsmatrix Dichteklassen |
| 4 | Data-Augmentation-Strategie | label-erhaltend (Flips, Drehungen, Farbjitter), keine Crops; Experiment E03 |
| 5 | Wahl der Loss-Funktion | L1 auf log1p-Ziel; Vergleich MSE (E06), Zielvariable (E07) |
| 6 | Modellwahl / Baseline | ResNet18 vortrainiert, Begründung in E00; Varianten E04 (scratch), E05 (Kopf) |
| 7 | Eigenes Modell-Design | SmallCNN (E08) mit Begründung |
| 8 | Performanceanalyse & Vergleich | results.csv, Lernkurven, Vorhersage-vs-Wahrheit |
| 9 | Parameterstudien & Experimente | E02 (Auflösung), E09 (Lernrate), E03, E06, E07, E10/E11 (Subsets) |
| 10 | Fehleranalyse | schlechteste Bilder, Fehler nach Dichte/Spezies/Hintergrund, Leakage-Effekt (E01) |
| 11 | Bonus Explainability | Grad-CAM |
