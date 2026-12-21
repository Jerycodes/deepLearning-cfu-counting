# Experiment-Protokoll: wie wir experimentieren und festhalten

Ziel: Jedes Experiment ist **vor** dem Lauf begründet, **während** des Laufs vollständig aufgezeichnet und **nach**
dem Lauf interpretiert – und jede/r in der Gruppe kann jedes Resultat nachvollziehen und reproduzieren.

## Die drei Ebenen

| Ebene | Datei | Inhalt |
|---|---|---|
| Plan | `configs/experiments/<NAME>.yaml` | alle Parameter (nur Abweichungen vom Basis-Experiment), `hypothesis`, `author`, `created`, `based_on` |
| Aufzeichnung | `experiments/runs/<NAME>/` + `results.csv` | aufgelöste Config, pro Epoche Loss/Metriken, beste Epoche, Val-Vorhersagen pro Bild, Lernkurven, Git-Commit, Gerät, Dauer |
| Anschauen | `experiments/runs/<NAME>/report.html` | ein HTML-Report pro Lauf (automatisch): Kennzahlen, Lernkurven, Fehler nach Dichte/Spezies, Konfusionsmatrix, Precision/Recall, Beispielbilder, sortierbare Tabelle aller Vorhersagen, Journal-Eintrag – im Browser öffnen, keine Daten nötig |
| Erkenntnis | `experiments/JOURNAL.md` | automatischer Faktenblock + menschliche Interpretation + nächster Schritt |

## Ablauf

```bash
# 1) Hypothese -> Config + Journal-Eintrag "geplant"
python scripts/new_experiment.py --name E03_no_augment --base E00_baseline --set data.augment=false \
    --author Jeremy --why "Ohne Augmentation Overfitting: Val-MAE steigt, Train-Loss sinkt schneller."

# 2) Training (Colab GPU). Schreibt runs/E03_no_augment/, results.csv und ersetzt den Journal-Eintrag durch die Fakten
python -m cfu.train --config E03_no_augment

# 3) Report anschauen (experiments/runs/E03_no_augment/report.html im Browser), Interpretation ins Journal
#    (Hypothese bestätigt? Lernkurven? Fehler wo?), Report und Tabelle aktualisieren, committen
python scripts/run_report.py --run E03_no_augment
python scripts/results_table.py
git add configs experiments && git commit -m "E03: ohne Augmentation – MAE 3.8 (Baseline 3.1)" && git push
```

Schnelle Varianten ohne eigene Config (für Vorab-Tests): `python -m cfu.train --config E00_baseline --name E00_try --set train.epochs=3`.
Pipeline prüfen ohne GPU-Zeit: `python -m cfu.train --config E00_baseline --smoke`.

## Was ein Experiment vollständig macht («Definition of Done»)

1. Config mit Hypothese im Repo.
2. Run-Ordner mit `history.csv`, `summary.json`, `val_predictions.csv`, `plots/`, `report.html` im Repo (Checkpoint auf Drive).
3. Zeile in `results.csv`.
4. Journal-Eintrag mit Interpretation **und** nächstem Schritt.
5. Vergleich mit der Baseline in einem Satz (besser/schlechter, um wie viel, bei welchen Dichten).

## Vergleichbarkeit

- Gleicher Split (`grouped_v1`), gleicher Seed (42), gleiche Val-Metrik (MAE in Kolonien) – nur **ein** Faktor pro Experiment ändern.
- Zufallsschwankung einschätzen: Baseline einmal mit anderem Seed wiederholen (`--set train.seed=7 --name E00_baseline_s7`).
  Unterschiede zwischen Experimenten, die kleiner sind als die Seed-Schwankung, sind kein Effekt.
- Lernkurven immer anschauen (Overfitting? zu kurz trainiert?), nicht nur die Endzahl.

## Weights & Biases (optional)

`tracking.wandb: true` in der Config (oder `--set tracking.wandb=true`) und `WANDB_API_KEY` als Umgebungsvariable
(Colab: `os.environ["WANDB_API_KEY"] = ...` oder Colab-Secret). Dann erscheinen Lernkurven und Config zusätzlich im
W&B-Projekt `cfu-counting`. Ohne Key läuft alles weiter, nur git-basiert. W&B ersetzt das Journal nicht – die
Interpretation steht im Repo.

## Metriken (Kurzfassung, Details `src/cfu/metrics.py`)

MAE (Hauptmetrik, Kolonien), RMSE, sMAPE (relativ, fair über Dichten), R², Bias (Über-/Unterzählen),
acc@3 (|Fehler| ≤ max(3, 10 %)), MAE pro Dichteklasse, Konfusionsmatrix der Dichteklassen.
Trivialer Vergleichswert: «immer Median der Trainingsdaten» → MAE ≈ 12 (lowres).
