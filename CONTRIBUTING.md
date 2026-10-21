# Zusammenarbeit im Team

## Branches und Commits

- `main` enthält nur Läufe, die im Journal interpretiert sind. Experimentieren auf einem Branch `exp/E12_rot180`,
  dann Pull Request (Vorlage wird automatisch eingefügt) – die anderen schauen kurz drauf, dann Merge.
- Commit-Nachricht nennt das Experiment und die Kernzahl: `E12: Drehung 180° – Val-MAE 2.9 (Baseline 3.1)`.
- Immer committen: `configs/experiments/*.yaml`, `experiments/JOURNAL.md`, `experiments/results.csv`,
  `experiments/runs/<NAME>/` (ohne `checkpoints/`, das ist per .gitignore ausgeschlossen).
- Nie committen: Bilder, ZIPs, Checkpoints, `configs/paths.local.yaml`.

## Experimente

1. Hypothese formulieren: `python scripts/new_experiment.py --name E.. --base E00_baseline --set ... --why "..."`.
2. Trainieren: `python -m cfu.train --config E..` (Colab mit GPU, siehe `docs/05_colab_workflow.md`).
3. Journal ergänzen: Interpretation + nächster Schritt in `experiments/JOURNAL.md`.
4. `python scripts/results_table.py` → `experiments/RESULTS.md` aktualisieren, committen, pushen.
5. Vor einem Lauf `git pull`, damit `results.csv` und das Journal nicht kollidieren. Bei Merge-Konflikten in
   `results.csv`: beide Zeilen behalten (jede Zeile = ein Lauf). Im Journal: beide Einträge behalten.

## Namen

- Experimente `E<Nr>_<faktor>`, Nummern aus dem Plan im Journal; neue Nummern fortlaufend vergeben (E12, E13 …).
- Ein Run-Name darf nur einmal existieren. Wiederholung mit anderem Seed: `E00_baseline_s7`.

## Regeln, die nie gebrochen werden

- Das Testset (`split = test` in `data/splits/grouped_v1.csv`) wird bis zum Schluss nicht ausgewertet.
  `cfu.evaluate --split test --final` protokolliert jede Auswertung in `experiments/final_test/` – für alle sichtbar.
- Split-Dateien werden nicht verändert. Braucht es einen neuen Split, bekommt er eine neue Version (`grouped_v2`)
  und alle Vergleiche müssen auf derselben Version laufen.
- Keine Resultate überschreiben: `cfu.train` verweigert einen bestehenden Run-Namen (`overwrite: true` nur bewusst).
