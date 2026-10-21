# Zusammenarbeit im Team

## Branch-Modell

```
main                 abgabefähiger Stand – nur per Pull Request aus dev, nach Meilensteinen (z.B. wöchentlich)
dev                  Integrations-Branch – hier landen fertige Experimente und Code-Änderungen zuerst
exp/E03_no_augment   ein Branch pro Experiment (Config + Run-Ordner + Journal-Eintrag) → Pull Request nach dev
feat/gradcam         Code-Änderungen (Modell, Metrik, Skript) → Pull Request nach dev
fix/split-check      Bugfixes → Pull Request nach dev
<name>/sandbox       persönlicher Spielplatz zum Ausprobieren – wird nie gemerged, darf kaputt sein
```

Regeln:
- Niemand committet direkt auf `main` (auf GitHub geschützt: nur Pull Requests). `dev` ist der Standard-Branch.
- Ein Experiment = ein Branch = ein Pull Request. Der PR enthält Config, Run-Ordner (ohne Checkpoint), die Zeile in
  `results.csv` und den Journal-Eintrag **mit Interpretation**. Die PR-Vorlage listet das als Checkliste.
- Jemand anderes schaut kurz drauf (Hypothese nachvollziehbar? Zahlen plausibel? Testset unberührt?), dann Merge.
- Pull Requests lösen automatisch die Tests aus (`.github/workflows/tests.yml`, synthetisches Mini-AGAR, ~3 Minuten).
- Sandbox-Branches sind frei: dort darf man alles ausprobieren. Was bleiben soll, wird in einen `exp/`- oder
  `feat/`-Branch übernommen (cherry-pick oder neu committen).

Typischer Ablauf:

```bash
git switch dev && git pull                      # aktuellen Stand holen
git switch -c exp/E03_no_augment                # eigener Branch
python scripts/new_experiment.py --name E03_no_augment --base E00_baseline --set data.augment=false --author <Name> --why "..."
python -m cfu.train --config E03_no_augment     # (Colab) – Run-Ordner, results.csv, Journal-Eintrag
# Interpretation ins Journal, dann:
python scripts/results_table.py
git add configs experiments && git commit -m "E03: ohne Augmentation – Val-MAE 3.8 (Baseline 3.1)"
git push -u origin exp/E03_no_augment           # → auf GitHub «Compare & pull request» nach dev
```

Aus Colab heraus: Branch dort erstellen und pushen (Token, siehe `docs/05_colab_workflow.md`) – oder den Ordner
`experiments/` herunterladen und lokal auf dem Branch committen.

## Merge-Konflikte in results.csv und Journal

Zwei Experimente gleichzeitig → beide hängen Zeilen an `experiments/results.csv` und Einträge an `JOURNAL.md`.
Dafür ist in `.gitattributes` die Merge-Strategie `union` gesetzt: Git behält beim Merge **beide** Seiten, statt einen
Konflikt zu melden. Falls doch einmal ein Konflikt erscheint: beide Zeilen/Einträge behalten – jede Zeile ist ein Lauf.
`experiments/RESULTS.md` nicht von Hand lösen, sondern neu erzeugen: `python scripts/results_table.py`.

## Commits

- Nachricht nennt das Experiment und die Kernzahl: `E12: Drehung 180° – Val-MAE 2.9 (Baseline 3.1)`.
- Immer committen: `configs/experiments/*.yaml`, `experiments/JOURNAL.md`, `experiments/results.csv`,
  `experiments/runs/<NAME>/` inkl. `report.html` (ohne `checkpoints/`, per .gitignore ausgeschlossen).
- Nie committen: Bilder, ZIPs, Checkpoints, `configs/paths.local.yaml`.

## Namen

- Experimente `E<Nr>_<faktor>`, Nummern aus dem Plan im Journal; neue Nummern fortlaufend vergeben (E12, E13 …).
- Ein Run-Name existiert nur einmal. Wiederholung mit anderem Seed: `E00_baseline_s7`.

## Regeln, die nie gebrochen werden

- Das Testset (`split = test` in `data/splits/grouped_v1.csv`) wird bis zum Schluss nicht ausgewertet.
  `cfu.evaluate --split test --final` protokolliert jede Auswertung in `experiments/final_test/` – für alle sichtbar.
- Split-Dateien werden nicht verändert. Ein neuer Split bekommt eine neue Version (`grouped_v2`), und alle Vergleiche
  müssen auf derselben Version laufen.
- Keine Resultate überschreiben: `cfu.train` verweigert einen abgeschlossenen Run-Namen (`--overwrite` nur bewusst).

## GitHub-Einstellungen (einmalig, Jeremy)

1. Settings → General → Default branch → `dev` (damit Pull Requests standardmässig nach dev gehen).
2. Settings → Branches → Add branch ruleset für `main`: «Require a pull request before merging»,
   «Require status checks to pass» → `tests`. Optional dasselbe für `dev` ohne Review-Pflicht.
3. Settings → Collaborators → Gruppenmitglieder mit Schreibrecht.
