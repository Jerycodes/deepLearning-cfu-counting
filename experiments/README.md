# experiments/

| Datei / Ordner | Was | Wer schreibt |
|---|---|---|
| `JOURNAL.md` | Experimentierjournal: Entscheide, Hypothesen, Resultate, Interpretationen | `cfu.train` (Fakten) + Mensch (Interpretation) |
| `results.csv` | eine Zeile pro Lauf mit allen Parametern und Val-Metriken – die Vergleichstabelle | `cfu.train` |
| `RESULTS.md` | lesbare Tabelle aus `results.csv` (`python scripts/results_table.py`) | Skript |
| `runs/<NAME>/` | pro Lauf: `config.yaml`, `history.csv`, `summary.json`, `val_predictions.csv`, `plots/` | `cfu.train` |
| `runs/<NAME>/checkpoints/` | `best.pt` – **nicht im Git** (zu gross), liegt zusätzlich unter `checkpoint_root` (Drive) | `cfu.train` |
| `final_test/` | einmalige Testset-Auswertungen (`cfu.evaluate --final`) mit Datum und Git-Commit | `cfu.evaluate` |

Workflow: `scripts/new_experiment.py` (Hypothese) → `python -m cfu.train --config <NAME>` → Interpretation im Journal
→ `git add experiments/ configs/` → Commit/Push. Details in `docs/04_experiment_protokoll.md`.
