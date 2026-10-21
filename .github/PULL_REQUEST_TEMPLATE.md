## Experiment

- Name / Config: `E.._...`
- Hypothese (aus der Config):
- Resultat (Val): MAE … · sMAPE … · R² … (Baseline: MAE …)
- Interpretation im Journal ergänzt: [ ] ja

## Checkliste

- [ ] `configs/experiments/<NAME>.yaml` mit Hypothese, Autor, Datum
- [ ] `experiments/runs/<NAME>/` (config, history, summary, val_predictions, plots) – ohne Checkpoint
- [ ] `experiments/results.csv` enthält die Zeile, `experiments/RESULTS.md` aktualisiert
- [ ] Split-Datei unverändert, Testset nicht angefasst
