# Resultate aller Läufe (Validierung)

Automatisch aus `results.csv` erzeugt – nicht von Hand bearbeiten. Sortiert nach Val-MAE (Kolonien).

Bester Lauf: **E00_baseline** mit MAE 1.48

| run | arch | pretrained | freeze_backbone | input_size | target | loss | augment | lr | batch_size | best_epoch | epochs_run | val_mae | val_rmse | val_smape | val_r2 | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E00_baseline | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 17 | 20 | 1.482 | 3.290 | 14.193 | 0.971 | 23.300 |
| E02_res224 | resnet18 | True | False | 224 | log1p | l1 | True | 0.000 | 32 | 19 | 20 | 1.647 | 3.865 | 19.246 | 0.960 | 18.800 |
