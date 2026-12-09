# Resultate aller Läufe (Validierung)

Automatisch aus `results.csv` erzeugt. Sortiert nach Val-MAE.

| run | arch | pretrained | freeze_backbone | input_size | target | loss | augment | lr | batch_size | best_epoch | epochs_run | val_mae | val_rmse | val_smape | val_r2 | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E00_baseline | resnet18 | True | False | 384 | log1p | l1 | True | 0.0003 | 32 | 17 | 20 | 1.482 | 3.29 | 14.19 | 0.9709 | 23.3 |
| E08_small_cnn | small_cnn | False | False | 384 | log1p | l1 | True | 0.001 | 32 | 6 | 14 | 3.301 | 6.428 | 35.26 | 0.8889 | 20.8 |
