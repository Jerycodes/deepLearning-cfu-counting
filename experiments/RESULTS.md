# Resultate aller Läufe (Validierung)

Automatisch aus `results.csv` erzeugt – nicht von Hand bearbeiten. Sortiert nach Val-MAE (Kolonien).

Bester Lauf: **E16_density_r50_s7** mit MAE 0.99

| run | arch | pretrained | freeze_backbone | input_size | target | loss | augment | lr | batch_size | best_epoch | epochs_run | val_mae | val_rmse | val_smape | val_r2 | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E16_density_r50_s7 | resnet50_density | True | False | 384 | density | density | True | 0.000 | 32 | 20 | 20 | 0.991 | 2.740 | 11.071 | 0.980 | 1.700 |
| E16_density_r50 | resnet50_density | True | False | 384 | density | density | True | 0.000 | 32 | 20 | 20 | 1.015 | 2.691 | 14.889 | 0.980 | 1.800 |
| E13_resnet50 | resnet50 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 20 | 20 | 1.193 | 2.603 | 11.971 | 0.982 | 1.800 |
| E14_density | resnet18_density | True | False | 384 | density | density | True | 0.000 | 32 | 20 | 20 | 1.196 | 3.162 | 14.837 | 0.973 | 1.500 |
| E14_density_s7 | resnet18_density | True | False | 384 | density | density | True | 0.000 | 32 | 20 | 20 | 1.198 | 3.076 | 14.646 | 0.975 | 1.500 |
| E14_density_s123 | resnet18_density | True | False | 384 | density | density | True | 0.000 | 32 | 20 | 20 | 1.214 | 3.131 | 15.128 | 0.974 | 1.500 |
| E13_resnet50_s123 | resnet50 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 20 | 20 | 1.312 | 2.916 | 11.407 | 0.977 | 1.800 |
| E13_resnet34 | resnet34 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 19 | 20 | 1.351 | 3.072 | 18.051 | 0.975 | 1.500 |
| E02_res512_s7 | resnet18 | True | False | 512 | log1p | l1 | True | 0.000 | 32 | 19 | 20 | 1.356 | 2.915 | 16.097 | 0.977 | 2.000 |
| E06_loss_mse | resnet18 | True | False | 384 | log1p | mse | True | 0.000 | 32 | 20 | 20 | 1.422 | 2.967 | 15.534 | 0.976 | 1.400 |
| E15_mse_res512 | resnet18 | True | False | 512 | log1p | mse | True | 0.000 | 32 | 17 | 20 | 1.431 | 3.339 | 17.213 | 0.970 | 2.000 |
| E13_resnet50_s7 | resnet50 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 17 | 20 | 1.451 | 3.064 | 13.293 | 0.975 | 1.800 |
| E06_loss_mse_s7 | resnet18 | True | False | 384 | log1p | mse | True | 0.000 | 32 | 19 | 20 | 1.461 | 3.064 | 17.335 | 0.975 | 1.500 |
| E12_jitter04 | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 18 | 20 | 1.474 | 3.344 | 13.825 | 0.970 | 1.400 |
| E16_density_r50_s123 | resnet50_density | True | False | 384 | density | density | True | 0.000 | 32 | 7 | 13 | 1.481 | 3.485 | 17.117 | 0.967 | 1.100 |
| E00_baseline | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 17 | 20 | 1.482 | 3.290 | 14.193 | 0.971 | 23.300 |
| E06_loss_mse_s123 | resnet18 | True | False | 384 | log1p | mse | True | 0.000 | 32 | 20 | 20 | 1.484 | 3.089 | 16.681 | 0.974 | 1.500 |
| E01_paper_split | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 19 | 20 | 1.494 | 3.599 | 9.109 | 0.968 | 1.700 |
| E02_res512 | resnet18 | True | False | 512 | log1p | l1 | True | 0.000 | 32 | 18 | 20 | 1.496 | 3.474 | 19.820 | 0.968 | 2.000 |
| E00_baseline_s7 | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 18 | 20 | 1.499 | 3.626 | 20.226 | 0.965 | 1.500 |
| E00_baseline_cscs | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 20 | 20 | 1.505 | 3.553 | 13.875 | 0.966 | 1.500 |
| E00_baseline_s123 | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 17 | 20 | 1.508 | 3.273 | 16.816 | 0.971 | 1.500 |
| E09_lr_1e-3 | resnet18 | True | False | 384 | log1p | l1 | True | 0.001 | 32 | 20 | 20 | 1.628 | 3.906 | 16.291 | 0.959 | 1.400 |
| E09_lr_1e-4 | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 18 | 20 | 1.661 | 3.697 | 15.593 | 0.963 | 1.400 |
| E02_res224_cscs | resnet18 | True | False | 224 | log1p | l1 | True | 0.000 | 32 | 19 | 20 | 1.699 | 4.179 | 16.343 | 0.953 | 0.900 |
| E07_target_count | resnet18 | True | False | 384 | count | l1 | True | 0.000 | 32 | 3 | 9 | 1.969 | 4.312 | 27.066 | 0.950 | 0.700 |
| E02_res512_s123 | resnet18 | True | False | 512 | log1p | l1 | True | 0.000 | 32 | 5 | 11 | 1.982 | 4.415 | 24.320 | 0.948 | 1.200 |
| E04_scratch | resnet18 | False | False | 384 | log1p | l1 | True | 0.001 | 32 | 20 | 20 | 2.191 | 4.836 | 26.333 | 0.937 | 1.500 |
| E03_no_augment | resnet18 | True | False | 384 | log1p | l1 | False | 0.000 | 32 | 3 | 9 | 2.194 | 4.569 | 26.542 | 0.944 | 0.500 |
| E11_lowres_dark | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 12 | 15 | 2.353 | 8.468 | 17.654 | 0.941 | 2.400 |
| E10_dark | resnet18 | True | False | 384 | log1p | l1 | True | 0.000 | 32 | 20 | 20 | 2.578 | 7.743 | 11.850 | 0.969 | 2.000 |
| E08_small_cnn | small_cnn | False | False | 384 | log1p | l1 | True | 0.001 | 32 | 7 | 15 | 3.337 | 6.861 | 30.185 | 0.874 | 1.500 |
| E05_head_only | resnet18 | True | True | 384 | log1p | l1 | True | 0.001 | 32 | 20 | 20 | 4.179 | 8.576 | 37.669 | 0.802 | 1.400 |
