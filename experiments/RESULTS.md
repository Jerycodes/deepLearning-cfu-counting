# Resultate aller Läufe (Validierung)

Automatisch aus `results.csv` erzeugt – nicht von Hand bearbeiten. Smoke-Läufe (Pipeline-Tests) ausgeblendet.

**Finales Modell: `E16_density_r50`** (Seed 42, Val-MAE 1.02) – vor dem Test nur anhand von Val festgelegt, nicht der beste Seed. Testresultat: `experiments/final_test/`.

## A) Hauptvergleich – Split `grouped_v1.csv`, Subset lower-res (Val n=621), sortiert nach Val-MAE

Läufe mit Endung `_s7`/`_s123` sind Seed-Wiederholungen; einzelne gute Seeds sind kein Effekt (siehe B).

| run | arch | pretrained | freeze_backbone | input_size | target | loss | augment | lr | batch_size | best_epoch | epochs_run | val_mae | val_rmse | val_smape | val_r2 | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E16_density_r50_studio | resnet50_density | True | False | 384 | density | density | True | 3e-04 | 32 | 20 | 20 | 0.987 | 2.745 | 15.116 | 0.980 | 7.300 |
| E16_density_r50_s7 | resnet50_density | True | False | 384 | density | density | True | 3e-04 | 32 | 20 | 20 | 0.991 | 2.740 | 11.071 | 0.980 | 1.700 |
| E16_density_r50 | resnet50_density | True | False | 384 | density | density | True | 3e-04 | 32 | 20 | 20 | 1.015 | 2.691 | 14.889 | 0.980 | 1.800 |
| E13_resnet50 | resnet50 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 20 | 20 | 1.193 | 2.603 | 11.971 | 0.982 | 1.800 |
| E14_density | resnet18_density | True | False | 384 | density | density | True | 3e-04 | 32 | 20 | 20 | 1.196 | 3.162 | 14.837 | 0.973 | 1.500 |
| E14_density_s7 | resnet18_density | True | False | 384 | density | density | True | 3e-04 | 32 | 20 | 20 | 1.198 | 3.076 | 14.646 | 0.975 | 1.500 |
| E14_density_s123 | resnet18_density | True | False | 384 | density | density | True | 3e-04 | 32 | 20 | 20 | 1.214 | 3.131 | 15.128 | 0.974 | 1.500 |
| E13_resnet50_s123 | resnet50 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 20 | 20 | 1.312 | 2.916 | 11.407 | 0.977 | 1.800 |
| E13_resnet34 | resnet34 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 19 | 20 | 1.351 | 3.072 | 18.051 | 0.975 | 1.500 |
| E02_res512_s7 | resnet18 | True | False | 512 | log1p | l1 | True | 3e-04 | 32 | 19 | 20 | 1.356 | 2.915 | 16.097 | 0.977 | 2.000 |
| E06_loss_mse | resnet18 | True | False | 384 | log1p | mse | True | 3e-04 | 32 | 20 | 20 | 1.422 | 2.967 | 15.534 | 0.976 | 1.400 |
| E15_mse_res512 | resnet18 | True | False | 512 | log1p | mse | True | 3e-04 | 32 | 17 | 20 | 1.431 | 3.339 | 17.213 | 0.970 | 2.000 |
| E13_resnet50_s7 | resnet50 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 17 | 20 | 1.451 | 3.064 | 13.293 | 0.975 | 1.800 |
| E00_baseline_studio | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 20 | 20 | 1.451 | 3.330 | 13.923 | 0.970 | 6.300 |
| E06_loss_mse_s7 | resnet18 | True | False | 384 | log1p | mse | True | 3e-04 | 32 | 19 | 20 | 1.461 | 3.064 | 17.335 | 0.975 | 1.500 |
| E17_bs64_mps | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 64 | 17 | 20 | 1.468 | 3.192 | 20.657 | 0.973 | 18.600 |
| E12_jitter04 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 18 | 20 | 1.474 | 3.344 | 13.825 | 0.970 | 1.400 |
| E16_density_r50_s123 | resnet50_density | True | False | 384 | density | density | True | 3e-04 | 32 | 7 | 13 | 1.481 | 3.485 | 17.117 | 0.967 | 1.100 |
| E00_baseline | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 17 | 20 | 1.482 | 3.290 | 14.193 | 0.971 | 23.300 |
| E17_bs64_studio_s7 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 64 | 19 | 20 | 1.483 | 3.125 | 17.820 | 0.974 | 5.300 |
| E06_loss_mse_s123 | resnet18 | True | False | 384 | log1p | mse | True | 3e-04 | 32 | 20 | 20 | 1.484 | 3.089 | 16.681 | 0.974 | 1.500 |
| E17_bs64_studio | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 64 | 17 | 20 | 1.486 | 3.200 | 21.059 | 0.972 | 6.000 |
| E17_bs16_studio_s123 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 16 | 20 | 20 | 1.492 | 3.489 | 13.612 | 0.967 | 4.700 |
| E00_baseline_mps | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 20 | 20 | 1.492 | 3.536 | 11.932 | 0.966 | 18.200 |
| E02_res512 | resnet18 | True | False | 512 | log1p | l1 | True | 3e-04 | 32 | 18 | 20 | 1.496 | 3.474 | 19.820 | 0.968 | 2.000 |
| E00_baseline_s7 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 18 | 20 | 1.499 | 3.626 | 20.226 | 0.965 | 1.500 |
| E00_baseline_cscs | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 20 | 20 | 1.505 | 3.553 | 13.875 | 0.966 | 1.500 |
| E00_baseline_studio_s123 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 17 | 20 | 1.506 | 3.359 | 12.413 | 0.970 | 6.100 |
| E00_baseline_s123 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 17 | 20 | 1.508 | 3.273 | 16.816 | 0.971 | 1.500 |
| E17_bs16_studio_s7 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 16 | 19 | 20 | 1.534 | 3.335 | 19.247 | 0.970 | 6.900 |
| E17_bs16_mps | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 16 | 19 | 20 | 1.539 | 3.517 | 18.260 | 0.967 | 16.800 |
| E00_baseline_studio_s7 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 19 | 20 | 1.544 | 3.295 | 14.661 | 0.971 | 5.700 |
| E17_bs16_studio | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 16 | 15 | 20 | 1.584 | 3.907 | 14.475 | 0.959 | 7.500 |
| E17_bs64_studio_s123 | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 64 | 20 | 20 | 1.617 | 3.711 | 13.802 | 0.963 | 5.500 |
| E09_lr_1e-3 | resnet18 | True | False | 384 | log1p | l1 | True | 1e-03 | 32 | 20 | 20 | 1.628 | 3.906 | 16.291 | 0.959 | 1.400 |
| E02_res224 | resnet18 | True | False | 224 | log1p | l1 | True | 3e-04 | 32 | 19 | 20 | 1.647 | 3.865 | 19.246 | 0.960 | 18.800 |
| E09_lr_1e-4 | resnet18 | True | False | 384 | log1p | l1 | True | 1e-04 | 32 | 18 | 20 | 1.661 | 3.697 | 15.593 | 0.963 | 1.400 |
| E02_res224_cscs | resnet18 | True | False | 224 | log1p | l1 | True | 3e-04 | 32 | 19 | 20 | 1.699 | 4.179 | 16.343 | 0.953 | 0.900 |
| E07_target_count | resnet18 | True | False | 384 | count | l1 | True | 3e-04 | 32 | 3 | 9 | 1.969 | 4.312 | 27.066 | 0.950 | 0.700 |
| E02_res512_s123 | resnet18 | True | False | 512 | log1p | l1 | True | 3e-04 | 32 | 5 | 11 | 1.982 | 4.415 | 24.320 | 0.948 | 1.200 |
| E04_scratch | resnet18 | False | False | 384 | log1p | l1 | True | 1e-03 | 32 | 20 | 20 | 2.191 | 4.836 | 26.333 | 0.937 | 1.500 |
| E03_no_augment | resnet18 | True | False | 384 | log1p | l1 | False | 3e-04 | 32 | 3 | 9 | 2.194 | 4.569 | 26.542 | 0.944 | 0.500 |
| E08_small_cnn_katharina | small_cnn | False | False | 384 | log1p | l1 | True | 1e-03 | 32 | 6 | 14 | 3.301 | 6.428 | 35.256 | 0.889 | 20.800 |
| E08_small_cnn | small_cnn | False | False | 384 | log1p | l1 | True | 1e-03 | 32 | 7 | 15 | 3.337 | 6.861 | 30.185 | 0.874 | 1.500 |
| E05_head_only | resnet18 | True | True | 384 | log1p | l1 | True | 1e-03 | 32 | 20 | 20 | 4.179 | 8.576 | 37.669 | 0.802 | 1.400 |

## B) Seed-Streuung (Experimente mit mehreren Seeds)

Deskriptive Streuung weniger Seeds; daraus allein folgt kein Signifikanznachweis. Katharinas Zusatzläufe sind keine weiteren Seeds und werden nicht zusammengefasst.

| experiment | n_seeds | mae_mean | mae_sd | mae_min | mae_max |
|---|---|---|---|---|---|
| E16_density_r50 | 3 | 1.162 | 0.276 | 0.991 | 1.481 |
| E14_density | 3 | 1.203 | 0.010 | 1.196 | 1.214 |
| E13_resnet50 | 3 | 1.319 | 0.129 | 1.193 | 1.451 |
| E06_loss_mse | 3 | 1.455 | 0.031 | 1.422 | 1.484 |
| E00_baseline | 3 | 1.497 | 0.013 | 1.482 | 1.508 |
| E00_baseline_studio | 3 | 1.500 | 0.047 | 1.451 | 1.544 |
| E17_bs64_studio | 3 | 1.529 | 0.077 | 1.483 | 1.617 |
| E17_bs16_studio | 3 | 1.537 | 0.046 | 1.492 | 1.584 |
| E02_res512 | 3 | 1.612 | 0.329 | 1.356 | 1.982 |

## C) Andere Protokolle – nicht direkt mit A vergleichbar

E01: offizieller Paper-Split (mit Leakage). E10/E11: anderes bzw. gemischtes Val-Set (dark n=700, lower-res+dark n=1'321); Aufteilung pro Subset und Cross-Domain-Matrix im Journal. E18 (Spezies-Versuch): `E18_ecoli_rein` mit Val nur aus E.-coli-Reinkulturen und leeren Platten (n=128), `E18_ecoli_zaehler` mit Ziel = Zahl der E.-coli-Kolonien; Auswertung auf allen Platten im Notebook (Teil 11).

| run | split_file | subsets | arch | pretrained | freeze_backbone | input_size | target | loss | augment | lr | batch_size | best_epoch | epochs_run | val_mae | val_rmse | val_smape | val_r2 | minutes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E18_ecoli_zaehler_studio_s7 | grouped_v1.csv | lowres | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 18 | 20 | 0.601 | 1.621 | 132.452 | 0.985 | 3.100 |
| E18_ecoli_zaehler_studio_s123 | grouped_v1.csv | lowres | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 16 | 20 | 0.606 | 1.753 | 12.439 | 0.983 | 3.100 |
| E18_ecoli_zaehler_studio | grouped_v1.csv | lowres | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 11 | 17 | 0.700 | 1.870 | 124.904 | 0.980 | 3.300 |
| E18_ecoli_rein_studio_s123 | grouped_v1.csv | lowres | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 19 | 20 | 1.040 | 2.098 | 44.479 | 0.989 | 1.200 |
| E18_ecoli_rein_studio_s7 | grouped_v1.csv | lowres | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 18 | 20 | 1.079 | 1.991 | 54.371 | 0.990 | 1.300 |
| E18_ecoli_rein_studio | grouped_v1.csv | lowres | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 6 | 12 | 1.353 | 2.409 | 34.457 | 0.986 | 0.600 |
| E01_paper_split | official_v1.csv | lowres | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 19 | 20 | 1.494 | 3.599 | 9.109 | 0.968 | 1.700 |
| E11_lowres_dark | grouped_v1.csv | lowres+dark | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 12 | 15 | 2.353 | 8.468 | 17.654 | 0.941 | 2.400 |
| E10_dark | grouped_v1.csv | dark | resnet18 | True | False | 384 | log1p | l1 | True | 3e-04 | 32 | 20 | 20 | 2.578 | 7.743 | 11.850 | 0.969 | 2.000 |
