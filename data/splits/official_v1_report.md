# Split-Report: `official_v1.csv`

Prüfung: **PROBLEME** – 263 Schalen-Gruppen liegen in mehreren Splits (Leakage)

**Protokoll 1:1 wie im AGAR-Paper** (Majchrowska et al. 2021): offizielle Listen `training_lists/*.txt`,
zufällig ~75/25 pro Subset, nur countable-Bilder; das Val-Set diente im Paper zugleich als Testset.
Bekannte Schwäche: Mehrfach-Fotos derselben Schale liegen teils in Train und Val (siehe «Schalen-Gruppen»).
Dieser Split wird nur für das Vergleichs-Experiment mit dem Paper verwendet.

## Bilder pro Split

| subset | count_class | train | val | All |
|---|---|---|---|---|
| bright | countable | 722 | 272 | 994 |
| dark | countable | 4519 | 1475 | 5994 |
| lowres | countable | 3318 | 1106 | 4424 |
| vague | countable | 643 | 214 | 857 |
| All |  | 9202 | 3067 | 12269 |

## Spezies-Anteile pro Split (%)

| species | train | val |
|---|---|---|
| B.subtilis | 7.2 | 6.8 |
| C.albicans | 15.3 | 15.8 |
| E.coli | 17.9 | 18.7 |
| P.aeruginosa | 18.6 | 18.5 |
| S.aureus | 14.4 | 14.8 |
| mixed | 26.7 | 25.3 |
| none | 0.0 | 0.0 |

## Dichteklassen pro Split (%)

| density_bin | train | val |
|---|---|---|
| 0 | 0.0 | 0.0 |
| 1-10 | 43.9 | 45.5 |
| 11-50 | 41.2 | 39.4 |
| 51-100 | 10.1 | 10.4 |
| >100 | 4.8 | 4.7 |

## Koloniezahl pro Split

| split | n | mean | std | min | p25 | median | p75 | p95 | max | skew |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 9202 | 27.4 | 36.6 | 0.0 | 4.0 | 14.0 | 38.0 | 98.0 | 300.0 | 3.0 |
| val | 3067 | 27.5 | 38.1 | 1.0 | 4.0 | 14.0 | 37.0 | 97.0 | 300.0 | 3.2 |

## Statistische Tests (Vergleichbarkeit der Splits)

Nullhypothese: gleiche Verteilung. Grosse p-Werte (> 0.05) = kein Hinweis auf einen Unterschied. Bei tausenden Bildern werden auch winzige Unterschiede signifikant – deshalb zählt die Effektgrösse: KS-Distanz D < 0.05 bzw. Cramérs V < 0.1 = vernachlässigbar.

| Test | Statistik | Effekt (D bzw. V) | p-Wert | Methode |
|---|---|---|---|---|
| species_train_vs_val | 4.1988 | 0.0185 | 0.6498 | chi2 (scipy) |
| count_train_vs_val | 0.0177 | 0.0177 | 0.4641 | KS (scipy) |
| count_train_vs_val_bright | 0.0516 | 0.0516 | 0.6456 | KS (scipy) |
| count_train_vs_val_dark | 0.0247 | 0.0247 | 0.4956 | KS (scipy) |
| count_train_vs_val_lowres | 0.0250 | 0.0250 | 0.6722 | KS (scipy) |
| count_train_vs_val_vague | 0.0474 | 0.0474 | 0.8432 | KS (scipy) |

## Schalen-Gruppen

- Bilder mit Mehrfach-Foto derselben Schale (in den verwendeten Splits): 1402 in 646 Gruppen
- Gruppen, die in mehreren Splits liegen: **263** (muss 0 sein)

## Grafiken

![Koloniezahl](figures/official_v1_counts.png)

![Spezies](figures/official_v1_species.png)
