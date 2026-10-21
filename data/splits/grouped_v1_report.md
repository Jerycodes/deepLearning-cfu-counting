# Split-Report: `grouped_v1.csv`

Prüfung: **OK**

**Hauptprotokoll:** Test = offizielle Val-Liste ohne Schalen, die auch im offiziellen Train fotografiert wurden;
Train/Val = offizielle Train-Liste, 85/15 nach Schalen-Gruppen und stratifiziert (Subset × Spezies × Dichteklasse);
leere Platten (Zahl 0) mit denselben Regeln verteilt; uncountable (Zahl -1) nicht verwendet.

## Bilder pro Split

| subset | count_class | test | train | val | All |
|---|---|---|---|---|---|
| bright | countable | 272 | 615 | 107 | 994 |
| bright | empty | 77 | 196 | 35 | 308 |
| dark | countable | 1357 | 4011 | 630 | 5998 |
| dark | empty | 156 | 397 | 70 | 623 |
| lowres | countable | 946 | 2886 | 592 | 4424 |
| lowres | empty | 66 | 167 | 29 | 262 |
| vague | countable | 214 | 545 | 98 | 857 |
| vague | empty | 6 | 15 | 2 | 23 |
| All |  | 3094 | 8832 | 1563 | 13489 |

## Spezies-Anteile pro Split (%)

| species | test | train | val |
|---|---|---|---|
| B.subtilis | 6.4 | 6.5 | 6.5 |
| C.albicans | 13.5 | 14.2 | 14.1 |
| E.coli | 16.9 | 16.3 | 16.4 |
| P.aeruginosa | 16.8 | 16.9 | 16.9 |
| S.aureus | 13.2 | 13.2 | 13.2 |
| mixed | 23.2 | 24.2 | 24.2 |
| none | 9.9 | 8.8 | 8.8 |

## Dichteklassen pro Split (%)

| density_bin | test | train | val |
|---|---|---|---|
| 0 | 9.9 | 8.8 | 8.8 |
| 1-10 | 40.7 | 40.2 | 40.1 |
| 11-50 | 35.1 | 37.6 | 37.6 |
| 51-100 | 9.6 | 9.2 | 9.1 |
| >100 | 4.7 | 4.2 | 4.4 |

## Koloniezahl pro Split

| split | n | mean | std | min | p25 | median | p75 | p95 | max | skew |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 8832 | 24.8 | 35.5 | 0.0 | 3.0 | 11.0 | 35.0 | 91.4 | 300.0 | 3.1 |
| val | 1563 | 24.9 | 35.4 | 0.0 | 3.0 | 11.0 | 34.5 | 94.0 | 299.0 | 3.0 |
| test | 3094 | 25.4 | 38.4 | 0.0 | 2.0 | 10.0 | 35.0 | 97.0 | 300.0 | 3.2 |

## Statistische Tests (Vergleichbarkeit der Splits)

Nullhypothese: gleiche Verteilung. Grosse p-Werte (> 0.05) = kein Hinweis auf einen Unterschied. Bei tausenden Bildern werden auch winzige Unterschiede signifikant – deshalb zählt die Effektgrösse: KS-Distanz D < 0.05 bzw. Cramérs V < 0.1 = vernachlässigbar.

| Test | Statistik | Effekt (D bzw. V) | p-Wert | Methode |
|---|---|---|---|---|
| species_train_vs_val | 0.0024 | 0.0005 | 1.0000 | chi2 (scipy) |
| count_train_vs_val | 0.0106 | 0.0106 | 0.9980 | KS (scipy) |
| count_train_vs_val_bright | 0.0277 | 0.0277 | 1.0000 | KS (scipy) |
| count_train_vs_val_dark | 0.0258 | 0.0258 | 0.8044 | KS (scipy) |
| count_train_vs_val_lowres | 0.0213 | 0.0213 | 0.9685 | KS (scipy) |
| count_train_vs_val_vague | 0.0864 | 0.0864 | 0.5210 | KS (scipy) |
| species_train_vs_test | 4.8567 | 0.0202 | 0.5623 | chi2 (scipy) |
| count_train_vs_test | 0.0387 | 0.0387 | 0.0021 | KS (scipy) |
| count_train_vs_test_bright | 0.0466 | 0.0466 | 0.6418 | KS (scipy) |
| count_train_vs_test_dark | 0.0406 | 0.0406 | 0.0476 | KS (scipy) |
| count_train_vs_test_lowres | 0.0529 | 0.0529 | 0.0273 | KS (scipy) |
| count_train_vs_test_vague | 0.0458 | 0.0458 | 0.8772 | KS (scipy) |

## Schalen-Gruppen

- Bilder mit Mehrfach-Foto derselben Schale (in den verwendeten Splits): 1407 in 648 Gruppen
- Gruppen, die in mehreren Splits liegen: **0** (muss 0 sein)

## Grafiken

![Koloniezahl](figures/grouped_v1_counts.png)

![Spezies](figures/grouped_v1_species.png)
