#!/usr/bin/env python3
"""experiments/RESULTS.md aus experiments/results.csv erzeugen.

Drei Tabellen, damit nur Vergleichbares nebeneinandersteht:
  A) Hauptvergleich: Split grouped_v1, Subset lower-res, Val n=621 (sortiert nach Val-MAE)
  B) Seed-Streuung: Mittelwert ± Standardabweichung pro Experiment (Seeds 42/7/123)
  C) Andere Protokolle (anderer Split, anderes Val-Set oder anderes Ziel) – MAE nicht direkt mit A vergleichbar

    python scripts/results_table.py
"""
import re

import pandas as pd
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.analysis import results_table  # noqa: E402
from cfu.data.splits import _md_table  # noqa: E402

# Vorab (nur auf Val, Seed 42 = Standard-Seed jeder Config) festgelegtes finales Modell, siehe JOURNAL.md «Finaler Test».
FINAL_RUN = "E16_density_r50"
MAIN_SPLIT, MAIN_SUBSETS = "grouped_v1.csv", "lowres"
SEED_SUFFIX = re.compile(r"_s\d+$")
# E18 (Spezies-Versuch): gleicher Split, aber Val nur aus E.-coli-Reinkulturen bzw. Ziel = Zahl der E.-coli-Kolonien
OTHER_PROTOCOL_PREFIXES = ("E18_",)


def experiment_name(run: str) -> str:
    """Lauf → Experiment: Seed-Wiederholungen (_s7, _s123) gehören zum Basis-Lauf (Seed 42)."""
    return SEED_SUFFIX.sub("", run)


def main():
    cols = ["run", "split_file", "subsets", "arch", "pretrained", "freeze_backbone", "input_size", "target", "loss",
            "augment", "lr", "batch_size", "best_epoch", "epochs_run", "val_mae", "val_rmse", "val_smape", "val_r2", "minutes"]
    df = results_table(columns=cols)
    df = df[~df["run"].str.contains("smoke", case=False)].reset_index(drop=True)
    out = repo_root() / "experiments" / "RESULTS.md"
    if df.empty:
        out.write_text("# Resultate\n\nNoch keine Läufe.\n", encoding="utf-8")
        print("keine Resultate")
        return

    # Lernrate lesbar statt auf drei Nachkommastellen gerundet (3e-4 wurde sonst zu 0.000)
    df["lr"] = df["lr"].map(lambda v: f"{v:.0e}" if pd.notna(v) else "")
    is_main = ((df["split_file"] == MAIN_SPLIT) & (df["subsets"] == MAIN_SUBSETS)
               & ~df["run"].str.startswith(OTHER_PROTOCOL_PREFIXES))
    main_df = df[is_main].drop(columns=["split_file", "subsets"]).reset_index(drop=True)
    other_df = df[~is_main].reset_index(drop=True)

    seeds = main_df.assign(experiment=main_df["run"].map(experiment_name)).groupby("experiment")["val_mae"]
    seed_df = seeds.agg(n_seeds="count", mae_mean="mean", mae_sd="std", mae_min="min", mae_max="max")
    seed_df = seed_df[seed_df["n_seeds"] > 1].sort_values("mae_mean").reset_index()

    final = main_df[main_df["run"] == FINAL_RUN]
    final_txt = (f"**Finales Modell: `{FINAL_RUN}`** (Seed 42, Val-MAE {final['val_mae'].iloc[0]:.2f}) – vor dem Test "
                 "nur anhand von Val festgelegt, nicht der beste Seed. Testresultat: `experiments/final_test/`."
                 if not final.empty else "")
    md = ["# Resultate aller Läufe (Validierung)", "",
          "Automatisch aus `results.csv` erzeugt – nicht von Hand bearbeiten. Smoke-Läufe (Pipeline-Tests) ausgeblendet.",
          "", final_txt, "",
          f"## A) Hauptvergleich – Split `{MAIN_SPLIT}`, Subset lower-res (Val n=621), sortiert nach Val-MAE", "",
          "Läufe mit Endung `_s7`/`_s123` sind Seed-Wiederholungen; einzelne gute Seeds sind kein Effekt (siehe B).", "",
          _md_table(main_df.round(3), index=False, floatfmt=".3f"), "",
          "## B) Seed-Streuung (Experimente mit mehreren Seeds)", "",
          "Deskriptive Streuung weniger Seeds; daraus allein folgt kein Signifikanznachweis. Katharinas Zusatzläufe sind keine weiteren Seeds und werden nicht zusammengefasst.", "",
          _md_table(seed_df.round(3), index=False, floatfmt=".3f"), "",
          "## C) Andere Protokolle – nicht direkt mit A vergleichbar", "",
          "E01: offizieller Paper-Split (mit Leakage). E10/E11: anderes bzw. gemischtes Val-Set (dark n=700, "
          "lower-res+dark n=1'321); Aufteilung pro Subset und Cross-Domain-Matrix im Journal. "
          "E18 (Spezies-Versuch): `E18_ecoli_rein` mit Val nur aus E.-coli-Reinkulturen und leeren Platten (n=128), "
          "`E18_ecoli_zaehler` mit Ziel = Zahl der E.-coli-Kolonien; Auswertung auf allen Platten im Notebook (Teil 11).", "",
          _md_table(other_df.round(3), index=False, floatfmt=".3f"), ""]
    out.write_text("\n".join(md), encoding="utf-8")
    print(seed_df.to_string(index=False))
    print(f"\ngeschrieben: {out}")


if __name__ == "__main__":
    main()
