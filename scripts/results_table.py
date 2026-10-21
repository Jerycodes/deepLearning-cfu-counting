#!/usr/bin/env python3
"""experiments/RESULTS.md aus experiments/results.csv erzeugen (Übersicht aller Läufe, sortiert nach Val-MAE).

    python scripts/results_table.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.analysis import results_table  # noqa: E402
from cfu.data.splits import _md_table  # noqa: E402


def main():
    df = results_table()
    out = repo_root() / "experiments" / "RESULTS.md"
    if df.empty:
        out.write_text("# Resultate\n\nNoch keine Läufe.\n", encoding="utf-8")
        print("keine Resultate")
        return
    best = df.iloc[0]
    md = ["# Resultate aller Läufe (Validierung)", "",
          "Automatisch aus `results.csv` erzeugt – nicht von Hand bearbeiten. Sortiert nach Val-MAE (Kolonien).", "",
          f"Bester Lauf: **{best['run']}** mit MAE {best['val_mae']:.2f}", "",
          _md_table(df.round(3), index=False, floatfmt=".3f"), ""]
    out.write_text("\n".join(md), encoding="utf-8")
    print(df.to_string(index=False))
    print(f"\ngeschrieben: {out}")


if __name__ == "__main__":
    main()
