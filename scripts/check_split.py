#!/usr/bin/env python3
"""Split selbst nachprüfen – für jedes Gruppenmitglied, ohne Rohdaten.

    python scripts/check_split.py                       # prüft data/splits/grouped_v1.csv
    python scripts/check_split.py --split official_v1   # zeigt, dass der offizielle Split Leakage hat
    python scripts/check_split.py --image 4626          # wo liegt ein bestimmtes Bild, und seine Schalen-Gruppe?

Geprüft wird: keine Schalen-Gruppe in zwei Splits, keine uncountable-Bilder, Test nur aus der offiziellen
Val-Liste (+ leere Platten), Verteilungen und Tests (Chi²/KS) Train vs. Val/Test.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.data.agar_index import load_index  # noqa: E402
from cfu.data.splits import load_split, verify_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="grouped_v1")
    ap.add_argument("--image", help="image_id nachschlagen")
    args = ap.parse_args()
    index = load_index(repo_root() / "data" / "index" / "agar_index.csv")
    split = load_split(repo_root() / "data" / "splits" / f"{args.split}.csv")
    if args.image:
        row = split[split["image_id"] == str(args.image)]
        if row.empty:
            print("Bild nicht im Split:", args.image)
            return
        grp = row["dish_group"].iloc[0]
        print(row.to_string(index=False))
        members = split[split["dish_group"] == grp]
        if len(members) > 1:
            print(f"\nSchalen-Gruppe {grp} ({len(members)} Fotos derselben Schale):")
            print(members[["image_id", "split", "subset", "n_colonies", "official_split"]].to_string(index=False))
        else:
            print("\nkein Mehrfach-Foto dieser Schale bekannt")
        return
    verify_split(index, split)
    print(f"\nReport: data/splits/{args.split}_report.md")


if __name__ == "__main__":
    main()
