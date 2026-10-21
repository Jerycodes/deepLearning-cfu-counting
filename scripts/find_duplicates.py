#!/usr/bin/env python3
"""Schritt 2: Mehrfach-Fotos derselben Schale finden -> dish_group im Index, Paar-Liste, Null-Verteilung.

    python scripts/find_duplicates.py

Liest data/index/agar_index.csv + agar_boxes.csv.gz, schreibt
    data/index/agar_index.csv            (Spalte dish_group gefüllt)
    data/index/agar_duplicate_pairs.csv  (alle sicheren Paare mit Distanz, Subsets, offiziellem Split)
    data/index/duplicate_null_check.csv  (Falsch-positiv-Rate der Schwellen)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.data.agar_index import colony_centers, load_index  # noqa: E402
from cfu.data.duplicates import assign_dish_groups, find_duplicate_pairs, group_sizes, null_distribution  # noqa: E402


def main():
    idx_dir = repo_root() / "data" / "index"
    index = load_index(idx_dir / "agar_index.csv")
    boxes = pd.read_csv(idx_dir / "agar_boxes.csv.gz", dtype={"image_id": str})
    centers = colony_centers(boxes)
    pairs = find_duplicate_pairs(index, centers)
    pairs.to_csv(idx_dir / "agar_duplicate_pairs.csv", index=False)
    null = null_distribution(index, centers)
    null.to_csv(idx_dir / "duplicate_null_check.csv", index=False)
    print("Null-Verteilung (falsch positiv %):")
    print(null.to_string(index=False))
    index = assign_dish_groups(index, pairs)
    index.to_csv(idx_dir / "agar_index.csv", index=False)
    print("Gruppengrössen (Bilder pro Schale, nur Mehrfach-Schalen):", group_sizes(index).to_dict())
    print("Nächster Schritt: python scripts/make_splits.py")


if __name__ == "__main__":
    main()
