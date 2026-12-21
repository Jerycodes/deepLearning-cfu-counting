#!/usr/bin/env python3
"""Koloniegrösse pro Makrai-Bild aus den Annotationen – für die Fehleranalyse des externen Tests (Teil 12).

Liest `boxes.csv` und `labels.csv` aus `makrai_prep/` (erzeugt mit `scripts/prepare_makrai.py`) und schreibt pro Bild
die Anzahl Boxen und die mediane Boxbreite relativ zur Bildbreite – gleiche Definition wie `box_median_rel` im
AGAR-Index. Nur abgeleitete Zahlen, keine Bilder. Kein Training, kein Testset.

    python scripts/makrai_colony_size.py [--makrai-root <makrai_prep>]
    -> experiments/fehleranalyse/makrai_koloniegroesse.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "fehleranalyse" / "makrai_koloniegroesse.csv"


def colony_size_table(makrai_root: Path) -> pd.DataFrame:
    """Eine Zeile pro Bild: image_id (wie in den Vorhersagen), n_boxes, box_median_rel."""
    lab = pd.read_csv(makrai_root / "labels.csv")
    boxes = pd.read_csv(makrai_root / "boxes.csv")
    med_w = boxes.groupby("image")["w"].median()
    tab = pd.DataFrame({
        "image_id": "makrai_" + lab["image"].str.replace(r"\.jpg$", "", regex=True),
        "n_boxes": lab["image"].map(boxes.groupby("image").size()).fillna(0).astype(int),
        "box_median_rel": (lab["image"].map(med_w) / lab["width"]).round(5),
    })
    return tab.sort_values("image_id").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--makrai-root", type=Path, default=None,
                    help="Ordner makrai_prep (Standard: makrai_root aus configs/paths.local.yaml bzw. CFU_MAKRAI_ROOT)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    root = args.makrai_root
    if root is None:
        sys.path.insert(0, str(ROOT / "src"))
        from cfu.paths import get_path
        root = Path(get_path("makrai_root"))
    tab = colony_size_table(root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(args.out, index=False)
    print(f"{len(tab)} Bilder -> {args.out} · Koloniegrösse (Median über Bilder): {100 * tab['box_median_rel'].median():.2f} % der Bildbreite")


if __name__ == "__main__":
    main()
