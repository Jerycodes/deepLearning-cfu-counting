#!/usr/bin/env python3
"""Schritt 1 der Datenpipeline: AGAR-Rohdaten -> data/index/agar_index.csv (+ agar_boxes.csv).

    python scripts/build_index.py                      # Pfad aus configs/paths.local.yaml / CFU_AGAR_ROOT
    python scripts/build_index.py --agar-root /pfad/zu/AGAR_dataset

Braucht nur die Rohdaten (31 GB) – also läuft dieser Schritt bei der Person, die AGAR hat.
Das Ergebnis (CSV, ~2 MB) wird committet, damit alle anderen ohne Rohdaten weiterarbeiten können.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.data.agar_index import build_index  # noqa: E402
from cfu.paths import get_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agar-root", default=None)
    ap.add_argument("--out", default=str(repo_root() / "data" / "index"))
    args = ap.parse_args()
    root = Path(args.agar_root) if args.agar_root else get_path("agar_root")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index, boxes = build_index(root)
    index.to_csv(out / "agar_index.csv", index=False)
    boxes.to_csv(out / "agar_boxes.csv.gz", index=False, compression="gzip")
    print(f"geschrieben: {out / 'agar_index.csv'} ({len(index)} Zeilen), {out / 'agar_boxes.csv.gz'} ({len(boxes)} Boxen)")
    print("Nächster Schritt: python scripts/find_duplicates.py")


if __name__ == "__main__":
    main()
