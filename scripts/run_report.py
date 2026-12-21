#!/usr/bin/env python3
"""HTML-Report für einen Lauf erzeugen (Metriken, Lernkurven, Fehler nach Dichte/Spezies, Konfusionsmatrix,
Precision/Recall, Beispielbilder, vollständige sortierbare Vorhersage-Tabelle, Journal-Eintrag).

    python scripts/run_report.py --run E00_baseline                 # -> experiments/runs/E00_baseline/report.html
    python scripts/run_report.py --run E00_baseline --image-dir /pfad/zu/agar_lowres_1024/images

cfu.train erzeugt den Report nach jedem Lauf automatisch; dieses Skript erneuert ihn, z.B. nachdem die
Interpretation im Journal ergänzt wurde. Der Report wird mit dem Run-Ordner committet.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu.report import build_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--image-dir", default=None, help="Ordner mit <image_id>.jpg (Standard: prepared_root/<prepared>/images)")
    args = ap.parse_args()
    out = build_report(args.run, Path(args.image_dir) if args.image_dir else None)
    print(f"Report: {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
