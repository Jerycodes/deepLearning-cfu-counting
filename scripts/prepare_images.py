#!/usr/bin/env python3
"""Schritt 4: Trainingsbilder verkleinern und als ZIP für Google Drive packen.

    python scripts/prepare_images.py --subsets lowres --max-side 1024            # -> prepared_root/agar_lowres_1024 (+ .zip)
    python scripts/prepare_images.py --subsets dark --max-side 1024
    python scripts/prepare_images.py --subsets lowres dark --max-side 768 --name agar_lowres_dark_768

Nur countable + empty Bilder (uncountable haben keine Zahl). Das ZIP kommt in den geteilten Drive-Ordner
(siehe docs/05_colab_workflow.md); im Notebook wird es nach /content entpackt.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.data.agar_index import load_index  # noqa: E402
from cfu.data.prepare_images import make_zip, prepare  # noqa: E402
from cfu.paths import get_path  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["lowres"])
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--quality", type=int, default=92)
    ap.add_argument("--name", default=None, help="Ordnername unter prepared_root (Standard: agar_<subsets>_<max_side>)")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="nur die ersten N Bilder (zum Testen)")
    ap.add_argument("--time-budget", type=float, default=None, help="Sekunden; danach sauber abbrechen (später fortsetzen)")
    args = ap.parse_args()
    name = args.name or f"agar_{'_'.join(args.subsets)}_{args.max_side}"
    index = load_index(repo_root() / "data" / "index" / "agar_index.csv")
    ids = None
    if args.limit:
        sel = index[index["subset"].isin(args.subsets) & index["count_class"].isin(["countable", "empty"])]
        ids = sel["image_id"].head(args.limit).tolist()
    out = prepare(index, get_path("agar_root"), get_path("prepared_root") / name, max_side=args.max_side,
                  quality=args.quality, subsets=args.subsets, image_ids=ids, time_budget=args.time_budget)
    n_expected = len(index[index["subset"].isin(args.subsets) & index["count_class"].isin(["countable", "empty"])]) if not ids else len(ids)
    n_done = len(list((out / "images").glob("*.jpg")))
    if not args.no_zip and n_done >= n_expected:
        make_zip(out)
    elif not args.no_zip:
        print(f"ZIP erst, wenn alle Bilder da sind ({n_done}/{n_expected}).")


if __name__ == "__main__":
    main()
