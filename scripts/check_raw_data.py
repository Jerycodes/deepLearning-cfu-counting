#!/usr/bin/env python3
"""Prüft die lokale AGAR-Kopie gegen den Index im Repo – bevor jemand damit arbeitet.

    python scripts/check_raw_data.py                 # Pfad aus configs/paths.local.yaml / CFU_AGAR_ROOT
    python scripts/check_raw_data.py --deep          # zusätzlich: jedes JSON lesen und colonies_number vergleichen

Hintergrund: Das 31-GB-tar entpackt sich nicht immer vollständig (bei Jeremy fehlten 6'861 Dateien und der ganze
Ordner training_lists/, eine Datei war halb geschrieben). Eine unvollständige Kopie fällt sonst erst beim Training
auf – oder gar nicht.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.data.agar_index import load_index  # noqa: E402
from cfu.paths import get_path  # noqa: E402

EXPECTED_LISTS = ["higher_resolution_train", "higher_resolution_val", "lower_resolution_train",
                  "lower_resolution_val", "vague_train", "vague_val"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agar-root", default=None)
    ap.add_argument("--deep", action="store_true", help="JSONs lesen und colonies_number mit dem Index vergleichen")
    args = ap.parse_args()
    root = Path(args.agar_root) if args.agar_root else get_path("agar_root")
    index = load_index(repo_root() / "data" / "index" / "agar_index.csv")
    print(f"AGAR-Ordner: {root}")
    if not (root / "dataset").exists():
        raise SystemExit("FEHLT: dataset/ – ist agar_root der Ordner, der dataset/ und training_lists/ enthält?")

    missing_jpg = [i for i in index["image_id"] if not (root / "dataset" / f"{i}.jpg").exists()]
    missing_json = [i for i in index["image_id"] if not (root / "dataset" / f"{i}.json").exists()]
    missing_lists = [n for n in EXPECTED_LISTS if not (root / "training_lists" / f"{n}.txt").exists()]
    has_coco = (root / "dataset" / "annotations.json").exists()
    empty = [p.name for p in (root / "dataset").glob("*.jpg") if p.stat().st_size == 0]
    print(f"Bilder: {len(index) - len(missing_jpg)}/{len(index)} vorhanden | JSONs: {len(index) - len(missing_json)}/{len(index)} | "
          f"annotations.json: {'ja' if has_coco else 'FEHLT'} | Listen: {6 - len(missing_lists)}/6 | leere Bilddateien: {len(empty)}")
    problems = []
    if missing_jpg:
        problems.append(f"{len(missing_jpg)} Bilder fehlen (z.B. {missing_jpg[:5]})")
    if missing_json:
        problems.append(f"{len(missing_json)} JSONs fehlen (z.B. {missing_json[:5]})")
    if missing_lists:
        problems.append(f"Listen fehlen: {missing_lists}")
    if not has_coco:
        problems.append("dataset/annotations.json fehlt")
    if empty:
        problems.append(f"{len(empty)} leere Bilddateien (abgebrochene Entpackung?)")

    # Grössen-Stichprobe: deutlich zu kleine JPEGs deuten auf abgebrochene Dateien hin
    small = []
    for i in index.sample(min(300, len(index)), random_state=0)["image_id"]:
        p = root / "dataset" / f"{i}.jpg"
        if p.exists() and p.stat().st_size < 100_000:
            small.append(i)
    if small:
        problems.append(f"{len(small)} von 300 geprüften Bildern sind < 100 KB (z.B. {small[:5]}) – evtl. unvollständig")

    if args.deep:
        bad = 0
        for i, n in zip(index["image_id"], index["n_colonies"]):
            p = root / "dataset" / f"{i}.json"
            if not p.exists():
                continue
            with open(p) as f:
                d = json.load(f)
            if int(d.get("colonies_number", -999)) != int(n):
                bad += 1
        print(f"Deep-Check: colonies_number stimmt bei {len(index) - bad}/{len(index)} JSONs mit dem Index überein")
        if bad:
            problems.append(f"{bad} JSONs weichen vom Index ab (andere Datensatz-Version?)")

    if problems:
        print("\nPROBLEME:")
        for p in problems:
            print(" -", p)
        print("\nTipp: fehlende Dateien lassen sich aus dem tar nachziehen (tar -xf AGAR_dataset.tar --skip-old-files), "
              "halb geschriebene Dateien vorher umbenennen.")
        raise SystemExit(1)
    print("\nOK – die lokale Kopie ist vollständig und passt zum Index.")
    print("Nächster Schritt: python scripts/prepare_images.py --subsets lowres --max-side 1024")


if __name__ == "__main__":
    main()
