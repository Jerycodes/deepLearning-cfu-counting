"""Bilder fürs Training vorbereiten: verkleinern (max. Seitenlänge), als JPEG speichern, labels.csv dazu.

Warum: Die Rohbilder (2–3 MB, bis 4000 px) passen weder auf Google Drive noch in die Colab-Laufzeit.
Bei max. 1024 px bleibt eine Kolonie im lower-res-Subset ~45 px gross (Median), im dark-Subset ~32 px –
genug Reserve für Eingabegrössen von 224 bis 768 px, die im Training per Resize erzeugt werden.

Ausgabe (prepared_root/<name>/):
    images/<image_id>.jpg
    labels.csv       Index-Spalten der enthaltenen Bilder (ohne Split – der Split kommt immer aus dem Repo)
    prep_config.json Parameter der Vorbereitung
"""
from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps


def prepare(index: pd.DataFrame, raw_root: str | Path, out_dir: str | Path, max_side: int = 1024,
            quality: int = 92, subsets: list[str] | None = None, classes=("countable", "empty"),
            image_ids: list[str] | None = None, verbose: bool = True, time_budget: float | None = None) -> Path:
    """Verkleinert alle passenden Bilder. Bereits vorhandene werden übersprungen; mit `time_budget` (Sekunden)
    bricht die Funktion sauber zwischen zwei Bildern ab und kann später fortgesetzt werden."""
    raw_root, out_dir = Path(raw_root), Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    sel = index[index["count_class"].isin(classes)]
    if subsets:
        sel = sel[sel["subset"].isin(subsets)]
    if image_ids is not None:
        sel = sel[sel["image_id"].isin(set(map(str, image_ids)))]
    t0 = time.time()
    done = skipped = 0
    stopped = False
    for i, row in enumerate(sel.itertuples(index=False), 1):
        dst = img_dir / f"{row.image_id}.jpg"
        if dst.exists():
            skipped += 1
            continue
        if time_budget and time.time() - t0 > time_budget:
            stopped = True
            break
        im = Image.open(raw_root / row.file)
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        tmp = img_dir / f"{row.image_id}.jpg.part"
        im.save(tmp, "JPEG", quality=quality, optimize=True)
        os.replace(tmp, dst)  # erst nach vollständigem Schreiben sichtbar -> keine halben Dateien
        done += 1
        if verbose and i % 500 == 0:
            print(f"  {i}/{len(sel)} Bilder ({time.time() - t0:.0f}s)")
    sel.to_csv(out_dir / "labels.csv", index=False)
    cfg = {"max_side": max_side, "quality": quality, "subsets": subsets, "classes": list(classes),
           "n_images": int(len(sel)), "source_root": str(raw_root), "created": time.strftime("%Y-%m-%d %H:%M")}
    with open(out_dir / "prep_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    remaining = len(sel) - done - skipped
    if verbose:
        size_mb = sum(p.stat().st_size for p in img_dir.glob("*.jpg")) / 1024 ** 2
        print(f"Vorbereitet: {done} neu, {skipped} vorhanden, {remaining} offen von {len(sel)} | {size_mb:.0f} MB | {time.time() - t0:.0f}s"
              + (" | Zeitbudget erreicht – erneut aufrufen" if stopped else ""))
    return out_dir


def make_zip(prepared_dir: str | Path, zip_path: str | Path | None = None) -> Path:
    """Vorbereiteten Ordner als ZIP für Google Drive packen (Bilder sind bereits JPEG -> nur speichern)."""
    prepared_dir = Path(prepared_dir)
    zip_path = Path(zip_path) if zip_path else prepared_dir.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as z:
        for p in sorted(prepared_dir.rglob("*")):
            if p.is_file():
                z.write(p, arcname=str(Path(prepared_dir.name) / p.relative_to(prepared_dir)))
    print(f"ZIP: {zip_path} ({zip_path.stat().st_size / 1024 ** 2:.0f} MB)")
    return zip_path
