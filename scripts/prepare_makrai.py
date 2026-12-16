#!/usr/bin/env python3
"""
Vorverarbeitung des Makrai-et-al.-2023-Datensatzes (figshare 22022540) für das
DL-Projekt «Koloniezählung» (Bildregression).

Was das Skript macht
--------------------
1. Liest annot_tab.tsv (Bounding Boxes) und images.xls (Hintergrund schwarz/weiss).
2. Öffnet jedes Bild, wendet die EXIF-Orientierung an (wichtig: 57 Bilder sind im
   EXIF gedreht, die Annotationen gelten für das gedrehte Bild), skaliert auf
   max. --max-side Pixel (Standard 1024) und speichert es als JPEG.
3. Rechnet die Boxen auf die neue Bildgrösse um, clippt sie auf den Bildrand.
4. Bildet «Platten-Gruppen» (dieselbe Platte wurde meist auf schwarzem und weissem
   Hintergrund fotografiert) und erstellt einen gruppierten, nach Spezies
   stratifizierten Train/Val/Test-Split (Standard 70/15/15).
5. Schreibt labels.csv, boxes.csv, split_summary.csv und eine README.

Aufruf
------
    python prepare_makrai.py --src <Ordner mit JPGs + annot_tab.tsv + images.xls> \
                             --dst <Zielordner> [--max-side 1024] [--seed 42]

Benötigt: pandas, Pillow, numpy, xlrd (für images.xls; ohne xlrd wird der
Hintergrund aus Sheet1 nicht gelesen und bleibt leer).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps


# --------------------------------------------------------------------------- #
# Platten-Gruppen und Split
# --------------------------------------------------------------------------- #
def image_index(names) -> pd.Series:
    """Laufnummer aus dem Dateinamen (spXX_imgYY.jpg → YY)."""
    return pd.Series(names).str.extract(r"img(\d+)")[0].astype(int).values


def plate_pairs(df: pd.DataFrame, pair_tol: float = 0.25, pair_abs: int = 3) -> pd.Series:
    """Erkennt die beiden Fotos derselben Platte: Im Datensatz folgt auf das Foto mit schwarzem
    Hintergrund (fast immer) direkt das Foto derselben Platte mit weissem Hintergrund – gleiche
    Spezies, benachbarte Laufnummer, anderer Hintergrund, ähnliche Koloniezahl (unabhängig
    annotiert, deshalb bis pair_tol Abweichung toleriert). Gibt pro Bild eine pair_id zurück
    ('' = kein Partner gefunden)."""
    pair_id = pd.Series("", index=df.index, name="pair_id")
    idx = image_index(df["image"])
    order = df.assign(_idx=idx).sort_values(["species", "_idx"])
    for sp, g in order.groupby("species"):
        ids = list(g.index)
        k, i = 0, 0
        while i < len(ids) - 1:
            a, b = ids[i], ids[i + 1]
            na, nb = df.at[a, "count"], df.at[b, "count"]
            bga, bgb = df.at[a, "background"], df.at[b, "background"]
            same_plate = bool(bga) and bool(bgb) and bga != bgb and abs(na - nb) <= max(pair_abs, pair_tol * max(na, nb))
            if same_plate:
                k += 1
                pair_id.loc[[a, b]] = f"{sp}_p{k:02d}"
                i += 2
            else:
                i += 1
    return pair_id


def plate_groups(df: pd.DataFrame, abs_tol: int = 2, rel_tol: float = 0.04) -> pd.Series:
    """Union-Find über Bilder derselben Spezies. Zwei Regeln verbinden Bilder zu einer Gruppe:
    (a) erkannte Platten-Paare (pair_id, schwarz/weiss) – dieselbe Platte gehört zwingend in
        denselben Split;
    (b) fast gleiche Koloniezahl (max(abs_tol, rel_tol * grössere Zahl)) – fängt Mehrfachaufnahmen
        ab, die nicht als Paar erkannt wurden (z.B. dieselbe Platte mit mehreren Handys, oder
        Platten derselben Verdünnungsstufe, die sich kaum unterscheiden).
    Lieber zu grob gruppieren als Leakage zwischen Train und Test riskieren."""
    parent = {i: i for i in df.index}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if "pair_id" in df.columns:                      # Regel (a)
        for pid, g in df[df["pair_id"] != ""].groupby("pair_id"):
            first = g.index[0]
            for other in g.index[1:]:
                parent[find(other)] = find(first)

    for _, g in df.groupby("species"):                # Regel (b)
        idx = list(g.index)
        for i, a in enumerate(idx):
            for b in idx[i + 1:]:
                na, nb = df.at[a, "count"], df.at[b, "count"]
                if abs(na - nb) <= max(abs_tol, rel_tol * max(na, nb)):
                    parent[find(a)] = find(b)

    roots = {}
    labels = []
    for i in df.index:
        r = find(i)
        if r not in roots:
            roots[r] = f"{df.at[i, 'species']}_g{len([k for k in roots if df.at[k, 'species'] == df.at[i, 'species']]) + 1:02d}"
        labels.append(roots[r])
    return pd.Series(labels, index=df.index, name="plate_group")


def ks_distance(a, b) -> float:
    """Kolmogorov-Smirnov-Distanz (max. Abstand der empirischen Verteilungsfunktionen) ohne scipy."""
    a, b = np.sort(np.asarray(a, dtype=float)), np.sort(np.asarray(b, dtype=float))
    grid = np.concatenate([a, b])
    return float(np.max(np.abs(np.searchsorted(a, grid, side="right") / len(a) - np.searchsorted(b, grid, side="right") / len(b))))


def best_grouped_split(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int, candidates: int = 300):
    """Erzeugt `candidates` Varianten des gruppierten, stratifizierten Splits (Seed-Varianten der
    zufälligen Reihenfolge gleich grosser Gruppen) und wählt diejenige, bei der die Verteilung der
    Koloniezahl in Val und Test am besten zu Train passt (kleinste maximale KS-Distanz), unter der
    Bedingung, dass jede Spezies in Val vorkommt und möglichst viele im Test. Nur die Label-Verteilung
    wird dafür angeschaut – keine Bilder, keine Modelle. Gibt (split, Kennzahlen) zurück."""
    n_species = df["species"].nunique()
    best = None
    for k in range(candidates):
        split = grouped_stratified_split(df, val_frac, test_frac, seed + k)
        tr = df.loc[split == "train", "count"]
        d = {o: ks_distance(tr, df.loc[split == o, "count"]) for o in ("val", "test")}
        cov = {o: df.loc[split == o, "species"].nunique() for o in ("val", "test")}
        score = max(d.values()) + (0.5 if cov["val"] < n_species else 0.0) + 0.02 * (n_species - cov["test"])
        if best is None or score < best[0]:
            best = (score, split, dict(candidate=k, seed=seed + k, ks_val=round(d["val"], 3), ks_test=round(d["test"], 3),
                                       species_val=cov["val"], species_test=cov["test"]))
    return best[1], best[2]


def check_split(df: pd.DataFrame) -> list:
    """Prüft, dass weder ein Platten-Paar noch eine Platten-Gruppe über Splits verteilt ist."""
    problems = []
    for col in ["pair_id", "plate_group"]:
        if col not in df.columns:
            continue
        sub = df[df[col] != ""]
        bad = sub.groupby(col)["split"].nunique()
        for key in bad[bad > 1].index:
            problems.append(f"{col} {key} liegt in mehreren Splits: {sorted(sub.loc[sub[col] == key, 'split'])}")
    return problems


def grouped_stratified_split(df: pd.DataFrame, val_frac: float, test_frac: float, seed: int) -> pd.Series:
    """Weist ganze Platten-Gruppen einem Split zu. Pro Spezies wird versucht, die
    Zielanteile (nach Bildanzahl) zu treffen; grosse Gruppen zuerst, Ties zufällig
    (seed). Spezies mit nur einer Gruppe landen komplett im Training."""
    rng = random.Random(seed)
    split = pd.Series("train", index=df.index, name="split")
    targets = {"train": 1.0 - val_frac - test_frac, "val": val_frac, "test": test_frac}

    for sp, g in df.groupby("species"):
        groups = g.groupby("plate_group").size()  # Bilder pro Gruppe
        items = list(groups.items())
        rng.shuffle(items)
        items.sort(key=lambda kv: -kv[1])  # grosse Gruppen zuerst
        n_total = len(g)
        assigned = {k: 0 for k in targets}
        if len(items) == 1:
            continue  # alles bleibt train
        for grp, n in items:
            # Split mit dem grössten relativen Defizit bekommt die Gruppe
            deficit = {k: targets[k] * n_total - assigned[k] for k in targets}
            best = max(deficit, key=lambda k: (deficit[k], k == "train"))
            assigned[best] += n
            split.loc[g.index[g["plate_group"] == grp]] = best
    return split


# --------------------------------------------------------------------------- #
# Hauptprogramm
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="Ordner mit *.jpg, annot_tab.tsv, images.xls")
    ap.add_argument("--dst", required=True, type=Path, help="Zielordner (wird angelegt)")
    ap.add_argument("--max-side", type=int, default=1024, help="längere Bildseite nach dem Skalieren (0 = Original)")
    ap.add_argument("--quality", type=int, default=92, help="JPEG-Qualität")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--candidates", type=int, default=300, help="Anzahl Split-Varianten, aus denen die ausgewogenste gewählt wird")
    ap.add_argument("--limit", type=int, default=0, help="nur die ersten N Bilder (zum Testen)")
    args = ap.parse_args()

    src, dst = args.src, args.dst
    tsv = src / "annot_tab.tsv"
    if not tsv.exists():
        print(f"annot_tab.tsv nicht gefunden in {src}", file=sys.stderr)
        return 1

    ann = pd.read_table(tsv)
    ann = ann.rename(columns={"label_name": "species", "image_name": "image"})
    images = (
        ann.groupby("image")
        .agg(species=("species", "first"), count=("species", "size"),
             orig_width=("image_width", "first"), orig_height=("image_height", "first"))
        .reset_index()
    )
    if args.limit:
        images = images.head(args.limit).copy()
        ann = ann[ann["image"].isin(images["image"])]

    # Hintergrund (Sheet1) und Handy-Modell (Sheet2, EXIF) aus images.xls – optional
    images["background"] = ""
    images["camera"] = ""
    xls = src / "images.xls"
    if xls.exists():
        try:
            meta = pd.read_excel(xls, sheet_name=0)
            meta = meta.rename(columns={"image_name": "image"})[["image", "background"]]
            images = images.drop(columns="background").merge(meta, on="image", how="left")
            images["background"] = images["background"].fillna("")
            exif = pd.read_excel(xls, sheet_name=1)
            if {"FileName", "Model"} <= set(exif.columns):
                cam = exif.rename(columns={"FileName": "image", "Model": "camera"})[["image", "camera"]]
                images = images.drop(columns="camera").merge(cam, on="image", how="left")
                images["camera"] = images["camera"].fillna("")
        except Exception as e:  # z.B. xlrd fehlt
            print(f"Warnung: images.xls nicht vollständig gelesen ({e}); Hintergrund/Kamera bleiben ggf. leer")

    # Bilder: EXIF anwenden, skalieren, speichern
    img_dir = dst / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, box_rows, warnings = [], [], []
    for k, r in enumerate(images.itertuples(index=False), 1):
        path = src / r.image
        im = Image.open(path)
        exif_orientation = im.getexif().get(274, 1)
        im = ImageOps.exif_transpose(im).convert("RGB")
        w0, h0 = im.size
        if (w0, h0) != (r.orig_width, r.orig_height):
            warnings.append(f"{r.image}: Bildgrösse nach EXIF {w0}x{h0} != TSV {r.orig_width}x{r.orig_height}")
        scale = 1.0
        if args.max_side and max(w0, h0) > args.max_side:
            scale = args.max_side / max(w0, h0)
            im = im.resize((round(w0 * scale), round(h0 * scale)), Image.LANCZOS)
        w, h = im.size
        im.save(img_dir / r.image, "JPEG", quality=args.quality, optimize=True)

        b = ann[ann["image"] == r.image]
        x1 = (b["bbox_x"].to_numpy() * scale).clip(0, w)
        y1 = (b["bbox_y"].to_numpy() * scale).clip(0, h)
        x2 = ((b["bbox_x"] + b["bbox_width"]).to_numpy() * scale).clip(0, w)
        y2 = ((b["bbox_y"] + b["bbox_height"]).to_numpy() * scale).clip(0, h)
        for a, c, d, e in zip(x1, y1, x2, y2):
            box_rows.append((r.image, round(a, 1), round(c, 1), round(d - a, 1), round(e - c, 1),
                             round((a + d) / 2, 1), round((c + e) / 2, 1)))
        rows.append(dict(image=r.image, species=r.species, background=r.background, camera=r.camera, count=int(r.count),
                         width=w, height=h, orig_width=int(r.orig_width), orig_height=int(r.orig_height),
                         scale=round(scale, 5), exif_orientation=int(exif_orientation)))
        if k % 50 == 0 or k == len(images):
            print(f"  {k}/{len(images)} Bilder verarbeitet")

    labels = pd.DataFrame(rows)
    labels["pair_id"] = plate_pairs(labels)
    labels["plate_group"] = plate_groups(labels)
    labels["split"], split_info = best_grouped_split(labels, args.val_frac, args.test_frac, args.seed, args.candidates)
    problems = check_split(labels)
    if problems:
        print("FEHLER im Split:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    labels = labels.sort_values("image").reset_index(drop=True)
    labels.to_csv(dst / "labels.csv", index=False)
    pd.DataFrame(box_rows, columns=["image", "x", "y", "w", "h", "cx", "cy"]).to_csv(dst / "boxes.csv", index=False)

    summary = labels.groupby(["split"]).agg(images=("image", "size"), species=("species", "nunique"),
                                            colonies=("count", "sum"), count_median=("count", "median")).reset_index()
    summary.to_csv(dst / "split_summary.csv", index=False)

    readme = f"""Makrai et al. 2023 – vorverarbeitet mit prepare_makrai.py
Quelle: https://doi.org/10.6084/m9.figshare.22022540.v3  (Lizenz siehe figshare)

images/            {len(labels)} JPGs, EXIF-Orientierung angewendet, längere Seite max. {args.max_side or 'Original'} px
labels.csv         pro Bild: species, background (black/white), camera (Handy-Modell aus EXIF), count (= Anzahl Boxen),
                   width, height, orig_*, scale, exif_orientation,
                   pair_id    = die beiden Fotos derselben Platte (schwarzer + weisser Hintergrund; '' = kein Partner erkannt),
                   plate_group = Gruppe, die beim Split zusammenbleibt (Paare + Bilder mit fast gleicher Koloniezahl),
                   split (train/val/test)
boxes.csv          Boxen in Pixeln des skalierten Bildes (x, y, w, h = linke obere Ecke + Grösse; cx, cy = Mitte)
split_summary.csv  Übersicht pro Split

Split: ganze plate_groups werden zugeteilt (kein Platten-Paar und keine Gruppe liegt in zwei Splits – wird geprüft),
stratifiziert nach Spezies, Anteile train/val/test = {1 - args.val_frac - args.test_frac:.2f}/{args.val_frac:.2f}/{args.test_frac:.2f}.
Auswahl: aus {args.candidates} Seed-Varianten (Basis-Seed {args.seed}) diejenige mit der kleinsten KS-Distanz der Koloniezahl
train vs. val/test bei voller Spezies-Abdeckung in Val → gewählt Variante {split_info['candidate']} (Seed {split_info['seed']}),
KS-Distanz val {split_info['ks_val']}, test {split_info['ks_test']}, Spezies in Val {split_info['species_val']}, im Test {split_info['species_test']}.
Erkannte Platten-Paare: {int((labels['pair_id'] != '').sum() // 2)} ({int((labels['pair_id'] != '').sum())} Bilder), Platten-Gruppen: {labels['plate_group'].nunique()}.
"""
    (dst / "README.txt").write_text(readme, encoding="utf-8")
    (dst / "prep_config.json").write_text(json.dumps({**vars(args), "split_selection": split_info}, default=str, indent=2), encoding="utf-8")

    print("\nFertig.")
    print(summary.to_string(index=False))
    n_pair_imgs = int((labels["pair_id"] != "").sum())
    print(f"\nPlatten-Paare: {n_pair_imgs // 2} ({n_pair_imgs} Bilder)  |  Platten-Gruppen: {labels['plate_group'].nunique()}  |  "
          f"Bilder: {len(labels)}  |  Spezies: {labels['species'].nunique()}  |  Split-Prüfung: ok")
    print(f"Split-Auswahl: {split_info}")
    if warnings:
        print(f"\n{len(warnings)} Warnung(en):")
        for wmsg in warnings[:20]:
            print("  " + wmsg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
