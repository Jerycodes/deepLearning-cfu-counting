"""Kleiner synthetischer AGAR-Klon für Tests (gleiche Dateistruktur, winzige Bilder).

    python tests/synthetic_agar.py /tmp/agar_fake     # erzeugt dataset/, training_lists/

Enthält absichtlich Mehrfach-Fotos derselben «Schale» (gedreht, in zwei Subsets), damit die
Duplikat-Erkennung und der gruppierte Split getestet werden können.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SPECIES = ["S.aureus", "B.subtilis", "P.aeruginosa", "E.coli", "C.albicans"]
CAT_ID = {s: i for i, s in enumerate(SPECIES)}
CAT_ID["Defect"] = 5
CAT_ID["Contamination"] = 6
BG_ID = {"bright": 0, "dark": 1, "vague": 2, "lower-resolution": 3}
SIZE = 160


def _plate(rng, n, size=SIZE):
    """n Kolonie-Mittelpunkte in einer Kreisscheibe."""
    pts = []
    while len(pts) < n:
        p = rng.uniform(0.12, 0.88, 2) * size
        if np.hypot(*(p - size / 2)) < size * 0.4:
            pts.append(p)
    return np.array(pts)


def _draw(path, pts, size, bg):
    im = Image.new("RGB", (size, size), (20, 20, 20) if bg == "dark" else (210, 205, 190))
    d = ImageDraw.Draw(im)
    d.ellipse([size * 0.06, size * 0.06, size * 0.94, size * 0.94], outline=(120, 120, 120), width=2)
    for x, y in pts:
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(230, 200, 80))
    im.save(path, "JPEG", quality=85)


def make(root: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    ds = root / "dataset"
    ds.mkdir(parents=True, exist_ok=True)
    (root / "training_lists").mkdir(exist_ok=True)
    images, anns = [], []
    aid = 1
    plan = []  # (id, subset, class)
    plan += [(i, "lowres", "empty") for i in range(12732, 12740)]
    plan += [(i, "lowres", "countable") for i in range(12994, 13090)]
    plan += [(i, "lowres", "uncountable") for i in range(17418, 17424)]
    plan += [(i, "dark", "countable") for i in range(2712, 2760)]
    plan += [(i, "dark", "empty") for i in range(2089, 2093)]
    plan += [(i, "bright", "countable") for i in range(309, 321)]
    plates = {}
    dup_pairs = []
    for k, (iid, subset, cls) in enumerate(plan):
        size = SIZE if subset == "lowres" else SIZE + 40
        bg = "lower-resolution" if subset == "lowres" else subset
        if cls == "countable":
            # jede 4. lowres-Platte ist ein gedrehtes Zweitfoto einer früheren Platte (Duplikat)
            if subset == "lowres" and k % 4 == 3 and plates:
                src = plates[list(plates)[-2]]
                ang = rng.uniform(0, 2 * np.pi)
                c = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
                pts = (src["pts"] - SIZE / 2) @ c.T + SIZE / 2
                sp = src["species"]
                n = len(pts)
                dup_pairs.append((src["id"], iid))
            elif subset == "dark" and k % 5 == 2 and plates:
                src = plates[list(plates)[-1]]
                pts = (src["pts"] / SIZE) * size
                sp = src["species"]
                n = len(pts)
                dup_pairs.append((src["id"], iid))
            else:
                n = int(rng.choice([2, 4, 6, 9, 14, 22, 35, 60, 90]))
                pts = _plate(rng, n, size)
                sp = rng.choice(SPECIES, size=1 if rng.random() < 0.8 else 2, replace=False).tolist()
            plates[iid] = {"id": iid, "pts": pts, "species": sp}
            labels = []
            for j, (x, y) in enumerate(pts):
                lab = {"class": sp[j % len(sp)], "height": 8, "id": j + 1, "width": 8, "x": int(x - 4), "y": int(y - 4)}
                labels.append(lab)
                anns.append({"segmentation": [], "area": 64, "ignore": 0, "iscrowd": 0, "image_id": iid,
                             "bbox": [lab["x"], lab["y"], 8, 8], "category_id": CAT_ID[lab["class"]], "id": aid})
                aid += 1
            if k % 7 == 0:
                anns.append({"segmentation": [], "area": 64, "ignore": 0, "iscrowd": 0, "image_id": iid,
                             "bbox": [5, 5, 8, 8], "category_id": CAT_ID["Defect"], "id": aid})
                aid += 1
                labels.append({"class": "Defect", "height": 8, "id": len(labels) + 1, "width": 8, "x": 5, "y": 5})
            colonies = n
            classes = sp
        elif cls == "empty":
            pts, labels, colonies, classes = np.zeros((0, 2)), [], 0, [rng.choice(SPECIES)]
        else:
            pts, labels, colonies, classes = _plate(rng, 200, size), [], -1, [rng.choice(SPECIES)]
        _draw(ds / f"{iid}.jpg", pts, size, subset)
        with open(ds / f"{iid}.json", "w") as f:
            json.dump({"background": bg, "classes": list(classes), "colonies_number": colonies, "labels": labels,
                       "sample_id": iid + (1 if k % 9 == 0 else 0)}, f)  # einige falsche sample_ids wie im Original
        images.append({"id": iid, "license": 1, "file_name": f"{iid}.jpg", "width": size, "height": size,
                       "items_count": len(labels), "background_category_id": BG_ID[bg]})
    coco = {"info": {"description": "synthetic"}, "licenses": [{"id": 1}], "images": images, "type": "instances",
            "annotations": anns,
            "categories": [{"supercategory": "microbes", "id": CAT_ID[s], "name": s} for s in SPECIES]
            + [{"supercategory": "defects", "id": 5, "name": "Defect"}, {"supercategory": "defects", "id": 6, "name": "Contamination"}],
            "background_categories": [{"supercategory": "background", "id": v, "name": k} for k, v in BG_ID.items()]}
    with open(ds / "annotations.json", "w") as f:
        json.dump(coco, f)
    # offizielle Listen: zufällig 75/25 je Subset, nur countable (wie im Original, inkl. 'annotations.json'-Eintrag)
    for subset, prefix in [("lowres", "lower_resolution"), ("dark", "higher_resolution"), ("bright", "higher_resolution")]:
        ids = [str(i) for i, s, c in plan if s == subset and c == "countable"]
        rng.shuffle(ids)
        cut = int(0.75 * len(ids))
        for part, chunk in [("train", ids[:cut]), ("val", ids[cut:])]:
            p = root / "training_lists" / f"{prefix}_{part}.txt"
            old = json.load(open(p)) if p.exists() else ["annotations.json"]
            with open(p, "w") as f:
                json.dump(old + chunk, f)
    with open(root / "AGAR_id_list.md", "w") as f:
        f.write("synthetic\n")
    with open(root / "synthetic_duplicates.json", "w") as f:
        json.dump(dup_pairs, f)
    print(f"synthetischer AGAR-Klon: {len(images)} Bilder, {len(anns)} Boxen, {len(dup_pairs)} Duplikat-Paare -> {root}")


if __name__ == "__main__":
    make(Path(sys.argv[1]))
