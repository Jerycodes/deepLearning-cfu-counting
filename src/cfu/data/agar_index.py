"""AGAR-Rohdaten -> Index (eine Zeile pro Bild) und Box-Tabelle.

Quellen im Rohordner (agar_root):
    dataset/annotations.json   COCO-Datei: Bildgrössen, alle Boxen mit Kategorie (5 Spezies + Defect/Contamination)
    dataset/<id>.json          Einzel-JSON: background, classes, colonies_number, labels
    training_lists/*.txt       offizielle Train/Val-Listen der Autoren (JSON-Arrays mit IDs)

Erkenntnisse aus der Datenprüfung (Oktober 2026), die hier berücksichtigt sind:
    - colonies_number = Anzahl Mikroben-Boxen; Defect/Contamination-Boxen zählen nicht.
    - uncountable-Bilder haben colonies_number = -1 und keine Boxen.
    - 438 Einzel-JSONs tragen eine falsche sample_id; der Inhalt passt zum Dateinamen -> Dateiname gilt.
    - Die Listen enthalten den Eintrag 'annotations.json' (ignorieren) und decken nur countable-Bilder ab.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cfu.data.schema import AGAR_DEFECT_CLASSES, INDEX_COLUMNS, agar_class_and_subset


def load_coco(agar_root: Path) -> dict:
    with open(Path(agar_root) / "dataset" / "annotations.json") as f:
        return json.load(f)


def load_official_lists(agar_root: Path) -> dict[str, list[int]]:
    lists = {}
    for p in sorted((Path(agar_root) / "training_lists").glob("*.txt")):
        with open(p) as f:
            ids = [int(x) for x in json.load(f) if str(x).isdigit()]
        lists[p.stem] = ids
    return lists


def build_boxes(coco: dict) -> pd.DataFrame:
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    rows = []
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        rows.append((a["image_id"], cat[a["category_id"]], x, y, w, h))
    boxes = pd.DataFrame(rows, columns=["image_id", "label", "x", "y", "w", "h"])
    boxes["is_colony"] = ~boxes["label"].isin(AGAR_DEFECT_CLASSES)
    return boxes


def build_index(agar_root: str | Path, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Erzeugt (index, boxes) aus den AGAR-Rohdaten. dish_group wird später von duplicates.py gesetzt."""
    agar_root = Path(agar_root)
    coco = load_coco(agar_root)
    bg = {b["id"]: b["name"] for b in coco["background_categories"]}
    boxes = build_boxes(coco)

    img = pd.DataFrame(coco["images"])[["id", "file_name", "width", "height", "background_category_id"]]
    img = img.rename(columns={"id": "image_id"})
    img["background"] = img["background_category_id"].map(bg)

    col = boxes[boxes["is_colony"]]
    n_col = col.groupby("image_id").size()
    n_def = boxes[~boxes["is_colony"]].groupby("image_id").size()
    species_set = col.groupby("image_id")["label"].agg(lambda s: "|".join(sorted(set(s))))
    rel_w = (col["w"] / col["image_id"].map(img.set_index("image_id")["width"])).groupby(col["image_id"]).median()

    img["n_colonies_boxes"] = img["image_id"].map(n_col).fillna(0).astype(int)
    img["n_defects"] = img["image_id"].map(n_def).fillna(0).astype(int)
    img["species_set"] = img["image_id"].map(species_set).fillna("")
    img["n_species"] = img["species_set"].apply(lambda s: len(s.split("|")) if s else 0)
    img["species"] = img.apply(lambda r: "none" if r.n_species == 0 else ("mixed" if r.n_species > 1 else r.species_set), axis=1)
    img["box_median_rel"] = img["image_id"].map(rel_w).round(5)

    # Einzel-JSONs: colonies_number (-1 bei uncountable) und sample_id prüfen
    cn, sid = {}, {}
    for p in (agar_root / "dataset").glob("*.json"):
        if p.name == "annotations.json":
            continue
        with open(p) as f:
            d = json.load(f)
        fid = int(p.stem)
        cn[fid] = int(d.get("colonies_number", -1))
        sid[fid] = int(d.get("sample_id", fid))
    img["n_colonies"] = img["image_id"].map(cn).astype(int)
    img["sample_id_json"] = img["image_id"].map(sid).astype(int)

    cls = img["image_id"].apply(agar_class_and_subset)
    img["count_class"] = [c for c, _ in cls]
    img["subset"] = [s for _, s in cls]

    # offizielle Listen
    lists = load_official_lists(agar_root)
    img["official_list"] = ""
    img["official_split"] = "none"
    for name, ids in lists.items():
        sel = img["image_id"].isin(ids)
        if (img.loc[sel, "official_list"] != "").any():
            raise ValueError(f"Bild in mehreren offiziellen Listen: {name}")
        img.loc[sel, "official_list"] = name
        img.loc[sel, "official_split"] = name.rsplit("_", 1)[1]

    img["source"] = "agar"
    img["file"] = "dataset/" + img["file_name"]
    img["image_id"] = img["image_id"].astype(str)
    img["dish_group"] = -1  # wird von duplicates.assign_dish_groups gesetzt
    index = img[INDEX_COLUMNS].sort_values("image_id", key=lambda s: s.astype(int)).reset_index(drop=True)

    if verbose:
        mism = int((img["n_colonies"] != img["n_colonies_boxes"])[img["count_class"] != "uncountable"].sum())
        print(f"AGAR-Index: {len(index)} Bilder, {len(boxes)} Boxen ({int(boxes['is_colony'].sum())} Kolonien, "
              f"{int((~boxes['is_colony']).sum())} Defect/Contamination)")
        print(f"  Klassen: {index['count_class'].value_counts().to_dict()}")
        print(f"  Subsets: {index['subset'].value_counts().to_dict()}")
        print(f"  colonies_number != Kolonie-Boxen (ohne uncountable): {mism}")
        print(f"  sample_id im JSON != Dateiname: {int((img['sample_id_json'] != img['image_id'].astype(int)).sum())}")
        print(f"  offizielle Listen: { {k: len(v) for k, v in lists.items()} }")
    boxes["image_id"] = boxes["image_id"].astype(str)
    return index, boxes


def load_index(path: str | Path) -> pd.DataFrame:
    """Index laden, image_id immer als String."""
    df = pd.read_csv(path, dtype={"image_id": str, "official_list": str, "species_set": str})
    df["official_list"] = df["official_list"].fillna("")
    df["species_set"] = df["species_set"].fillna("")
    return df


def colony_centers(boxes: pd.DataFrame) -> dict[str, np.ndarray]:
    """{image_id: (n,2)-Array der Box-Mittelpunkte} – nur Kolonien, für die Duplikat-Erkennung."""
    col = boxes[boxes["is_colony"]]
    cx = col["x"] + col["w"] / 2
    cy = col["y"] + col["h"] / 2
    out = {}
    for iid, g in pd.DataFrame({"image_id": col["image_id"].astype(str), "cx": cx, "cy": cy}).groupby("image_id"):
        out[iid] = g[["cx", "cy"]].to_numpy(dtype=float)
    return out
