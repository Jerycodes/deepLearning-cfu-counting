"""Makrai et al. 2023 (figshare 22022540) als externer Generalisierungstest.

Erwartet den Ordner `makrai_prep/`, erzeugt mit `scripts/prepare_makrai.py` (aus den figshare-Originalen):
    images/<name>.jpg, labels.csv mit Spalten image (Dateiname), count, species, background, camera, pair_id, split

Alle 369 Bilder werden als EIN externer Testsatz behandelt (split = 'external'): Das Modell wird auf AGAR
trainiert und ausgewählt; Makrai sieht es erst ganz am Schluss («deployed»-Szenario: anderes Labor,
Smartphone-Fotos, 24 Spezies, 2–747 Kolonien).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from cfu.data.schema import INDEX_COLUMNS, density_bin


def makrai_index(makrai_root: str | Path) -> pd.DataFrame:
    root = Path(makrai_root)
    lab = pd.read_csv(root / "labels.csv")
    name_col = "image" if "image" in lab.columns else lab.columns[0]
    count_col = "count" if "count" in lab.columns else [c for c in lab.columns if "count" in c.lower()][0]
    df = pd.DataFrame({
        "image_id": "makrai_" + lab[name_col].astype(str).str.replace(r"\.jpg$", "", regex=True),
        "source": "makrai",
        "file": "images/" + lab[name_col].astype(str),
        "subset": "makrai",
        "background": lab["background"] if "background" in lab.columns else "unknown",
        "count_class": "countable",
        "n_colonies": lab[count_col].astype(int),
        "n_defects": 0,
        "species": lab["species"] if "species" in lab.columns else "unknown",
        "species_set": lab["species"] if "species" in lab.columns else "unknown",
        "n_species": 1,
        "width": lab["width"] if "width" in lab.columns else -1,
        "height": lab["height"] if "height" in lab.columns else -1,
        "box_median_rel": float("nan"),
        "official_list": "",
        "official_split": "none",
        "dish_group": (lab["plate_group"] if "plate_group" in lab.columns else lab.get("pair_id", pd.Series(range(len(lab))))).fillna("").astype(str),
        "sample_id_json": -1,
    })
    # Platten ohne erkannte Gruppe bekommen eine eigene ID
    df.loc[df["dish_group"] == "", "dish_group"] = "single_" + df.loc[df["dish_group"] == "", "image_id"]
    df["density_bin"] = df["n_colonies"].apply(density_bin)
    df["split"] = "external"
    # Zusatzspalten für die Fehleranalyse (nicht Teil des AGAR-Index): Handy-Modell und Platten-Paar
    # (dieselbe Platte einmal auf schwarzem, einmal auf weissem Hintergrund fotografiert)
    extra = []
    for col in ("camera", "pair_id"):
        if col in lab.columns:
            df[col] = lab[col].fillna("").astype(str)
            extra.append(col)
    return df[INDEX_COLUMNS + ["density_bin", "split"] + extra]
