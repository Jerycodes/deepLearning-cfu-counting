"""Gemeinsames Schema für alle Datensätze (AGAR, Makrai).

Jede Zeile im Index beschreibt ein Bild. Spalten:

    image_id        eindeutige ID (AGAR: Dateiname ohne .jpg, Makrai: z.B. 'makrai_sp01_img01')
    source          'agar' | 'makrai'
    file            Pfad relativ zum Datensatz-Root (AGAR: dataset/123.jpg)
    subset          AGAR: bright | dark | vague | lowres   (Makrai: 'makrai')
    background      Hintergrund laut Annotation
    count_class     empty | countable | uncountable
    n_colonies      Zielgrösse: Anzahl Kolonien (uncountable: -1)
    n_defects       Anzahl Defect/Contamination-Boxen (zählen nicht als Kolonien)
    species         eine Spezies, 'mixed' (mehrere) oder 'none' (leer/uncountable)
    species_set     alle Spezies mit '|' getrennt
    n_species       Anzahl verschiedener Spezies
    width, height   Bildgrösse in Pixel (Original)
    box_median_rel  Median-Boxbreite relativ zur Bildbreite (Kolonie-Grösse)
    official_list   Name der offiziellen AGAR-Liste (higher_resolution_train, ...) oder ''
    official_split  train | val | none   (offizieller Split der AGAR-Autoren)
    dish_group      Gruppen-ID: Fotos derselben Petrischale teilen die ID (Leakage-Schutz)
    sample_id_json  sample_id aus dem Einzel-JSON (bei 438 Bildern ≠ Dateiname, Dateiname gilt)
"""
from __future__ import annotations

# Dichteklassen – für Stratifizierung, Metriken pro Dichte und die Konfusionsmatrix
DENSITY_BINS = [-0.5, 0.5, 10.5, 50.5, 100.5, 10_000]
DENSITY_LABELS = ["0", "1-10", "11-50", "51-100", ">100"]


def density_bin(n: float) -> str:
    """Koloniezahl -> Dichteklasse ('0', '1-10', '11-50', '51-100', '>100'); -1 -> 'uncountable'."""
    if n is None or n < 0:
        return "uncountable"
    for hi, label in zip(DENSITY_BINS[1:], DENSITY_LABELS):
        if n <= hi:
            return label
    return DENSITY_LABELS[-1]


# AGAR: Klassen über ID-Bereiche (AGAR_id_list.md im Datensatz)
AGAR_ID_RANGES = [
    ("empty", "bright", 1, 308), ("countable", "bright", 309, 1302), ("uncountable", "bright", 1303, 2088),
    ("empty", "dark", 2089, 2711), ("countable", "dark", 2712, 8709), ("uncountable", "dark", 8710, 11737),
    ("empty", "vague", 11738, 11760), ("countable", "vague", 11761, 12617), ("uncountable", "vague", 12618, 12731),
    ("empty", "lowres", 12732, 12993), ("countable", "lowres", 12994, 17417), ("uncountable", "lowres", 17418, 18000),
]

AGAR_SPECIES = ["S.aureus", "B.subtilis", "P.aeruginosa", "E.coli", "C.albicans"]
AGAR_DEFECT_CLASSES = {"Defect", "Contamination"}


def agar_class_and_subset(image_id: int) -> tuple[str, str]:
    for cls, subset, lo, hi in AGAR_ID_RANGES:
        if lo <= image_id <= hi:
            return cls, subset
    raise ValueError(f"AGAR-ID ausserhalb 1..18000: {image_id}")


INDEX_COLUMNS = [
    "image_id", "source", "file", "subset", "background", "count_class", "n_colonies", "n_defects",
    "species", "species_set", "n_species", "width", "height", "box_median_rel",
    "official_list", "official_split", "dish_group", "sample_id_json",
]
