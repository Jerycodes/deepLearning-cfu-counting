#!/usr/bin/env python3
"""Hypothese aus der Laborpraxis: Luftblasen, Partikel und Kontamination werden als Kolonien mitgezählt.

AGAR markiert solche Stellen mit eigenen Boxen (Label «Defect» bzw. «Contamination»); sie zählen nicht zur Koloniezahl.
Das Skript vergleicht auf Val (lower-res, grouped_v1) den Fehler von Platten mit und ohne solche Boxen – für die Baseline
und das finale Modell – und zeichnet Beispiele. Kein Training, kein Testset.

    python scripts/defect_examples.py --images <prepared_root>/agar_lowres_1024/images
    -> experiments/fehleranalyse/defekte_kontamination/ (platten.csv, vergleich.csv, beispiele.png)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"E00_baseline_cscs": "Baseline", "E16_density_r50": "finales Modell"}
EXAMPLES = ["13304", "16053", "15704", "15712"]  # 1–10 Kolonien, Modell zählt zu viel


def defect_table() -> pd.DataFrame:
    """Eine Zeile pro Val-Bild (lower-res) mit Anzahl Defekt-/Kontaminationsboxen und den Vorhersagen beider Modelle."""
    boxes = pd.read_csv(ROOT / "data/index/agar_boxes.csv.gz", dtype={"image_id": str})
    split = pd.read_csv(ROOT / "data/splits/grouped_v1.csv", dtype={"image_id": str})
    val = split[(split["split"] == "val") & (split["subset"] == "lowres")][["image_id"]]
    other = (boxes[boxes["is_colony"] == 0].groupby(["image_id", "label"]).size().unstack(fill_value=0)
             .reindex(columns=["Defect", "Contamination"], fill_value=0))
    tab = val.merge(other, left_on="image_id", right_index=True, how="left").fillna(0)
    for i, run in enumerate(RUNS):
        p = pd.read_csv(ROOT / f"experiments/runs/{run}/val_predictions.csv", dtype={"image_id": str})
        cols = ["image_id", "species", "y_true", "y_pred"] if i == 0 else ["image_id", "y_pred"]
        tab = tab.merge(p[cols].rename(columns={"y_pred": f"pred_{run}"}), on="image_id", how="inner", validate="one_to_one")
    tab["y_true"] = tab["y_true"].round()  # Rücktransformation aus log1p liefert z.B. 9.99999 statt 10
    tab["mit_defekt"] = (tab["Defect"] + tab["Contamination"]) > 0
    return tab


def compare(tab: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, label in RUNS.items():
        err = tab[f"pred_{run}"] - tab["y_true"]
        for name, lo, hi in [("1–10", 1, 10), ("11–50", 11, 50), ("51–100", 51, 100)]:
            sel = (tab["y_true"] >= lo) & (tab["y_true"] <= hi)
            a, b = err[sel & tab["mit_defekt"]], err[sel & ~tab["mit_defekt"]]
            rows.append({"Modell": f"{run} ({label})", "Kolonien": name, "n mit": len(a), "Bias mit": a.mean(),
                         "MAE mit": a.abs().mean(), "n ohne": len(b), "Bias ohne": b.mean(), "MAE ohne": b.abs().mean(),
                         "p (Mann-Whitney, Fehler mit Vorzeichen)": mannwhitneyu(a, b).pvalue if len(a) >= 3 else np.nan})
    return pd.DataFrame(rows)


def draw(tab: pd.DataFrame, images: Path, out: Path) -> None:
    boxes = pd.read_csv(ROOT / "data/index/agar_boxes.csv.gz", dtype={"image_id": str})
    index = pd.read_csv(ROOT / "data/index/agar_index.csv", dtype={"image_id": str}).set_index("image_id")
    fig, axes = plt.subplots(1, len(EXAMPLES), figsize=(4.2 * len(EXAMPLES), 4.9))
    for ax, iid in zip(axes, EXAMPLES):
        with Image.open(images / f"{iid}.jpg") as im:
            img = im.convert("RGB")
        s = img.size[0] / int(index.loc[iid, "width"])
        ax.imshow(img)
        for _, b in boxes[boxes["image_id"] == iid].iterrows():
            col = "cyan" if b["is_colony"] == 1 else "red"
            ax.add_patch(patches.Rectangle((b["x"] * s, b["y"] * s), b["w"] * s, b["h"] * s, fill=False, lw=1.6, ec=col))
        r = tab.set_index("image_id").loc[iid]
        kind = ", ".join(f"{int(r[k])}× {k}" for k in ("Defect", "Contamination") if r[k] > 0)
        ax.set_title(f"{iid} · {r['species']} · wahr {int(r['y_true'])}\nBaseline {r['pred_E00_baseline_cscs']:.1f} · "
                     f"finales Modell {r['pred_E16_density_r50']:.1f}\nrot: {kind}", fontsize=9)
        ax.axis("off")
    fig.suptitle("Wenige Kolonien und eine Stelle, die keine Kolonie ist (rot: Defekt im Agar oder Kontamination laut AGAR) – "
                 "beide Modelle zählen zu viel (cyan: Kolonien laut AGAR)", fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=110)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", type=Path, required=True, help="Ordner agar_lowres_1024/images")
    args = ap.parse_args(argv)
    out = ROOT / "experiments/fehleranalyse/defekte_kontamination"
    out.mkdir(parents=True, exist_ok=True)
    tab = defect_table()
    tab.to_csv(out / "platten.csv", index=False)
    cmp = compare(tab)
    cmp.to_csv(out / "vergleich.csv", index=False)
    print(cmp.round(3).to_string(index=False))
    draw(tab, args.images, out / "beispiele.png")
    print("gespeichert:", out)


if __name__ == "__main__":
    sys.exit(main())
