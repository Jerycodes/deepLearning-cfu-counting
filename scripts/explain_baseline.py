"""Erklärbarkeit der Baseline: Grad-CAM vs. Integrated Gradients, mit Sanity Check und Kolonie-Boxen.

Frage: Schaut das Regressionsnetz beim Zählen auf die Kolonien? Grad-CAM liefert grobe Regionen
(letzter Block: 12×12 Zellen bei 384 px, eine Zelle = 32 px ≈ 1–2 Kolonien). Integrated Gradients (IG) bewertet
jedes Pixel einzeln – die Karte besteht aus Punkten und kann einzelne Kolonien treffen.

Was gemessen wird (nur Val-Bilder, kein Training, kein Testset):
- Anteil der (positiven) Erklärungsmasse innerhalb der AGAR-Kolonie-Boxen, verglichen mit dem Flächenanteil
  der Boxen. Ein Verhältnis («Lift») von 1 entspricht Zufall; > 1 heisst: die Methode zeigt auf Kolonien.
- Completeness von IG: Summe der Attributionen = f(Bild) − f(Baseline) (log1p-Ausgabe), Rest wird protokolliert.
- Sanity Check (Adebayo et al. 2018, wie im Notebook der Vorlesung): dieselben Erklärungen für ein Netz mit
  zufälligen Gewichten. Sieht die Karte gleich aus, erklärt sie nicht das gelernte Modell.

    python scripts/explain_baseline.py --run E00_baseline --images <agar_lowres_1024>/images --n 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from scipy.ndimage import maximum_filter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cfu.data.dataset import build_transforms  # noqa: E402
from cfu.evaluate import load_run  # noqa: E402
from cfu.explain import GradCAM, integrated_gradients  # noqa: E402
from cfu.models import build_model  # noqa: E402

# Vorab festgelegte Beispiele (aus der Fehleranalyse in Teil 11, alle Val):
# Einzelkolonie, kontrastarme B. subtilis, dichte Mischkultur, Mischkultur mit vermutetem Label-Rauschen.
SHOWCASE = ["16129", "13358", "15346", "15009"]


def box_mask(boxes: pd.DataFrame, orig_w: int, orig_h: int, size: int) -> np.ndarray:
    """Kolonie-Boxen (Originalpixel) auf die Netzeingabe abbilden: PadToSquare + Resize."""
    s = max(orig_w, orig_h)
    off_x, off_y = (s - orig_w) / 2, (s - orig_h) / 2
    k = size / s
    mask = np.zeros((size, size), dtype=bool)
    for x, y, w, h in boxes[["x", "y", "w", "h"]].to_numpy(dtype=float):
        x0, y0 = int(np.floor((x + off_x) * k)), int(np.floor((y + off_y) * k))
        x1, y1 = int(np.ceil((x + w + off_x) * k)), int(np.ceil((y + h + off_y) * k))
        mask[max(y0, 0):min(y1, size), max(x0, 0):min(x1, size)] = True
    return mask


def energy_in(mask: np.ndarray, heat: np.ndarray) -> float:
    total = float(heat.sum())
    return float((heat * mask).sum() / total) if total > 0 else float("nan")


def downsample(a: np.ndarray, f: int = 8) -> np.ndarray:
    h, w = a.shape
    return a[: h // f * f, : w // f * f].reshape(h // f, f, w // f, f).mean((1, 3))


def ig_map(model, x, baseline, steps):
    attr, stats = integrated_gradients(model, x, baseline, steps=steps)
    if abs(stats["completeness_residual"]) > 0.05 * max(abs(stats["output_difference"]), 0.1):
        attr, stats = integrated_gradients(model, x, baseline, steps=steps * 2)
    return attr[0].sum(0).numpy(), stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="E00_baseline")
    ap.add_argument("--images", type=Path, required=True, help="Ordner agar_lowres_1024/images")
    ap.add_argument("--n", type=int, default=30, help="zusätzliche Val-Bilder für die Messung (stratifiziert, Seed 42)")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    torch.manual_seed(42)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    cfg, model, run_dir, device = load_run(args.run, torch.device("cpu"))
    tf = build_transforms(cfg, train=False)
    size = int(cfg["data"]["input_size"])
    out = args.out or ROOT / "experiments" / "explainability" / args.run
    out.mkdir(parents=True, exist_ok=True)

    # Kontrollnetz für den Sanity Check: gleiche Architektur, zufällige Gewichte, kein Vortraining.
    rcfg = json.loads(json.dumps(cfg))
    rcfg["model"]["pretrained"] = False
    torch.manual_seed(0)
    random_model = build_model(rcfg).eval()

    pred = pd.read_csv(run_dir / "val_predictions.csv", dtype={"image_id": str}).set_index("image_id")
    index = pd.read_csv(ROOT / "data" / "index" / "agar_index.csv", dtype={"image_id": str}).set_index("image_id")
    boxes = pd.read_csv(ROOT / "data" / "index" / "agar_boxes.csv.gz", dtype={"image_id": str})
    boxes = boxes[boxes["is_colony"]]

    # Stichprobe: Val-Bilder mit Kolonien, stratifiziert nach Dichteklasse (leere Platten haben keine Boxen).
    pool = pred[(pred["y_true"] >= 1) & ~pred.index.isin(SHOWCASE)].copy()
    quota = {"1-10": 10, "11-50": 12, "51-100": 6, ">100": 2}
    sample = []
    for b, k in quota.items():
        cand = pool[pool["density_bin"] == b]
        sample += list(cand.sample(min(k, len(cand)), random_state=42).index)
    sample = sample[: args.n]
    ids = SHOWCASE + sample
    have = [i for i in ids if (args.images / f"{i}.jpg").exists()]
    if missing := sorted(set(ids) - set(have)):
        print("Bilder fehlen (übersprungen):", missing)

    rows, showcase = [], {}
    cam_trained, cam_random = GradCAM(model), GradCAM(random_model)
    try:
        for n, image_id in enumerate(have, 1):
            with Image.open(args.images / f"{image_id}.jpg") as src:
                img = src.convert("RGB")
            x = tf(img).unsqueeze(0)
            with torch.no_grad():
                p = float(np.expm1(model(x).item()))
            ref = float(pred.loc[image_id, "y_pred"])
            if abs(p - ref) > 0.05 * max(ref, 1.0):
                raise SystemExit(f"{image_id}: Vorhersage {p:.2f} weicht von val_predictions ({ref:.2f}) ab – falscher Checkpoint?")
            blurred = tf(img.filter(ImageFilter.GaussianBlur(radius=16))).unsqueeze(0)
            cam, _ = cam_trained(x)
            ig, st = ig_map(model, x, blurred, args.steps)
            cam_r, _ = cam_random(x)
            ig_r, st_r = ig_map(random_model, x, blurred, args.steps)
            meta = index.loc[image_id]
            mask = box_mask(boxes[boxes["image_id"] == image_id], int(meta["width"]), int(meta["height"]), size)
            area = float(mask.mean())
            pos, pos_r = np.clip(ig, 0, None), np.clip(ig_r, 0, None)
            row = {
                "image_id": image_id, "showcase": image_id in SHOWCASE, "species": pred.loc[image_id, "species"],
                "density_bin": pred.loc[image_id, "density_bin"], "y_true": float(pred.loc[image_id, "y_true"]),
                "y_pred": p, "box_area_fraction": area,
                "gradcam_in_boxes": energy_in(mask, cam), "ig_pos_in_boxes": energy_in(mask, pos),
                "gradcam_random_in_boxes": energy_in(mask, cam_r), "ig_pos_random_in_boxes": energy_in(mask, pos_r),
                "sanity_rho_gradcam": float(spearmanr(downsample(cam).ravel(), downsample(cam_r).ravel())[0]),
                "sanity_rho_ig": float(spearmanr(downsample(np.abs(ig)).ravel(), downsample(np.abs(ig_r)).ravel())[0]),
                "ig_output_difference": st["output_difference"], "ig_attribution_sum": st["attribution_sum"],
                "ig_completeness_residual": st["completeness_residual"], "ig_steps": st["steps"],
            }
            rows.append(row)
            if image_id in SHOWCASE:
                showcase[image_id] = dict(img=np.asarray(img.resize((size, size))), cam=cam, ig=ig, ig_r=ig_r, mask=mask, row=row)
            print(f"[{n}/{len(have)}] {image_id}: wahr {row['y_true']:.0f}, vorhergesagt {p:.1f} | in Boxen "
                  f"Grad-CAM {row['gradcam_in_boxes']:.2f}, IG {row['ig_pos_in_boxes']:.2f} (Fläche {area:.2f})", flush=True)
    finally:
        cam_trained.close(); cam_random.close()

    df = pd.DataFrame(rows)
    for m in ["gradcam", "ig_pos", "gradcam_random", "ig_pos_random"]:
        df[f"lift_{m}"] = df[f"{m}_in_boxes"] / df["box_area_fraction"]
    df.to_csv(out / "explanations_in_boxes.csv", index=False)

    # Abbildung: pro Beispielbild Original + Boxen, Grad-CAM, IG (Punkte), IG des Zufallsnetzes.
    fig, axes = plt.subplots(len(showcase), 4, figsize=(15.5, 4.0 * len(showcase)))
    for r, (image_id, d) in enumerate(showcase.items()):
        row = d["row"]
        gray = d["img"].mean(2) / 255.0
        ax = axes[r, 0]; ax.imshow(d["img"]); ax.contour(d["mask"], levels=[0.5], colors="cyan", linewidths=0.6)
        ax.set_title(f"{image_id} · {row['species']} · wahr {row['y_true']:.0f}, vorhergesagt {row['y_pred']:.1f}\n(cyan: AGAR-Boxen)", fontsize=9)
        ax = axes[r, 1]; ax.imshow(gray, cmap="gray"); ax.imshow(d["cam"], cmap="jet", alpha=0.45, vmin=0, vmax=1)
        ax.set_title(f"Grad-CAM (Regionen) · in Boxen {row['gradcam_in_boxes']:.0%}", fontsize=9)
        for ax, key, label in [(axes[r, 2], "ig", f"Integrated Gradients (Punkte) · in Boxen {row['ig_pos_in_boxes']:.0%}"),
                               (axes[r, 3], "ig_r", f"Sanity Check: IG, Netz mit Zufallsgewichten · {row['ig_pos_random_in_boxes']:.0%}")]:
            a = maximum_filter(np.clip(d[key], 0, None), size=3)   # nur für die Darstellung: Punkte sichtbar machen
            lim = float(np.quantile(a[a > 0], 0.995)) if (a > 0).any() else 1.0
            rgba = plt.cm.Reds(np.clip(a / lim, 0, 1)); rgba[..., 3] = np.clip(a / lim, 0, 1) ** 0.6
            ax.imshow(gray, cmap="gray"); ax.imshow(rgba)
            ax.contour(d["mask"], levels=[0.5], colors="cyan", linewidths=0.35, alpha=0.7)
            ax.set_title(label, fontsize=9)
        for ax in axes[r]:
            ax.axis("off")
    areas = ", ".join(f"{d['row']['box_area_fraction']:.0%}" for d in showcase.values())
    fig.suptitle(f"{args.run}: Wo «schaut» das Netz hin? (Flächenanteil der Boxen je Bild: {areas})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "gradcam_vs_ig.png", dpi=95)
    plt.close(fig)

    summary = {
        "run": args.run, "n_images": len(df), "steps": args.steps, "ig_baseline": "GaussianBlur radius 16",
        "median_box_area_fraction": float(df["box_area_fraction"].median()),
        "median_gradcam_in_boxes": float(df["gradcam_in_boxes"].median()),
        "median_ig_pos_in_boxes": float(df["ig_pos_in_boxes"].median()),
        "median_gradcam_random_in_boxes": float(df["gradcam_random_in_boxes"].median()),
        "median_ig_pos_random_in_boxes": float(df["ig_pos_random_in_boxes"].median()),
        "median_lift_gradcam": float(df["lift_gradcam"].median()), "median_lift_ig": float(df["lift_ig_pos"].median()),
        "median_lift_ig_random": float(df["lift_ig_pos_random"].median()),
        "share_images_ig_better_than_gradcam": float((df["ig_pos_in_boxes"] > df["gradcam_in_boxes"]).mean()),
        "median_sanity_rho_gradcam": float(df["sanity_rho_gradcam"].median()),
        "median_sanity_rho_ig": float(df["sanity_rho_ig"].median()),
        "max_abs_completeness_residual": float(df["ig_completeness_residual"].abs().max()),
        "showcase": SHOWCASE,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
