"""Pro-Bild-Ansicht zum Nachprüfen: echte AGAR-Kästchen · Modell-Zahl · Grad-CAM.

Für jedes ausgewählte Val-Bild entsteht ein PNG mit drei Feldern:
  1. Foto mit den annotierten Kästchen aus AGAR (grün = Kolonie, rot = Defekt/Verunreinigung, zählt nicht)
     -> das ist die «Wahrheit», gegen die das Modell gemessen wird (y_true = Anzahl grüner Kästchen).
  2. Das Foto so, wie das Netz es sieht (Letterbox + Resize auf input_size) mit der vorhergesagten Zahl.
  3. Grad-CAM: welche Bildbereiche die vorhergesagte Zahl nach oben treiben (rot = starker Einfluss).
     Beim Dichtekarten-Modell (data.target: density) stattdessen die vorhergesagte Karte selbst.
     Ein gut zählendes Netz «leuchtet» auf den Kolonien, nicht auf Schalenrand, Aufdruck oder Hintergrund.
Dazu eine index.html-Galerie zum Durchklicken.

Die Zahlen kommen aus val_predictions.csv des Laufs (nichts wird neu bewertet; Testset bleibt unberührt).
Grad-CAM braucht den Checkpoint (experiments/runs/<run>/checkpoints/best.pt oder checkpoint_root/<run>/best.pt);
fehlt er oder --no-cam, entstehen nur Feld 1 und 2.

Beispiele:
  python scripts/inspect_images.py --run E00_baseline_cscs                 # 8 schlechteste + 4 beste
  python scripts/inspect_images.py --run E00_baseline_cscs --worst 20 --best 0
  python scripts/inspect_images.py --run E00_baseline_cscs --ids 15009 15346
  python scripts/inspect_images.py --run E00_baseline --no-cam             # ohne Checkpoint/GPU
Ausgabe: experiments/inspect/<run>/<image_id>.png und index.html
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfu.config import load_yaml  # noqa: E402
from cfu.paths import get_path  # noqa: E402


def select_rows(pred: pd.DataFrame, ids, worst: int, best: int) -> pd.DataFrame:
    if ids:
        return pred[pred["image_id"].isin([str(i) for i in ids])]
    p = pred.sort_values("abs_error", ascending=False)
    parts = [p.head(worst).assign(kind="schlecht")]
    if best:
        parts.append(p[p["y_true"] > 0].tail(best).assign(kind="gut"))  # beste Bilder mit mind. 1 Kolonie
    return pd.concat(parts)


def load_boxes(image_ids) -> pd.DataFrame:
    boxes = pd.read_csv(ROOT / "data" / "index" / "agar_boxes.csv.gz", dtype={"image_id": str})
    return boxes[boxes["image_id"].isin(set(image_ids))]


def gradcam_tools(run: str, cam_layer: str):
    """Modell + Grad-CAM laden; None, wenn kein Checkpoint da ist."""
    try:
        import torch  # noqa: F401
        from cfu.evaluate import load_run
        from cfu.explain import GradCAM
    except ImportError as e:
        print(f"(Kein Grad-CAM: {e})")
        return None
    try:
        cfg, model, _, device = load_run(run)
    except FileNotFoundError as e:
        print(f"(Kein Grad-CAM: {e})")
        return None
    layer = None
    if cam_layer == "layer3" and hasattr(model, "backbone"):
        layer = model.backbone.layer3[-1]  # 2x feinere Karte (24x24 statt 12x12 bei 384 px)
    return cfg, model, device, GradCAM(model, layer)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ids", nargs="*", help="bestimmte image_ids statt schlechteste/beste")
    ap.add_argument("--worst", type=int, default=8)
    ap.add_argument("--best", type=int, default=4)
    ap.add_argument("--no-cam", action="store_true", help="ohne Grad-CAM (kein Checkpoint/torch nötig)")
    ap.add_argument("--cam-layer", choices=["layer4", "layer3"], default="layer4",
                    help="ResNet: layer4 = letzter Block (grob, 12x12), layer3 = feiner (24x24)")
    ap.add_argument("--image-dir", help="Ordner mit <image_id>.jpg (Standard: prepared_root/<prepared>/images)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    run_dir = ROOT / "experiments" / "runs" / args.run
    cfg = load_yaml(run_dir / "config.yaml")
    pred = pd.read_csv(run_dir / "val_predictions.csv", dtype={"image_id": str})
    rows = select_rows(pred, args.ids, args.worst, args.best)
    if rows.empty:
        print("Keine passenden Bilder gefunden.")
        return 1
    image_dir = Path(args.image_dir) if args.image_dir else get_path("prepared_root") / cfg["data"]["prepared"] / "images"
    index = pd.read_csv(ROOT / "data" / "index" / "agar_index.csv", dtype={"image_id": str}).set_index("image_id")
    boxes = load_boxes(rows["image_id"])
    tools = None if args.no_cam else gradcam_tools(args.run, args.cam_layer)
    density = cfg["data"].get("target") == "density"
    if tools:
        import torch
        from cfu.data.dataset import build_transforms, to_counts
        from cfu.explain import overlay
        _, model, device, cam = tools
        nv = cfg["data"].get("normalize_values") or {}
        tf = build_transforms(cfg, False, nv.get("mean"), nv.get("std"))
        mean, std = tf.transforms[-1].mean, tf.transforms[-1].std

    out_dir = ROOT / "experiments" / "inspect" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for _, r in rows.iterrows():
        iid = r["image_id"]
        path = image_dir / f"{iid}.jpg"
        if not path.exists():
            print(f"[fehlt] {path}")
            continue
        img = Image.open(path).convert("RGB")
        sx = img.width / float(index.loc[iid, "width"])   # Kästchen sind in Original-Pixeln annotiert
        sy = img.height / float(index.loc[iid, "height"])
        b = boxes[boxes["image_id"] == iid]
        n_col = int(b["is_colony"].sum())

        ncols = 3 if tools else 2
        fig, ax = plt.subplots(1, ncols, figsize=(5.2 * ncols, 5.6))
        ax[0].imshow(img)
        for _, bb in b.iterrows():
            color = "#00d000" if bb["is_colony"] else "#ff2020"
            ax[0].add_patch(Rectangle((bb["x"] * sx, bb["y"] * sy), bb["w"] * sx, bb["h"] * sy,
                                      fill=False, lw=1.0, ec=color))
        ax[0].set_title(f"AGAR-Annotation: {n_col} Kolonien (grün)\n"
                        f"y_true = {r['y_true']:.0f} · {r.get('species', '')}", fontsize=10)

        err = r["y_pred"] - r["y_true"]
        ax[1].imshow(img.resize((cfg["data"]["input_size"],) * 2))
        ax[1].set_title(f"Modell sieht {cfg['data']['input_size']} px\n"
                        f"Vorhersage {r['y_pred']:.1f} · Fehler {err:+.1f}", fontsize=10,
                        color="#b00020" if abs(err) > max(3, 0.1 * r["y_true"]) else "#1b7f3b")
        if tools and density:
            # Dichtekarten-Modell: die Karte selbst zeigt, WO das Netz wie viele Kolonien sieht
            x = tf(img).unsqueeze(0).to(device)
            with torch.no_grad():
                dmap = model(x).float()
            y_map = float(to_counts(dmap.cpu().numpy(), "density")[0])
            heat = torch.nn.functional.interpolate(dmap, size=x.shape[-2:], mode="bilinear")[0, 0].clamp(min=0)
            heat = (heat / (heat.max() + 1e-8)).cpu().numpy()
            ax[2].imshow(overlay(x[0], heat, mean, std))
            ax[2].set_title(f"Vorhergesagte Dichtekarte\nrot = hier sieht das Netz Kolonien · Summe {y_map:.1f}", fontsize=10)
        elif tools:
            x = tf(img).unsqueeze(0).to(device)
            heat, out = cam(x)
            y_cam = float(to_counts(np.array([out]), cfg["data"].get("target", "log1p"))[0])
            ax[2].imshow(overlay(x[0], heat, mean, std))
            ax[2].set_title(f"Grad-CAM ({args.cam_layer})\nrot = treibt die Zahl hoch · Kontrolle {y_cam:.1f}", fontsize=10)
        for a in ax:
            a.axis("off")
        fig.suptitle(f"{args.run} · Bild {iid} · Dichte {r.get('density_bin', '')}", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(out_dir / f"{iid}.png", dpi=110)
        plt.close(fig)
        cards.append((r.get("kind", ""), iid, r["y_true"], r["y_pred"], err))
        print(f"[ok] {iid}: wahr {r['y_true']:.0f}, Modell {r['y_pred']:.1f}, Kästchen {n_col}")

    body = "".join(
        f"<div><h3>{html.escape(str(k))} · {iid}: wahr {t:.0f} · Modell {p:.1f} ({e:+.1f})</h3>"
        f"<img src='{iid}.png' style='max-width:100%'></div>" for k, iid, t, p, e in cards)
    (out_dir / "index.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>{args.run} – Bildansicht</title>"
        f"<body style='font-family:sans-serif;max-width:1700px;margin:auto'>"
        f"<h1>{args.run}: Nachprüfung pro Bild</h1><p>Grün = annotierte Kolonie (zählt), rot = Defekt/Verunreinigung "
        f"(zählt nicht). Grad-CAM: rot = Bereiche, die die Vorhersage erhöhen.</p>{body}</body>", encoding="utf-8")
    print("Galerie:", out_dir / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
