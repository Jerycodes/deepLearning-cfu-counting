"""YOLO auf den AGAR-Kolonie-Boxen feintunen (Zusatzexperiment «Detektion statt Regression»).

Vortrainiert auf COCO (Ultralytics-Gewichte), eine Klasse «colony», Split grouped_v1 (train/val, kein Test).
Checkpoint-Wahl nach Val-Fitness (Ultralytics: mAP50-95 gewichtet), Early Stopping über `patience`.

Augmentation (bewusst gesetzt, analog zu den Regressionsexperimenten: label-erhaltend, keine Crops):
- mosaic=0: Mosaic setzt vier Bildausschnitte zusammen und schneidet Kolonien an den Kachelgrenzen ab;
  ausserdem sähe das Modell nie eine ganze Schale, gezählt wird aber immer die ganze Schale.
- translate=0, scale=0: Verschieben schiebt Kolonien aus dem Bild, Skalieren verändert die Koloniegrösse
  (Kolonien sind klein, Median ~45 px bei 1024 px, dichte Platten ~10 px; Verkleinern würde sie verschwinden lassen).
- degrees=0: Beliebige Drehung vergrössert achsenparallele Boxen (Box um die gedrehte Box); 90-Grad-Symmetrie
  deckt flipud+fliplr teilweise ab.
- fliplr=0.5, flipud=0.5: Schalen haben keine Vorzugsrichtung, Boxen bleiben exakt.
- HSV-Jitter moderat (wie Farbjitter in den Regressionsexperimenten), mixup/cutmix/copy_paste=0.

Aufruf:
  python scripts/extra/yolo_train.py --model yolo26s.pt --epochs 30 --imgsz 1024 --batch 8 --name yolo26s_1024
  python scripts/extra/yolo_train.py --fraction 0.1 --epochs 1 --name timing   # Zeitmessung
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

from ultralytics import YOLO

REPO = Path(__file__).resolve().parents[2]
MAIN = Path("/Users/stirlingmuholland/Apps/deepLearning-cfu-counting")
DATA = MAIN / "data/prepared/yolo_lowres/data.yaml"
PROJECT = MAIN / "data/prepared/yolo_runs"  # Gewichte und Ultralytics-Ausgaben ausserhalb von Git


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", required=True)
    ap.add_argument("--project", default=str(PROJECT))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    if args.resume:
        model = YOLO(Path(args.project) / args.name / "weights/last.pt")
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
            fraction=args.fraction, patience=args.patience, workers=args.workers,
            project=args.project, name=args.name, exist_ok=False,
            seed=42, deterministic=True, single_cls=True, max_det=1000, cache=False, plots=True,
            # Augmentation (Begründung im Modulkopf)
            mosaic=0.0, close_mosaic=0, translate=0.0, scale=0.0, degrees=0.0, shear=0.0, perspective=0.0,
            fliplr=0.5, flipud=0.5, hsv_h=0.01, hsv_s=0.3, hsv_v=0.3, mixup=0.0, cutmix=0.0, copy_paste=0.0,
        )
    dt = time.time() - t0
    info = {"name": args.name, "model": args.model, "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch,
            "fraction": args.fraction, "device": args.device, "seconds": round(dt), "machine": platform.machine(),
            "platform": platform.platform()}
    out = Path(args.project) / args.name / "train_info.json"
    out.write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
