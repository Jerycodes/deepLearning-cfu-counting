"""YOLO-Datensatz aus dem lower-res-Subset bauen (Zusatzexperiment «Detektion statt Regression»).

- Bilder: Symlinks auf die vorbereiteten 1024-px-Bilder (agar_lowres_1024), nichts wird kopiert.
- Labels: eine TXT pro Bild im YOLO-Format (Klasse 0 = Kolonie, cx cy w h normiert). Die Boxen stehen in
  Originalkoordinaten (data/index/agar_boxes.csv.gz) und werden mit der Originalgrösse aus agar_index.csv
  normiert; das Verkleinern auf 1024 px ändert die relativen Koordinaten nicht.
- Defect/Contamination-Boxen (is_colony == False) zählen nicht und werden weggelassen.
- Eine Klasse (alle Spezies = «Kolonie»), weil gezählt wird und die Regressionsmodelle die Spezies auch nicht kennen.
- Leere Platten bekommen eine leere Label-Datei (Ultralytics nutzt sie als Hintergrundbilder).
- Split grouped_v1: nur train und val. Testbilder werden weder verlinkt noch gelesen.

Aufruf: python scripts/extra/yolo_dataset.py [--out <Ordner>] [--check 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MAIN = Path("/Users/stirlingmuholland/Apps/deepLearning-cfu-counting")
IMG_SRC = MAIN / "data/raw/agar_lowres_1024/images"
OUT_DEFAULT = MAIN / "data/prepared/yolo_lowres"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-src", type=Path, default=IMG_SRC)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--check", type=int, default=4, help="so viele Bilder mit eingezeichneten Boxen speichern")
    args = ap.parse_args()

    split = pd.read_csv(REPO / "data/splits/grouped_v1.csv")
    split = split[(split.subset == "lowres") & split.split.isin(["train", "val"])]  # Test bleibt draussen
    assert "test" not in set(split.split)
    index = pd.read_csv(REPO / "data/index/agar_index.csv").set_index("image_id")
    boxes = pd.read_csv(REPO / "data/index/agar_boxes.csv.gz")
    boxes = boxes[boxes.is_colony.astype(str) == "True"]
    boxes = boxes[boxes.image_id.isin(split.image_id)]

    n_box = {}
    for part in ["train", "val"]:
        (args.out / "images" / part).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / part).mkdir(parents=True, exist_ok=True)
    grouped = dict(tuple(boxes.groupby("image_id")))
    for row in split.itertuples():
        iid, part = int(row.image_id), row.split
        src = args.img_src / f"{iid}.jpg"
        assert src.exists(), src
        dst = args.out / "images" / part / f"{iid}.jpg"
        if not dst.exists():
            dst.symlink_to(src)
        W, H = index.loc[iid, "width"], index.loc[iid, "height"]
        lines = []
        b = grouped.get(iid)
        if b is not None:
            for x, y, w, h in b[["x", "y", "w", "h"]].itertuples(index=False):
                # Boxen an den Bildrand klemmen (wenige ragen minimal hinaus)
                x0, y0 = max(0, x), max(0, y)
                x1, y1 = min(W, x + w), min(H, y + h)
                if x1 <= x0 or y1 <= y0:
                    continue
                cx, cy = (x0 + x1) / 2 / W, (y0 + y1) / 2 / H
                lines.append(f"0 {cx:.6f} {cy:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (args.out / "labels" / part / f"{iid}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_box[iid] = len(lines)
        assert len(lines) == row.n_colonies, (iid, len(lines), row.n_colonies)

    (args.out / "data.yaml").write_text(
        f"path: {args.out}\ntrain: images/train\nval: images/val\nnames:\n  0: colony\n"
    )
    s = split.assign(n_box=split.image_id.map(n_box))
    print(s.groupby("split").agg(bilder=("image_id", "size"), leer=("n_box", lambda v: int((v == 0).sum())),
                                 boxen=("n_box", "sum")))
    print(f"Datensatz: {args.out}")

    if args.check:
        draw_examples(args.out, s, args.check)


def draw_examples(out: Path, s: pd.DataFrame, k: int) -> None:
    """Labels visuell prüfen: Boxen aus den TXT-Dateien auf das 1024-px-Bild zeichnen."""
    from PIL import Image, ImageDraw

    dest = REPO / "experiments/extra/yolo/label_check"
    dest.mkdir(parents=True, exist_ok=True)
    tr = s[s.split == "train"]
    picks = [tr[tr.n_box.between(3, 10)], tr[tr.n_box.between(30, 60)], tr[tr.n_box > 150], tr[tr.n_box == 0]]
    for sub in picks[:k]:
        r = sub.sample(1, random_state=42).iloc[0]
        iid = int(r.image_id)
        im = Image.open(out / "images/train" / f"{iid}.jpg").convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        for line in (out / "labels/train" / f"{iid}.txt").read_text().split("\n"):
            if not line:
                continue
            _, cx, cy, w, h = map(float, line.split())
            d.rectangle([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], outline=(255, 0, 0), width=2)
        im.save(dest / f"{iid}_n{int(r.n_box)}.jpg", quality=85)
    print(f"Kontrollbilder: {dest}")


if __name__ == "__main__":
    main()
