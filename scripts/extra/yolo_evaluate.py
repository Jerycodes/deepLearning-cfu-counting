"""Auswertung des YOLO-Zusatzexperiments auf Val (grouped_v1, lower-res, n=621). Kein Testset.

Schritte:
1. Detektionen auf allen Val-Bildern (conf >= 0.01) einmal rechnen und zwischenspeichern.
2. Zählung = Anzahl Boxen über der Konfidenzschwelle. Die Schwelle ist eine Val-Entscheidung: Die Val-Schalen-Gruppen
   werden zufällig (Seed 42) in zwei Hälften A/B geteilt; die Schwelle wird auf A gewählt (kleinste MAE) und auf B
   berichtet, und umgekehrt (Cross-Fitting). So hat jedes Val-Bild eine Zählung mit einer Schwelle, die nicht auf
   seiner eigenen Schale gewählt wurde, und der Vergleich mit E00/E16 läuft auf allen 621 Bildern.
3. Detektionsmetriken: mAP50, mAP50-95, Precision, Recall (Ultralytics-Val) plus eigene Precision/Recall pro Kolonie
   bei der gewählten Schwelle (IoU >= 0.5, gierige Zuordnung nach Konfidenz), gesamt und pro Dichteklasse.
4. Vergleich mit E00_baseline_cscs und E16_density_r50 auf denselben Bildern (cfu.metrics), Bootstrap über Schalen.
5. Plots.

Aufruf: python scripts/extra/yolo_evaluate.py --run yolo26n_1024
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from cfu.data.schema import DENSITY_LABELS, density_bin  # noqa: E402
from cfu.metrics import metrics_by_group, regression_metrics  # noqa: E402

MAIN = Path("/Users/stirlingmuholland/Apps/deepLearning-cfu-counting")
DATA = MAIN / "data/prepared/yolo_lowres"
RUNS = MAIN / "data/prepared/yolo_runs"
OUT = REPO / "experiments/extra/yolo"
GRID = np.round(np.arange(0.01, 0.951, 0.01), 2)
COMPARE = {"E00_baseline_cscs": "E00 Baseline (ResNet18)", "E16_density_r50": "E16 Dichtekarte (ResNet50)"}


def load_val() -> pd.DataFrame:
    s = pd.read_csv(REPO / "data/splits/grouped_v1.csv")
    s = s[(s.subset == "lowres") & (s.split == "val")].copy()
    rng = np.random.default_rng(42)
    groups = rng.permutation(s.dish_group.unique())
    half = {g: ("A" if i % 2 == 0 else "B") for i, g in enumerate(groups)}
    s["half"] = s.dish_group.map(half)
    return s.reset_index(drop=True)


def gt_boxes(iid: int, W: int, H: int) -> np.ndarray:
    rows = [l.split() for l in (DATA / "labels/val" / f"{iid}.txt").read_text().split("\n") if l]
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows, dtype=float)[:, 1:]
    cx, cy, w, h = a[:, 0] * W, a[:, 1] * H, a[:, 2] * W, a[:, 3] * H
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def predict(run: str, val: pd.DataFrame, imgsz: int, device: str) -> pd.DataFrame:
    cache = RUNS / run / "val_detections.csv.gz"
    if cache.exists():
        return pd.read_csv(cache)
    from ultralytics import YOLO

    model = YOLO(RUNS / run / "weights/best.pt")
    rows = []
    ids = list(val.image_id)
    # in kleinen Stücken: eine Liste wird von Ultralytics als ein einziger Batch behandelt (Speicher)
    for k in range(0, len(ids), 4):
        chunk = ids[k:k + 4]
        res = model.predict([str(DATA / "images/val" / f"{i}.jpg") for i in chunk], imgsz=imgsz, conf=0.01,
                            max_det=1000, device=device, verbose=False)
        for iid, r in zip(chunk, res):
            b = r.boxes
            for (x0, y0, x1, y1), c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy()):
                rows.append((int(iid), float(c), x0, y0, x1, y1))
    det = pd.DataFrame(rows, columns=["image_id", "conf", "x0", "y0", "x1", "y1"])
    det.to_csv(cache, index=False, float_format="%.2f")
    return det


def counts_at(det: pd.DataFrame, ids, thr: float) -> np.ndarray:
    c = det[det.conf >= thr].groupby("image_id").size()
    return np.array([c.get(i, 0) for i in ids])


def choose_threshold(det, sub: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    curve = [(t, regression_metrics(sub.n_colonies, counts_at(det, sub.image_id, t))["mae"]) for t in GRID]
    curve = pd.DataFrame(curve, columns=["conf", "mae"])
    return float(curve.loc[curve.mae.idxmin(), "conf"]), curve


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x0 = np.maximum(a[:, None, 0], b[None, :, 0]); y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2]); y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> int:
    """Anzahl True Positives: Vorhersagen (nach Konfidenz sortiert) gierig der besten freien GT-Box zuordnen."""
    if len(pred) == 0 or len(gt) == 0:
        return 0
    m = iou(pred, gt)
    used = np.zeros(len(gt), bool)
    tp = 0
    for i in range(len(pred)):
        row = np.where(used, -1, m[i])
        j = int(row.argmax())
        if row[j] >= thr:
            used[j] = True
            tp += 1
    return tp


def colony_pr(det, val, thr_of: dict) -> pd.DataFrame:
    rows = []
    for r in val.itertuples():
        d = det[(det.image_id == r.image_id) & (det.conf >= thr_of[r.image_id])].sort_values("conf", ascending=False)
        gt = gt_boxes(r.image_id, 1024, 1024)
        tp = match(d[["x0", "y0", "x1", "y1"]].to_numpy(), gt)
        rows.append({"image_id": r.image_id, "density_bin": r.density_bin, "tp": tp, "n_pred": len(d), "n_gt": len(gt)})
    return pd.DataFrame(rows)


def pr_table(m: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        tp, p, t = g.tp.sum(), g.n_pred.sum(), g.n_gt.sum()
        prec = tp / p if p else np.nan
        rec = tp / t if t else np.nan
        return pd.Series({"n_images": len(g), "n_gt": int(t), "n_pred": int(p), "tp": int(tp), "precision": prec,
                          "recall": rec, "f1": 2 * prec * rec / (prec + rec) if p and t else np.nan})
    rows = [agg(g).rename(b) for b, g in m.groupby("density_bin")] + [agg(m).rename("alle")]
    out = pd.DataFrame(rows)
    order = {l: i for i, l in enumerate(DENSITY_LABELS + ["alle"])}
    return out.sort_index(key=lambda s: s.map(order))


def bootstrap_diff(df: pd.DataFrame, a: str, b: str, n: int = 2000) -> list[float]:
    """95-%-KI der MAE-Differenz a - b, Resampling über Schalen-Gruppen (Mehrfachfotos hängen zusammen)."""
    rng = np.random.default_rng(42)
    g = df.groupby("dish_group")
    per = pd.DataFrame({"ea": g.apply(lambda x: (x[a] - x.y_true).abs().sum()),
                        "eb": g.apply(lambda x: (x[b] - x.y_true).abs().sum()), "n": g.size()})
    v = per.to_numpy()
    idx = rng.integers(0, len(v), (n, len(v)))
    s = v[idx].sum(1)
    d = (s[:, 0] - s[:, 1]) / s[:, 2]
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="yolo26n_1024")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    val = load_val()
    det = predict(args.run, val, args.imgsz, args.device)

    # --- Schwelle: Cross-Fitting über die Schalen-Hälften ---
    thr, curves = {}, []
    for pick, rep in [("A", "B"), ("B", "A")]:
        t, c = choose_threshold(det, val[val.half == pick])
        thr[rep] = t
        curves.append(c.assign(chosen_on=pick))
    t_all, c_all = choose_threshold(det, val)
    curves.append(c_all.assign(chosen_on="alle (nur Info)"))
    pd.concat(curves).to_csv(OUT / "threshold_curve.csv", index=False)
    val["thr"] = val.half.map(thr)
    val["y_pred_yolo"] = [counts_at(det, [i], t)[0] for i, t in zip(val.image_id, val.thr)]

    # --- Vergleich mit E00/E16 ---
    df = val.rename(columns={"n_colonies": "y_true"})[["image_id", "dish_group", "half", "density_bin", "species",
                                                       "y_true", "thr", "y_pred_yolo"]]
    for run in COMPARE:
        p = pd.read_csv(REPO / "experiments/runs" / run / "val_predictions.csv")[["image_id", "y_true", "y_pred"]]
        df = df.merge(p.rename(columns={"y_pred": f"y_pred_{run}", "y_true": f"yt_{run}"}), on="image_id", how="left")
        assert df[f"y_pred_{run}"].notna().all(), run
        assert np.allclose(df[f"yt_{run}"], df.y_true, atol=0.01), run
        df = df.drop(columns=f"yt_{run}")
    df.to_csv(OUT / "val_predictions.csv", index=False, float_format="%.3f")

    models = {"YOLO26n (Detektion)": "y_pred_yolo"} | {v: f"y_pred_{k}" for k, v in COMPARE.items()}
    rows, by_bin = [], []
    for scope, sub in [("val (alle 621, cross-fitted)", df), ("val Hälfte B (Schwelle aus A)", df[df.half == "B"]),
                       ("val Hälfte A (Schwelle aus B)", df[df.half == "A"])]:
        for name, col in models.items():
            m = regression_metrics(sub.y_true, sub[col])
            rows.append({"scope": scope, "model": name} | m)
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "comparison.csv", index=False, float_format="%.4f")
    for name, col in models.items():
        by_bin.append(metrics_by_group(df.rename(columns={col: "yp"}), "density_bin", y_pred="yp").assign(model=name))
    by_bin = pd.concat(by_bin)
    by_bin.to_csv(OUT / "mae_by_density.csv", index=False, float_format="%.4f")

    # --- Detektionsmetriken ---
    pr = pr_table(colony_pr(det, val, dict(zip(val.image_id, val.thr))))
    pr.to_csv(OUT / "colony_precision_recall.csv", float_format="%.4f")
    from ultralytics import YOLO

    v = YOLO(RUNS / args.run / "weights/best.pt").val(data=str(DATA / "data.yaml"), split="val", imgsz=args.imgsz,
                                                      batch=4, device=args.device, max_det=1000, plots=False,
                                                      project=str(RUNS / args.run), name="val_eval", exist_ok=True,
                                                      verbose=False)
    det_metrics = {"mAP50": float(v.box.map50), "mAP50_95": float(v.box.map), "precision_ultralytics": float(v.box.mp),
                   "recall_ultralytics": float(v.box.mr)}

    ci = {f"mae_diff_yolo_minus_{k}_ci95": bootstrap_diff(df, "y_pred_yolo", f"y_pred_{k}") for k in COMPARE}
    summary = {"run": args.run, "thresholds": {"chosen_on_A_used_for_B": thr["B"], "chosen_on_B_used_for_A": thr["A"],
                                               "best_on_all_val_info_only": t_all},
               "n_val": int(len(df)), "n_half_A": int((df.half == "A").sum()), "n_half_B": int((df.half == "B").sum()),
               "detection": det_metrics,
               "colony_pr_at_threshold": pr.loc["alle"].to_dict(), "bootstrap_dish_groups": ci,
               "counting": {r["model"]: {k: r[k] for k in ["mae", "rmse", "smape", "r2", "bias",
                                                         "acc_within_3_or_10pct"]}
                            for r in comp[comp.scope.str.startswith("val (alle")].to_dict("records")}}
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(comp.to_string())
    print(by_bin.to_string())
    print(pr.to_string())

    plots(args.run, df, det, by_bin, models)


def plots(run, df, det, by_bin, models) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    # wahr vs. vorhergesagt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharex=True, sharey=True)
    for ax, (name, col) in zip(axes, models.items()):
        m = regression_metrics(df.y_true, df[col])
        ax.scatter(df.y_true, df[col], s=8, alpha=0.5)
        ax.plot([0, 300], [0, 300], "k--", lw=1)
        ax.set_xscale("symlog", linthresh=10); ax.set_yscale("symlog", linthresh=10)
        ax.set_title(f"{name}\nMAE {m['mae']:.2f}, sMAPE {m['smape']:.1f} %")
        ax.set_xlabel("wahre Anzahl")
    axes[0].set_ylabel("vorhergesagte Anzahl")
    fig.tight_layout(); fig.savefig(OUT / "true_vs_pred.png", dpi=120); plt.close(fig)

    # MAE pro Dichteklasse
    piv = by_bin.pivot(index="density_bin", columns="model", values="mae").reindex(DENSITY_LABELS)[list(models)]
    ax = piv.plot.bar(figsize=(9, 5), rot=0)
    ax.set_ylabel("MAE (Kolonien)"); ax.set_xlabel("Dichteklasse (wahre Anzahl)")
    ax.set_title("MAE pro Dichteklasse, Val lower-res (n=621)")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.1f", fontsize=7)
    ax.figure.tight_layout(); ax.figure.savefig(OUT / "mae_by_density.png", dpi=120); plt.close(ax.figure)

    # Lernkurven
    rc = pd.read_csv(RUNS / run / "results.csv")
    rc.columns = rc.columns.str.strip()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for k in ["box_loss", "cls_loss"]:
        for p, ls in [("train", "-"), ("val", "--")]:
            col = f"{p}/{k}"
            if col in rc:
                axes[0 if k == "box_loss" else 1].plot(rc.epoch, rc[col], ls, label=p)
    axes[0].set_title("Box-Loss"); axes[1].set_title("Klassifikations-Loss")
    for col, lab in [("metrics/mAP50(B)", "mAP50"), ("metrics/mAP50-95(B)", "mAP50-95"),
                     ("metrics/precision(B)", "Precision"), ("metrics/recall(B)", "Recall")]:
        if col in rc:
            axes[2].plot(rc.epoch, rc[col], label=lab)
    axes[2].set_title("Val-Metriken")
    for ax in axes:
        ax.set_xlabel("Epoche"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "learning_curves.png", dpi=120); plt.close(fig)

    # Beispiele: dünn, dicht, verschmolzen (stärkste Überlappung der GT-Boxen), grösster Fehler
    df = df.assign(err=df.y_pred_yolo - df.y_true)
    overlap = {}
    for r in df[df.y_true >= 20].itertuples():
        g = gt_boxes(r.image_id, 1024, 1024)
        m = iou(g, g); np.fill_diagonal(m, 0)
        overlap[r.image_id] = float((m.max(1) > 0.1).mean())
    df["overlap"] = df.image_id.map(overlap)
    thin = df[df.density_bin == "1-10"].sort_values("err", key=abs).iloc[len(df[df.density_bin == "1-10"]) // 2]
    dense = df[df.density_bin == ">100"].sort_values("y_true").iloc[-1]
    merged = df.dropna(subset=["overlap"]).sort_values("overlap").iloc[-1]
    worst = df.loc[df.err.abs().idxmax()]
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for ax, (title, r) in zip(axes.ravel(), [("dünn", thin), ("dicht", dense), ("verschmolzen", merged),
                                             ("grösster Fehler", worst)]):
        iid = int(r.image_id)
        ax.imshow(Image.open(DATA / "images/val" / f"{iid}.jpg"))
        for x0, y0, x1, y1 in gt_boxes(iid, 1024, 1024):
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=0.6))
        d = det[(det.image_id == iid) & (det.conf >= r.thr)]
        for x0, y0, x1, y1 in d[["x0", "y0", "x1", "y1"]].to_numpy():
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="lime", lw=0.6, ls="--"))
        ax.set_title(f"{title}: Bild {iid}, wahr {int(r.y_true)}, YOLO {int(r.y_pred_yolo)}, "
                     f"E16 {r.y_pred_E16_density_r50:.0f}", fontsize=11)
        ax.axis("off")
    fig.suptitle("rot = Annotation, grün gestrichelt = YOLO über Schwelle", fontsize=12)
    fig.tight_layout(); fig.savefig(OUT / "examples.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
