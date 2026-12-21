"""Training eines Experiments.

    python -m cfu.train --config configs/experiments/E00_baseline.yaml
    python -m cfu.train --config E00_baseline --set train.epochs=3 --set data.input_size=224 --name E00_quick
    python -m cfu.train --config E00_baseline --smoke        # 2 Mini-Epochen zum Testen der Pipeline

Ablauf (Folien Woche 3/4): Seeds -> Daten (Train mit Augmentation, Val ohne) -> Modell -> Loss -> Optimizer + Scheduler
-> pro Epoche train_one_epoch / evaluate -> bestes Checkpoint nach Val-Metrik -> Early Stopping
-> Lernkurven, Val-Vorhersagen, summary.json, Zeile in results.csv, Eintrag im Journal.
Das Testset wird hier NIE angefasst (dafür: cfu.evaluate --final).
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cfu import repo_root
from cfu.config import dump_config, load_config, parse_value, set_by_dotted
from cfu.data.dataset import build_loaders, to_counts
from cfu.engine import build_loss, predict, train_one_epoch
from cfu.metrics import format_metrics, regression_metrics
from cfu.models import build_model, model_summary
from cfu.paths import get_path
from cfu.tracking import RunTracker
from cfu.utils import Timer, file_lock, get_device, git_commit, now_str, set_seed


def build_optimizer(model, tr: dict):
    params = [p for p in model.parameters() if p.requires_grad]
    name = tr.get("optimizer", "adamw").lower()
    if name == "adamw":
        return torch.optim.AdamW(params, lr=float(tr["lr"]), weight_decay=float(tr.get("weight_decay", 1e-4)))
    if name == "adam":
        return torch.optim.Adam(params, lr=float(tr["lr"]), weight_decay=float(tr.get("weight_decay", 0)))
    if name == "sgd":
        return torch.optim.SGD(params, lr=float(tr["lr"]), momentum=float(tr.get("momentum", 0.9)),
                               weight_decay=float(tr.get("weight_decay", 1e-4)))
    raise ValueError(f"Unbekannter Optimizer: {name}")


def build_scheduler(optimizer, tr: dict):
    name = (tr.get("scheduler") or "none").lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(tr["epochs"]))
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=3)
    if name == "none":
        return None
    raise ValueError(f"Unbekannter Scheduler: {name}")


def run(cfg: dict, smoke: bool = False) -> dict:
    timer = Timer()
    tr, data = cfg["train"], cfg["data"]
    set_seed(int(tr.get("seed", 42)))
    device = get_device()
    print(f"[{now_str()}] Experiment {cfg['name']} auf {device} | Git {git_commit() or '-'}")
    if cfg.get("hypothesis"):
        print("Hypothese:", cfg["hypothesis"].strip())

    tracker = RunTracker(cfg)
    loaders = build_loaders(cfg)
    dump_config(cfg, tracker.run_dir / "config.yaml")
    model = build_model(cfg).to(device)
    print(model_summary(model))
    loss_fn = build_loss(tr.get("loss", "l1"), float(tr.get("count_weight", 1.0)))
    optimizer = build_optimizer(model, tr)
    scheduler = build_scheduler(optimizer, tr)
    use_amp = bool(tr.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    max_batches = 2 if smoke else None
    epochs = 2 if smoke else int(tr["epochs"])
    patience = int(tr.get("early_stopping_patience", 0) or 0)
    select = tr.get("select_metric", "val_mae")
    target = data.get("target", "log1p")

    best = {"score": float("inf"), "epoch": 0}
    bad_epochs = 0
    ckpt = tracker.run_dir / "checkpoints" / "best.pt"
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, loaders["train"], loss_fn, optimizer, device, scaler, max_batches)
        y_t, y_p, idx, val_loss = predict(model, loaders["val"], device, loss_fn, max_batches)
        m = regression_metrics(to_counts(y_t, target), to_counts(y_p, target))
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val_loss) if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau) else scheduler.step()
        row = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
               "val_mae": round(m["mae"], 4), "val_rmse": round(m["rmse"], 4), "val_smape": round(m["smape"], 3),
               "val_r2": round(m["r2"], 4), "lr": lr, "seconds": round(time.time() - t0, 1)}
        tracker.log_epoch(row)
        score = row[select] if select in row else val_loss
        improved = score < best["score"]
        if improved:
            best = {"score": score, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **{f"val_{k}": v for k, v in m.items()}}
            torch.save(model.state_dict(), ckpt)
            bad_epochs = 0
        else:
            bad_epochs += 1
        print(f"Epoche {epoch:3d}/{epochs} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"MAE {m['mae']:.2f} | sMAPE {m['smape']:.1f}% | lr {lr:.2e} | {row['seconds']}s{'  *' if improved else ''}")
        if patience and bad_epochs >= patience:
            print(f"Early Stopping: {select} hat sich {patience} Epochen nicht verbessert (beste Epoche {best['epoch']}).")
            break

    # bestes Modell laden, Val-Vorhersagen für die Fehleranalyse sichern
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    y_t, y_p, idx, val_loss = predict(model, loaders["val"], device, loss_fn, max_batches)
    val_tab = loaders["val_table"].reset_index(drop=True).iloc[idx]
    pred_df = val_tab[["image_id", "subset", "species", "background", "count_class", "density_bin", "dish_group"]].copy()
    pred_df["y_true"] = to_counts(y_t, target)
    pred_df["y_pred"] = to_counts(y_p, target)
    pred_df["abs_error"] = (pred_df["y_pred"] - pred_df["y_true"]).abs()
    tracker.save_predictions(pred_df.sort_values("abs_error", ascending=False))
    tracker.plot_predictions(pred_df)
    m = regression_metrics(pred_df["y_true"], pred_df["y_pred"])
    print("Beste Epoche", best["epoch"], "| Val:", format_metrics(m))

    # Checkpoint zusätzlich an den konfigurierten Ort (Drive) kopieren
    ck_root = get_path("checkpoint_root")
    if ck_root.resolve() != (repo_root() / "experiments" / "runs").resolve():
        dst = ck_root / cfg["name"]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ckpt, dst / "best.pt")

    summary = {
        "run": cfg["name"], "finished": now_str(), "git_commit": git_commit(), "device": str(device),
        "n_train": len(loaders["train_table"]), "n_val": len(loaders["val_table"]),
        "epochs_run": len(tracker.history), "best_epoch": best["epoch"],
        "train_loss_best": round(best.get("train_loss", float("nan")), 5), "val_loss_best": round(best.get("val_loss", float("nan")), 5),
        "val_mae": round(m["mae"], 4), "val_rmse": round(m["rmse"], 4), "val_smape": round(m["smape"], 3),
        "val_r2": round(m["r2"], 4), "val_bias": round(m["bias"], 4), "val_acc_within_3_or_10pct": round(m["acc_within_3_or_10pct"], 2),
        "minutes": round(timer.minutes(), 1), "checkpoint": str(ckpt), "smoke": smoke,
        "normalize_values": data.get("normalize_values"),
    }
    with file_lock(repo_root() / "experiments" / ".write.lock"):  # parallele Läufe
        tracker.finish(summary)
        append_journal_entry(cfg, summary)
    try:
        from cfu.report import build_report

        print("Report:", build_report(cfg["name"]))
    except Exception as e:  # Report ist Komfort, kein Muss
        print(f"(Report nicht erzeugt: {e})")
    print(f"Fertig in {summary['minutes']} min. Run-Ordner: {tracker.run_dir}")
    print("Nächster Schritt: Interpretation im Journal ergänzen (experiments/JOURNAL.md) und committen.")
    return summary


def append_journal_entry(cfg: dict, summary: dict) -> None:
    """Automatischer Journal-Eintrag mit allen Fakten; die Interpretation ergänzt der Mensch."""
    path = repo_root() / "experiments" / "JOURNAL.md"
    if not path.exists():
        path.write_text("# Experimentierjournal\n\n", encoding="utf-8")
    text = path.read_text(encoding="utf-8")
    marker = f"<!-- run:{cfg['name']} -->"
    entry = f"""
## {cfg['name']} — {cfg.get('description') or ''}
{marker}
- **Datum / Autor:** {summary['finished']} / {cfg.get('author') or '?'}  (Git {summary.get('git_commit') or '-'})
- **Hypothese / Warum:** {" ".join((cfg.get('hypothesis') or '_(fehlt – bitte in der Config ergänzen)_').split())}
- **Setup:** basiert auf `{cfg.get('based_on') or '-'}` · Split `{Path(cfg['data']['split_file']).name}` · Subsets {cfg['data'].get('subsets')} · {cfg['model']['arch']} (pretrained={cfg['model'].get('pretrained', True)}, freeze={cfg['model'].get('freeze_backbone', False)}) · {cfg['data']['input_size']} px · Ziel {cfg['data'].get('target', 'log1p')} · Loss {cfg['train'].get('loss', 'l1')} · Augment {cfg['data'].get('augment', True)} · lr {cfg['train']['lr']} · Batch {cfg['train']['batch_size']} · max. {cfg['train']['epochs']} Epochen · Seed {cfg['train'].get('seed', 42)}
- **Resultat (Val, beste Epoche {summary['best_epoch']}/{summary['epochs_run']}):** MAE **{summary['val_mae']:.2f}** · RMSE {summary['val_rmse']:.2f} · sMAPE {summary['val_smape']:.1f} % · R² {summary['val_r2']:.3f} · Bias {summary['val_bias']:+.2f} · {summary['minutes']} min auf {summary['device']}
- **Artefakte:** `experiments/runs/{cfg['name']}/` (config.yaml, history.csv, val_predictions.csv, plots/)
- **Interpretation:** _(ausfüllen: Hypothese bestätigt? Was zeigen die Lernkurven? Wo liegt das Modell daneben?)_
- **Nächster Schritt:** _(ausfüllen)_
"""
    if marker in text:
        # bestehenden Auto-Eintrag ersetzen (Block bis zum nächsten '## ')
        start = text.index(marker)
        head = text.rfind("\n## ", 0, start)
        nxt = text.find("\n## ", start + len(marker))
        text = text[: head if head >= 0 else start] + entry + (text[nxt:] if nxt >= 0 else "")
    else:
        text = text.rstrip("\n") + "\n" + entry
    path.write_text(text, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Experiment trainieren")
    ap.add_argument("--config", required=True, help="Pfad oder Name der Experiment-Config (configs/experiments/<NAME>.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Config-Wert überschreiben, z.B. train.epochs=5")
    ap.add_argument("--name", help="Run-Name überschreiben (z.B. für Varianten ohne eigene Config)")
    ap.add_argument("--smoke", action="store_true", help="Mini-Lauf: 2 Epochen à 2 Batches, prüft nur die Pipeline")
    ap.add_argument("--overwrite", action="store_true", help="bestehenden Run-Ordner überschreiben")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    for kv in args.set:
        k, v = kv.split("=", 1)
        set_by_dotted(cfg, k, parse_value(v))
    if args.name:
        cfg["name"] = args.name
    if args.smoke:
        cfg["name"] = cfg["name"] + "_smoke"
        cfg["overwrite"] = True
    if args.overwrite:
        cfg["overwrite"] = True
    run(cfg, smoke=args.smoke)


if __name__ == "__main__":
    main()
