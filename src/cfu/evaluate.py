"""Auswertung eines trainierten Laufs auf Val, Test, anderen Subsets oder externen Daten (Makrai).

    python -m cfu.evaluate --run E00_baseline                       # Val (wie im Training, ohne Augmentation)
    python -m cfu.evaluate --run E00_baseline --subsets dark --prepared agar_dark_1024   # anderes Subset (Val-Teil)
    python -m cfu.evaluate --run E00_baseline --external makrai     # externer Datensatz (anderes Labor, Handys)
    python -m cfu.evaluate --run E18_ecoli_rein --all-species       # Spezies-Filter aufheben, alle Val-Platten (E18)
    python -m cfu.evaluate --run E00_baseline --split test --final  # TESTSET: nur einmal, ganz am Schluss!

Prinzip (Woche 3/4): Das Testset dient der einmaligen, finalen Schätzung. Wer danach noch am Modell dreht,
misst keine Generalisierung mehr. Deshalb verlangt --split test das Flag --final, und jede Test-Auswertung
wird in experiments/final_test/ protokolliert (mit Datum und Git-Commit) – sichtbar für alle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cfu import repo_root
from cfu.config import load_yaml
from cfu.data.dataset import build_eval_loader, external_table, load_tables, to_counts
from cfu.engine import predict
from cfu.metrics import binary_report, density_confusion, format_metrics, metrics_by_group, regression_metrics
from cfu.models import build_model
from cfu.utils import get_device, git_commit, now_str


def find_checkpoint(run: str) -> Path | None:
    """Checkpoint eines Laufs: erst im Run-Ordner, dann unter checkpoint_root. None, wenn keiner da ist
    (Checkpoints sind nicht im Git, sie liegen dort, wo trainiert wurde)."""
    ckpt = repo_root() / "experiments" / "runs" / run / "checkpoints" / "best.pt"
    if ckpt.exists():
        return ckpt
    try:
        from cfu.paths import get_path

        alt = get_path("checkpoint_root") / run / "best.pt"
    except Exception:
        return None
    return alt if alt.exists() else None


def load_run(run: str, device=None):
    run_dir = repo_root() / "experiments" / "runs" / run
    cfg = load_yaml(run_dir / "config.yaml")
    # Frühere train_stats-Läufe haben die Statistiken nur in summary.json.
    if cfg["data"].get("normalize") == "train_stats" and not cfg["data"].get("normalize_values"):
        summary_path = run_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        values = summary.get("normalize_values")
        if not values or not values.get("mean") or not values.get("std"):
            raise ValueError(f"Trainingsnormalisierung fehlt für {run}; Auswertung abgebrochen.")
        cfg["data"]["normalize_values"] = values
    device = device or get_device()
    # Die Gewichte kommen vollständig aus dem Checkpoint: ImageNet-Gewichte nicht erst herunterladen
    # (spart Zeit und funktioniert auch ohne Internet). cfg selbst bleibt unverändert.
    build_cfg = json.loads(json.dumps(cfg))
    if isinstance(build_cfg.get("model"), dict):
        build_cfg["model"]["pretrained"] = False
    model = build_model(build_cfg).to(device)
    ckpt = find_checkpoint(run)
    if ckpt is None:
        raise FileNotFoundError(f"Kein Checkpoint für {run}: weder in {run_dir / 'checkpoints'} noch unter checkpoint_root")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return cfg, model, run_dir, device


def true_counts(tab: pd.DataFrame, y_t: np.ndarray, target: str) -> np.ndarray:
    """Wahre Koloniezahl pro Bild.

    Beim Dichtekarten-Ziel kommt sie aus der Tabelle (n_colonies): Die Zielkarte entsteht aus den AGAR-Boxen, und für
    externe Daten ohne diese Boxen (Makrai) wäre ihre Summe 0. Für AGAR ist n_colonies gleich der Kartensumme.
    """
    if target == "density" and "n_colonies" in tab.columns:
        return tab["n_colonies"].to_numpy(dtype=float)
    return to_counts(y_t, target)


def evaluate_table(cfg: dict, model, table: pd.DataFrame, device, label: str) -> tuple[dict, pd.DataFrame]:
    loader = build_eval_loader(cfg, table)
    y_t, y_p, idx, _ = predict(model, loader, device)
    target = cfg["data"].get("target", "log1p")
    tab = table.reset_index(drop=True).iloc[idx]
    cols = [c for c in ["image_id", "source", "subset", "species", "background", "count_class", "density_bin", "dish_group",
                        "camera", "pair_id"] if c in tab.columns]  # camera/pair_id nur bei externen Daten (Makrai)
    df = tab[cols].copy()
    df["y_true"] = true_counts(tab, y_t, target)
    df["y_pred"] = to_counts(y_p, target)
    df["abs_error"] = (df["y_pred"] - df["y_true"]).abs()
    m = regression_metrics(df["y_true"], df["y_pred"])
    print(f"{label}: {format_metrics(m)}")
    print(metrics_by_group(df, "density_bin").round(2).to_string(index=False))
    for cond in ("empty", "countable"):
        b = binary_report(df["y_true"], df["y_pred"], cond)
        print(f"  {cond:10s} Sensitivität {b['sensitivity']:.3f} | Spezifität {b['specificity']:.3f} | Precision {b['precision']:.3f}")
    m.update({f"{c}_{k}": v for c in ("empty", "countable") for k, v in binary_report(df["y_true"], df["y_pred"], c).items() if k in ("sensitivity", "specificity", "precision")})
    return m, df.sort_values("abs_error", ascending=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Lauf auswerten")
    ap.add_argument("--run", required=True, help="Run-Name (Ordner in experiments/runs/)")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--subsets", nargs="*", help="andere Subsets auswerten, z.B. dark (Cross-Domain)")
    ap.add_argument("--prepared", help="vorbereiteter Bildordner für diese Subsets, z.B. agar_dark_1024 (Cross-Domain)")
    ap.add_argument("--external", choices=["makrai"], help="externer Datensatz")
    ap.add_argument("--final", action="store_true", help="Pflicht für --split test: bestätigt die einmalige finale Auswertung")
    ap.add_argument("--all-species", action="store_true",
                    help="Spezies-Filter des Laufs (data.species_filter) aufheben: auf allen Platten auswerten (E18)")
    args = ap.parse_args(argv)

    cfg, model, run_dir, device = load_run(args.run)
    if args.external:
        table = external_table(args.external)
        label = f"{args.run} auf {args.external} (extern, n={len(table)})"
        m, df = evaluate_table(cfg, model, table, device, label)
        out = run_dir / f"external_{args.external}_predictions.csv"
        df.to_csv(out, index=False)
        _write_eval_json(run_dir / f"external_{args.external}_metrics.json", m, args, cfg)
        print("gespeichert:", out)
        return

    if args.subsets or args.prepared or args.all_species:
        cfg = json.loads(json.dumps(cfg))
        if args.subsets:
            cfg["data"]["subsets"] = args.subsets
        if args.prepared:
            cfg["data"]["prepared"] = args.prepared
        if args.all_species:
            cfg["data"].pop("species_filter", None)
    tables, _ = load_tables(cfg)
    if tables.empty:
        raise SystemExit(f"Keine Bilder gefunden: Subsets {cfg['data'].get('subsets')} sind nicht im vorbereiteten Ordner "
                         f"'{cfg['data']['prepared']}' – mit --prepared den passenden Ordner angeben (z.B. agar_dark_1024).")
    if args.split == "test":
        if not args.final:
            raise SystemExit("Testset-Auswertung nur mit --final (einmalig, ganz am Schluss). Vorher Val verwenden.")
        log = repo_root() / "experiments" / "final_test"
        log.mkdir(exist_ok=True)
        table = tables[tables["split"] == "test"]
        label = f"{args.run} auf TEST (Subsets {cfg['data'].get('subsets')}, n={len(table)})"
        m, df = evaluate_table(cfg, model, table, device, label)
        tag = "+".join(args.subsets) if args.subsets else "cfg"
        df.to_csv(log / f"{args.run}_test_{tag}_predictions.csv", index=False)
        _write_eval_json(log / f"{args.run}_test_{tag}_metrics.json", m, args, cfg)
        _append_final_results(args.run, tag, m)
        print(density_confusion(df["y_true"], df["y_pred"]))
        print("Protokolliert in experiments/final_test/ – bitte committen.")
        return

    table = tables[tables["split"] == args.split]
    tag = "+".join(args.subsets) if args.subsets else "cfg"
    if args.all_species:
        tag = f"{tag}_alle_spezies" if args.subsets else "alle_spezies"
    m, df = evaluate_table(cfg, model, table, device, f"{args.run} auf {args.split} (Subsets {cfg['data'].get('subsets')}, n={len(table)})")
    out = run_dir / f"{args.split}_{tag}_predictions.csv"
    df.to_csv(out, index=False)
    _write_eval_json(run_dir / f"{args.split}_{tag}_metrics.json", m, args, cfg)
    print("gespeichert:", out)


def _write_eval_json(path: Path, m: dict, args, cfg: dict):
    with open(path, "w") as f:
        # Bei externen Daten gibt es keinen AGAR-Split; «subsets» nennt dann die Trainings-Subsets des Modells
        json.dump({"run": args.run, "split": None if args.external else args.split, "subsets": args.subsets or cfg["data"].get("subsets"),
                   "external": args.external, "date": now_str(), "git_commit": git_commit(), "metrics": m}, f, indent=2)


def _append_final_results(run: str, tag: str, m: dict):
    path = repo_root() / "experiments" / "final_test" / "final_results.csv"
    row = {"run": run, "subsets": tag, "date": now_str(), "git_commit": git_commit(), **{f"test_{k}": v for k, v in m.items()}}
    df = pd.concat([pd.read_csv(path), pd.DataFrame([row])], ignore_index=True) if path.exists() else pd.DataFrame([row])
    df.to_csv(path, index=False)


if __name__ == "__main__":
    main()
