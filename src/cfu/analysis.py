"""Fehleranalyse und Vergleich von Läufen (Bewertungsraster Punkte 8–10).

Alle Funktionen arbeiten mit den im Repo gespeicherten Artefakten (results.csv, history.csv, val_predictions.csv),
brauchen also weder GPU noch Rohdaten – jedes Gruppenmitglied kann sie im Notebook ausführen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cfu import repo_root
from cfu.metrics import binary_report, classification_report, density_confusion, metrics_by_group, plot_confusion, regression_metrics
from cfu.tracking import load_results

RUNS = repo_root() / "experiments" / "runs"


def results_table(sort_by: str = "val_mae", columns: list[str] | None = None,
                  include_smoke: bool = False) -> pd.DataFrame:
    """Übersicht aller Läufe. Smoke-Läufe (Name enthält «smoke», nur Pipeline-Test mit 1–2 Epochen) werden
    standardmässig ausgeblendet; sie bleiben in results.csv stehen (nichts löschen)."""
    df = load_results()
    if df.empty:
        return df
    if not include_smoke:
        df = df[~df["run"].astype(str).str.contains("smoke", case=False)]
    cols = columns or ["run", "arch", "pretrained", "freeze_backbone", "input_size", "target", "loss", "augment",
                       "lr", "batch_size", "best_epoch", "epochs_run", "val_mae", "val_rmse", "val_smape", "val_r2", "minutes"]
    return df.sort_values(sort_by)[[c for c in cols if c in df.columns]].reset_index(drop=True)


def load_history(run: str) -> pd.DataFrame:
    return pd.read_csv(RUNS / run / "history.csv")


def load_predictions(run: str, name: str = "val_predictions.csv") -> pd.DataFrame:
    return pd.read_csv(RUNS / run / name, dtype={"image_id": str})


def compare_runs(runs: list[str], metric: str = "val_mae", ax=None):
    """Lernkurven mehrerer Läufe übereinander (z.B. Baseline vs. ohne Augmentation)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.8))
    for r in runs:
        h = load_history(r)
        ax.plot(h["epoch"], h[metric], marker="o", ms=3, label=r)
    ax.set_xlabel("Epoche")
    ax.set_ylabel(metric)
    ax.set_title("Vergleich der Läufe")
    ax.legend(fontsize=8)
    return ax


def error_tables(run: str) -> dict[str, pd.DataFrame]:
    """MAE/Bias nach Dichteklasse, Spezies, Hintergrund, Subset."""
    df = load_predictions(run)
    out = {}
    for col in ["density_bin", "species", "background", "subset", "count_class"]:
        if col in df.columns and df[col].nunique() > 1:
            out[col] = metrics_by_group(df, col).round(2)
    return out


def worst_cases(run: str, n: int = 12, kind: str = "worst") -> pd.DataFrame:
    df = load_predictions(run)
    df = df.sort_values("abs_error", ascending=(kind == "best"))
    return df.head(n)


def show_cases(df: pd.DataFrame, image_dir: str | Path, n: int = 8, cols: int = 4, title: str = ""):
    """Bilder mit wahrer/vorhergesagter Zahl anzeigen (Fehleranalyse)."""
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = int(np.ceil(min(n, len(df)) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    for ax, (_, r) in zip(np.atleast_1d(axes).ravel(), df.head(n).iterrows()):
        p = Path(image_dir) / f"{r['image_id']}.jpg"
        if p.exists():
            im = Image.open(p)
            im.thumbnail((400, 400))
            ax.imshow(im)
        ax.set_title(f"{r['image_id']} {r.get('subset', '')}\nwahr {r['y_true']:.0f} · vorhergesagt {r['y_pred']:.1f}", fontsize=8)
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[len(df.head(n)):]:
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def paper_vs_grouped(run_official: str, run_grouped: str) -> pd.DataFrame:
    """Vergleich: gleiches Modell, offizieller (leckender) Split vs. gruppierter Split."""
    rows = []
    for r in (run_official, run_grouped):
        df = load_predictions(r)
        m = regression_metrics(df["y_true"], df["y_pred"])
        rows.append({"run": r, **{k: round(v, 3) for k, v in m.items() if k in ("mae", "rmse", "smape", "r2", "bias")}})
    return pd.DataFrame(rows)


def leakage_effect(run: str, split_path: str | Path) -> pd.DataFrame:
    """Val-Fehler getrennt nach: Schale auch im Training fotografiert (Leakage) vs. nicht.

    Nur sinnvoll für Läufe auf official_v1 – dort gibt es solche Bilder. Zeigt, ob das Netz
    «wiedererkennt» statt zählt: deutlich kleinerer Fehler bei geleakten Schalen.
    """
    df = load_predictions(run)
    split = pd.read_csv(split_path, dtype={"image_id": str})
    train_groups = set(split[split["split"] == "train"]["dish_group"])
    df["dish_in_train"] = df["dish_group"].isin(train_groups)
    return metrics_by_group(df, "dish_in_train").round(2)


def classification_view(run: str, name: str = "val_predictions.csv") -> dict:
    """Klassifikations-Sicht auf einen Lauf: Report pro Dichteklasse, Konfusionsmatrix, leer?/zählbar?-Reports."""
    df = load_predictions(run, name)
    return {
        "report": classification_report(df["y_true"], df["y_pred"]).round(3),
        "confusion": density_confusion(df["y_true"], df["y_pred"]),
        "empty": binary_report(df["y_true"], df["y_pred"], "empty"),
        "countable_25_250": binary_report(df["y_true"], df["y_pred"], "countable"),
        "relative_by_density": metrics_by_group(df, "density_bin").round(2),
    }


def plot_classification_view(run: str, name: str = "val_predictions.csv"):
    """Konfusions-Heatmap + Balken Precision/Recall pro Dichteklasse."""
    import matplotlib.pyplot as plt

    v = classification_view(run, name)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    plot_confusion(v["confusion"], ax=axes[0], title=f"{run}: Dichteklassen (Zeile = wahr)")
    rep = v["report"][v["report"]["Dichteklasse"].isin(["0", "1-10", "11-50", "51-100", ">100"])]
    x = np.arange(len(rep))
    axes[1].bar(x - 0.2, rep["precision"], 0.4, label="Precision")
    axes[1].bar(x + 0.2, rep["recall"], 0.4, label="Recall (Sensitivität)")
    axes[1].set_xticks(x, rep["Dichteklasse"])
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("pro Dichteklasse")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig
