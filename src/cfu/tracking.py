"""Experiment-Protokoll (git-basiert) + optional Weights & Biases.

Pro Lauf entsteht experiments/runs/<NAME>/ mit
    config.yaml           aufgelöste Config (alle Parameter, Hypothese, Autor) – reproduzierbar
    history.csv           pro Epoche: train_loss, val_loss, val_mae, val_rmse, val_smape, lr, Sekunden
    summary.json          beste Epoche, Val-Metriken, Git-Commit, Gerät, Dauer, Datenumfang
    val_predictions.csv   image_id, y_true, y_pred (+ Metadaten) der besten Epoche – Basis für die Fehleranalyse
    plots/                learning_curves.png, pred_vs_true.png
    checkpoints/best.pt   (nicht im Git; zusätzlich unter checkpoint_root)
und eine Zeile in experiments/results.csv (eine Tabelle über alle Läufe, sortierbar, versioniert).

Weights & Biases (optional): tracking.wandb: true in der Config und WANDB_API_KEY in der Umgebung.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pandas as pd

from cfu import repo_root
from cfu.config import dump_config
from cfu.utils import now_str

RESULTS_COLUMNS = [
    "run", "date", "author", "git_commit", "based_on", "split_file", "prepared", "subsets", "n_train", "n_val",
    "arch", "pretrained", "freeze_backbone", "input_size", "target", "loss", "augment", "normalize",
    "optimizer", "lr", "weight_decay", "batch_size", "epochs_max", "epochs_run", "best_epoch",
    "val_mae", "val_rmse", "val_smape", "val_r2", "val_bias", "train_loss_best", "val_loss_best",
    "minutes", "device", "hypothesis",
]


class RunTracker:
    def __init__(self, cfg: dict, resume: bool = False):
        self.cfg = cfg
        self.name = cfg["name"]
        self.run_dir = repo_root() / "experiments" / "runs" / self.name
        if (self.run_dir / "summary.json").exists() and not resume and not cfg.get("overwrite", False):
            raise FileExistsError(
                f"Abgeschlossener Run existiert bereits: {self.run_dir}\n"
                f"Neuer Name (z.B. --name {self.name}_v2) oder --overwrite – damit keine Resultate still überschrieben werden.")
        (self.run_dir / "plots").mkdir(parents=True, exist_ok=True)
        (self.run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        dump_config(cfg, self.run_dir / "config.yaml")
        self.history: list[dict] = []
        self.wandb = None
        if cfg.get("tracking", {}).get("wandb"):
            self._init_wandb()

    # ---- Weights & Biases -------------------------------------------------------------------
    def _init_wandb(self):
        try:
            import wandb

            self.wandb = wandb.init(project=self.cfg["tracking"].get("wandb_project", "cfu-counting"),
                                    entity=self.cfg["tracking"].get("wandb_entity") or None,
                                    name=self.name, config=self.cfg, reinit=True)
            print("Weights & Biases aktiv:", self.wandb.url)
        except Exception as e:  # kein Account / kein Key / offline -> Training läuft trotzdem
            print(f"Weights & Biases nicht verfügbar ({e}); es wird nur git-basiert protokolliert.")
            self.wandb = None

    # ---- pro Epoche ---------------------------------------------------------------------------
    def log_epoch(self, row: dict):
        self.history.append(row)
        pd.DataFrame(self.history).to_csv(self.run_dir / "history.csv", index=False)
        if self.wandb:
            self.wandb.log(row, step=int(row["epoch"]))

    # ---- Abschluss ----------------------------------------------------------------------------
    def save_predictions(self, df: pd.DataFrame, name: str = "val_predictions.csv"):
        df.to_csv(self.run_dir / name, index=False)

    def finish(self, summary: dict):
        with open(self.run_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
        self.append_results(summary)
        self.plot_curves()
        if self.wandb:
            self.wandb.summary.update({k: v for k, v in summary.items() if isinstance(v, (int, float, str))})
            self.wandb.finish()

    def append_results(self, summary: dict):
        path = repo_root() / "experiments" / "results.csv"
        cfg = self.cfg
        row = {
            "run": self.name, "date": now_str(), "author": cfg.get("author", ""), "git_commit": summary.get("git_commit", ""),
            "based_on": cfg.get("based_on") or "", "split_file": Path(cfg["data"]["split_file"]).name,
            "prepared": cfg["data"]["prepared"], "subsets": "+".join(cfg["data"].get("subsets") or ["all"]),
            "n_train": summary.get("n_train"), "n_val": summary.get("n_val"),
            "arch": cfg["model"]["arch"], "pretrained": cfg["model"].get("pretrained", True),
            "freeze_backbone": cfg["model"].get("freeze_backbone", False), "input_size": cfg["data"]["input_size"],
            "target": cfg["data"].get("target", "log1p"), "loss": cfg["train"].get("loss", "l1"),
            "augment": cfg["data"].get("augment", True), "normalize": cfg["data"].get("normalize", "imagenet"),
            "optimizer": cfg["train"].get("optimizer", "adamw"), "lr": cfg["train"]["lr"],
            "weight_decay": cfg["train"].get("weight_decay", 0), "batch_size": cfg["train"]["batch_size"],
            "epochs_max": cfg["train"]["epochs"], "epochs_run": summary.get("epochs_run"), "best_epoch": summary.get("best_epoch"),
            "val_mae": summary.get("val_mae"), "val_rmse": summary.get("val_rmse"), "val_smape": summary.get("val_smape"),
            "val_r2": summary.get("val_r2"), "val_bias": summary.get("val_bias"),
            "train_loss_best": summary.get("train_loss_best"), "val_loss_best": summary.get("val_loss_best"),
            "minutes": summary.get("minutes"), "device": summary.get("device"),
            "hypothesis": (cfg.get("hypothesis") or "").replace("\n", " ").strip(),
        }
        exists = path.exists()
        if exists:
            old = pd.read_csv(path)
            old = old[old["run"] != self.name]  # gleicher Run-Name -> Zeile ersetzen
            new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
        else:
            new = pd.DataFrame([row])
        new = new.reindex(columns=RESULTS_COLUMNS)
        new.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)

    def plot_curves(self):
        if not self.history:
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        h = pd.DataFrame(self.history)
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        axes[0].plot(h["epoch"], h["train_loss"], label="Train-Loss")
        axes[0].plot(h["epoch"], h["val_loss"], label="Val-Loss")
        axes[0].set_xlabel("Epoche")
        axes[0].set_title(f"{self.name}: Lernkurven")
        axes[0].legend()
        axes[1].plot(h["epoch"], h["val_mae"], color="#C44E52")
        axes[1].set_xlabel("Epoche")
        axes[1].set_title("Val-MAE (Kolonien)")
        if "best_epoch" in h.columns:
            pass
        fig.tight_layout()
        fig.savefig(self.run_dir / "plots" / "learning_curves.png", dpi=110)
        plt.close(fig)

    def plot_predictions(self, df: pd.DataFrame, title: str = "Val: Vorhersage vs. Wahrheit"):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.8, 4.6))
        lim = max(df["y_true"].max(), df["y_pred"].max()) * 1.05 + 1
        ax.plot([0, lim], [0, lim], "--", color="grey", lw=1)
        ax.scatter(df["y_true"], df["y_pred"], s=8, alpha=0.5)
        ax.set_xlabel("wahre Koloniezahl")
        ax.set_ylabel("vorhergesagt")
        ax.set_title(title)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        fig.tight_layout()
        fig.savefig(self.run_dir / "plots" / "pred_vs_true.png", dpi=110)
        plt.close(fig)


def load_results() -> pd.DataFrame:
    path = repo_root() / "experiments" / "results.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=RESULTS_COLUMNS)
