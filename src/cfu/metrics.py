"""Metriken für die Zählaufgabe (Bewertungsraster Punkt 3: Wahl & Begründung der Metriken).

Alle Metriken werden im Zähl-Raum berechnet (Kolonien), auch wenn das Netz log1p(Zahl) lernt.

    MAE     mittlerer absoluter Fehler in Kolonien – Hauptmetrik, direkt interpretierbar («im Schnitt 3 Kolonien daneben»),
            vergleichbar mit dem AGAR-Paper (MAE) und robust gegen Ausreisser.
    RMSE    bestraft grosse Fehler stärker – zeigt, ob einzelne Platten komplett danebenliegen.
    sMAPE   symmetrischer prozentualer Fehler – fair über alle Dichten (10 Kolonien daneben ist bei 20 schlimm,
            bei 250 nicht); wie im AGAR-Paper. MAPE nur für Zahl >= 1 (sonst Division durch 0).
    R²      Anteil erklärter Varianz – Vergleich mit dem trivialen Modell «immer der Mittelwert».
    Bias    mittlerer Fehler (Vorzeichen) – systematisches Über-/Unterzählen.
    acc@k   Anteil Bilder mit |Fehler| <= max(k, 10 % der Zahl) – «praktisch korrekt gezählt».
    MAE pro Dichteklasse und Konfusionsmatrix der Dichteklassen (0 / 1-10 / 11-50 / 51-100 / >100):
            wo liegt das Modell daneben – bei leeren, dünnen oder dichten Platten?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cfu.data.schema import DENSITY_LABELS, density_bin


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, tol: int = 3) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    ae = np.abs(err)
    denom = (np.abs(y_true) + np.abs(y_pred))
    smape = np.where(denom > 0, 2 * ae / np.where(denom > 0, denom, 1), 0.0)
    pos = y_true >= 1
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    return {
        "mae": float(ae.mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "smape": float(smape.mean() * 100),
        "mape": float((ae[pos] / y_true[pos]).mean() * 100) if pos.any() else float("nan"),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "bias": float(err.mean()),
        "median_ae": float(np.median(ae)),
        f"acc_within_{tol}_or_10pct": float((ae <= np.maximum(tol, 0.1 * y_true)).mean() * 100),
        "n": int(len(y_true)),
    }


def metrics_by_group(df: pd.DataFrame, group_col: str, y_true: str = "y_true", y_pred: str = "y_pred") -> pd.DataFrame:
    rows = []
    for g, sub in df.groupby(group_col):
        m = regression_metrics(sub[y_true], sub[y_pred])
        rows.append({group_col: g, "n": m["n"], "mae": m["mae"], "rmse": m["rmse"], "smape": m["smape"], "bias": m["bias"]})
    out = pd.DataFrame(rows)
    if group_col == "density_bin":
        order = {l: i for i, l in enumerate(DENSITY_LABELS)}
        out = out.sort_values(group_col, key=lambda s: s.map(order))
    return out.reset_index(drop=True)


def density_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Konfusionsmatrix der Dichteklassen (Zeilen = wahr, Spalten = vorhergesagt)."""
    t = pd.Categorical([density_bin(v) for v in y_true], categories=DENSITY_LABELS)
    p = pd.Categorical([density_bin(round(v)) for v in y_pred], categories=DENSITY_LABELS)
    return pd.crosstab(pd.Series(t, name="wahr"), pd.Series(p, name="vorhergesagt"), dropna=False)


def format_metrics(m: dict) -> str:
    return (f"MAE {m['mae']:.2f} | RMSE {m['rmse']:.2f} | sMAPE {m['smape']:.1f}% | R² {m['r2']:.3f} | "
            f"Bias {m['bias']:+.2f} | n={m['n']}")
