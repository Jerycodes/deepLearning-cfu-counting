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
    Klassifikations-Sicht (Precision / Recall / F1 pro Dichteklasse, Sensitivität / Spezifität für
            «Platte leer?» und «Zahl im zählbaren Bereich 25–250?»): die Fragen, die im Labor entschieden werden.

Warum relative Fehler wichtig sind: Bei einer Verdünnungsreihe wird die Koloniezahl mit dem Verdünnungsfaktor
hochgerechnet – ein Fehler von 2 Kolonien bei 5 (40 %) wiegt dort viel schwerer als 2 bei 200 (1 %).
Deshalb sMAPE als zweite Hauptmetrik, Fehler immer auch pro Dichteklasse, und das log1p-Ziel im Training
(macht den Loss relativ). Laborpraxis: ausgewertet werden meist Platten mit 25–250 Kolonien; sehr dünne Platten
sind statistisch unsicher, sehr dichte gelten als «uncountable» – daher der Bereichs-Report.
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


# ----------------------------------------------------------------------------------------------
# Klassifikations-Sicht auf die Regression: Dichteklassen, leere Platten, zählbarer Bereich
# ----------------------------------------------------------------------------------------------

def classification_report(y_true, y_pred, labels=None) -> pd.DataFrame:
    """Precision / Recall (Sensitivität) / F1 pro Dichteklasse, dazu Makro-Mittel und Accuracy.

    Vorhersage -> gerundete Zahl -> Dichteklasse. Zeigt, ob das Modell Platten in die richtige
    «Grössenordnung» einordnet (z.B. dünn vs. mittel vs. dicht).
    """
    labels = labels or DENSITY_LABELS
    t = np.array([density_bin(v) for v in np.asarray(y_true, dtype=float)])
    p = np.array([density_bin(round(float(v))) for v in np.asarray(y_pred, dtype=float)])
    rows = []
    for lab in labels:
        tp = int(((t == lab) & (p == lab)).sum())
        fp = int(((t != lab) & (p == lab)).sum())
        fn = int(((t == lab) & (p != lab)).sum())
        support = int((t == lab).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) and not np.isnan(prec) and not np.isnan(rec) else float("nan")
        rows.append({"Dichteklasse": lab, "precision": prec, "recall": rec, "f1": f1, "support": support})
    df = pd.DataFrame(rows)
    macro = {"Dichteklasse": "Makro-Mittel", "precision": df["precision"].mean(), "recall": df["recall"].mean(),
             "f1": df["f1"].mean(), "support": int(df["support"].sum())}
    acc = {"Dichteklasse": "Accuracy", "precision": float((t == p).mean()), "recall": float("nan"), "f1": float("nan"),
           "support": int(len(t))}
    return pd.concat([df, pd.DataFrame([macro, acc])], ignore_index=True)


def binary_report(y_true, y_pred, condition: str = "empty", lo: float = 25, hi: float = 250) -> dict:
    """Sensitivität / Spezifität / Precision / NPV für eine praxisrelevante Ja/Nein-Frage.

    condition = 'empty'      : Ist die Platte leer (0 Kolonien)?  Positiv = leer.
                               Hohe Sensitivität = kaum leere Platten übersehen; hohe Spezifität = kaum Platten
                               mit Kolonien fälschlich als leer gemeldet (im Labor der teurere Fehler).
    condition = 'countable'  : Liegt die Zahl im zählbaren Bereich lo..hi (Standard 25–250 CFU, wie in der
                               Verdünnungsreihe für die Hochrechnung verwendet)?  Positiv = im Bereich.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.round(np.asarray(y_pred, dtype=float))
    if condition == "empty":
        t, p = y_true == 0, y_pred <= 0.5
    elif condition == "countable":
        t, p = (y_true >= lo) & (y_true <= hi), (y_pred >= lo) & (y_pred <= hi)
    else:
        raise ValueError(condition)
    tp, tn = int((t & p).sum()), int((~t & ~p).sum())
    fp, fn = int((~t & p).sum()), int((t & ~p).sum())
    div = lambda a, b: a / b if b else float("nan")
    return {"condition": condition, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "precision": div(tp, tp + fp), "npv": div(tn, tn + fn), "n": int(len(t))}


def plot_confusion(cm: pd.DataFrame, ax=None, title: str = "Konfusionsmatrix der Dichteklassen", normalize: bool = True):
    """Heatmap: Farbe = Anteil pro wahrer Klasse (Zeile), Zahl = absolute Anzahl."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(5.2, 4.4))
    vals = cm.to_numpy(dtype=float)
    shade = vals / np.maximum(vals.sum(1, keepdims=True), 1) if normalize else vals
    ax.imshow(shade, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(cm.shape[1]), cm.columns)
    ax.set_yticks(range(cm.shape[0]), cm.index)
    ax.set_xlabel("vorhergesagt")
    ax.set_ylabel("wahr")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{int(vals[i, j])}", ha="center", va="center",
                    color="white" if shade[i, j] > 0.5 else "black", fontsize=9)
    return ax
