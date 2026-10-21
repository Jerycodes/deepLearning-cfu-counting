"""Statistik-Helfer für Datensatzanalyse und Split-Prüfung.

Funktioniert ohne scipy (Permutationstests); mit scipy werden die klassischen p-Werte berechnet.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from scipy import stats as _sps
except ImportError:  # pragma: no cover
    _sps = None


def _chi2_stat(table: np.ndarray) -> float:
    exp = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / table.sum()
    mask = exp > 0
    return float((((table - exp) ** 2)[mask] / exp[mask]).sum())


def chi2_independence(a: pd.Series, b: pd.Series, n_perm: int = 2000, seed: int = 0) -> dict:
    """Chi²-Test auf Unabhängigkeit (z.B. Spezies × Split). Ohne scipy: Permutations-p-Wert."""
    a = pd.Series(np.asarray(a))  # Index verwerfen, sonst richtet crosstab nach Index aus
    b = pd.Series(np.asarray(b))
    table = pd.crosstab(a, b).to_numpy(dtype=float)
    stat = _chi2_stat(table)
    dof = (table.shape[0] - 1) * (table.shape[1] - 1)
    if _sps is not None:
        p = float(_sps.chi2.sf(stat, dof)) if dof > 0 else 1.0
        method = "chi2 (scipy)"
    else:
        rng = np.random.default_rng(seed)
        bb = b.to_numpy().copy()
        count = 0
        for _ in range(n_perm):
            rng.shuffle(bb)
            if _chi2_stat(pd.crosstab(a, bb).to_numpy(dtype=float)) >= stat:
                count += 1
        p = (count + 1) / (n_perm + 1)
        method = f"chi2 (Permutation, {n_perm})"
    n = table.sum()
    k = min(table.shape) - 1
    cramers_v = float(np.sqrt(stat / (n * k))) if n > 0 and k > 0 else float("nan")
    return {"statistic": stat, "dof": dof, "p_value": p, "method": method, "cramers_v": cramers_v, "n": int(n)}


def _ks_stat(x: np.ndarray, y: np.ndarray) -> float:
    allv = np.sort(np.concatenate([x, y]))
    cx = np.searchsorted(np.sort(x), allv, side="right") / len(x)
    cy = np.searchsorted(np.sort(y), allv, side="right") / len(y)
    return float(np.abs(cx - cy).max())


def ks_two_sample(x, y, n_perm: int = 1000, seed: int = 0) -> dict:
    """Zwei-Stichproben-KS-Test (z.B. Koloniezahl Train vs. Val). Ohne scipy: Permutations-p-Wert."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    stat = _ks_stat(x, y)
    if _sps is not None:
        p = float(_sps.ks_2samp(x, y).pvalue)
        method = "KS (scipy)"
    else:
        rng = np.random.default_rng(seed)
        pool = np.concatenate([x, y])
        count = 0
        for _ in range(n_perm):
            rng.shuffle(pool)
            if _ks_stat(pool[: len(x)], pool[len(x):]) >= stat:
                count += 1
        p = (count + 1) / (n_perm + 1)
        method = f"KS (Permutation, {n_perm})"
    return {"statistic": stat, "p_value": p, "method": method}


def describe_counts(values: pd.Series) -> dict:
    v = values[values >= 0]
    q = v.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(len(v)), "mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()),
            "p05": float(q[0.05]), "p25": float(q[0.25]), "median": float(q[0.5]), "p75": float(q[0.75]),
            "p95": float(q[0.95]), "max": float(v.max()), "skew": float(v.skew())}


def share_table(df: pd.DataFrame, by: str, col: str) -> pd.DataFrame:
    """Anteile von `col` innerhalb jeder Gruppe `by` in Prozent (z.B. Spezies pro Split)."""
    return (pd.crosstab(df[col], df[by], normalize="columns") * 100).round(1)
