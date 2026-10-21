"""Erkennung von Mehrfach-Fotos derselben Petrischale (Leakage-Schutz, Prinzip «Gruppen beachten», Woche 3).

Befund (Oktober 2026): In AGAR wurde dieselbe Schale oft mehrmals fotografiert – gedreht, mit anderer
Beleuchtung oder mit der zweiten Kamera (dark <-> lower-resolution). Das steht nirgends in den
Annotationen. Erkennbar ist es an der Kolonie-Geometrie: Die Menge der paarweisen Abstände zwischen
den Kolonie-Mittelpunkten ist invariant gegenüber Drehung, Verschiebung und Skalierung.

Signatur eines Bildes:  sortierte paarweise Abstände der Kolonie-Mittelpunkte, geteilt durch den
                        grössten Abstand (-> Werte in [0, 1]).
Zwei Bilder gelten als dieselbe Schale, wenn
    - gleiche Spezies-Menge und gleiche Koloniezahl n (>= 4) und
    - mittlere absolute Differenz der Signaturen < Schwelle.

Schwellen wurden mit einer Null-Verteilung validiert (Paare gleicher Zahl, aber verschiedener Spezies,
die sicher nicht dieselbe Schale sind):   n <= 20: 0.01 (0 % falsch positiv),   n > 20: 0.002 (0 %).
Bei n > 20 und Schwelle 0.01 wären ~10 % der Zufallspaare falsch positiv – deshalb die strengere Schwelle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THRESH_SMALL = 0.01   # n <= 20 Kolonien
THRESH_LARGE = 0.002  # n > 20 Kolonien
MIN_COLONIES = 4


def signature(centers: np.ndarray) -> np.ndarray:
    d = np.sqrt(((centers[:, None, :] - centers[None, :, :]) ** 2).sum(-1))
    d = np.sort(d[np.triu_indices(len(centers), 1)])
    return d / d.max() if d.max() > 0 else d


def threshold(n: int) -> float:
    return THRESH_SMALL if n <= 20 else THRESH_LARGE


def find_duplicate_pairs(index: pd.DataFrame, centers: dict[str, np.ndarray], verbose: bool = True) -> pd.DataFrame:
    """Alle Bildpaare, die mit hoher Sicherheit dieselbe Schale zeigen.

    Rückgabe: DataFrame mit image_id_a, image_id_b, n_colonies, dist, subset_a, subset_b, official_split_a/b.
    """
    cand = index[(index["count_class"] == "countable")].copy()
    cand["n"] = cand["image_id"].map(lambda i: len(centers.get(i, ())))
    cand = cand[cand["n"] >= MIN_COLONIES]
    sigs = {i: signature(centers[i]) for i in cand["image_id"]}
    pairs = []
    for (species_set, n), g in cand.groupby(["species_set", "n"]):
        ids = g["image_id"].tolist()
        if len(ids) < 2:
            continue
        S = np.stack([sigs[i] for i in ids])
        D = np.abs(S[:, None, :] - S[None, :, :]).mean(-1)
        ia, ib = np.where(np.triu(D < threshold(int(n)), 1))
        for a, b in zip(ia, ib):
            pairs.append((ids[a], ids[b], int(n), float(D[a, b])))
    pairs = pd.DataFrame(pairs, columns=["image_id_a", "image_id_b", "n_colonies", "dist"])
    meta = index.set_index("image_id")
    for col in ("subset", "official_split"):
        pairs[f"{col}_a"] = pairs["image_id_a"].map(meta[col])
        pairs[f"{col}_b"] = pairs["image_id_b"].map(meta[col])
    pairs = pairs.sort_values(["dist", "image_id_a"]).reset_index(drop=True)
    if verbose:
        n_img = len(set(pairs["image_id_a"]) | set(pairs["image_id_b"]))
        print(f"Duplikat-Erkennung: {len(cand)} Bilder geprüft (countable, >= {MIN_COLONIES} Kolonien), "
              f"{len(pairs)} sichere Paare, {n_img} Bilder mit Mehrfach-Foto ({n_img / max(len(cand), 1) * 100:.1f} %)")
        if len(pairs):
            print("  Paare nach Subset:", pairs.groupby(["subset_a", "subset_b"]).size().to_dict())
            cross = pairs[(pairs["official_split_a"] != pairs["official_split_b"])
                          & pairs["official_split_a"].isin(["train", "val"]) & pairs["official_split_b"].isin(["train", "val"])]
            print(f"  davon über offiziellen Train/Val getrennt: {len(cross)}")
    return pairs


def null_distribution(index: pd.DataFrame, centers: dict[str, np.ndarray], n_pairs: int = 300, seed: int = 0) -> pd.DataFrame:
    """Falsch-positiv-Rate der Schwellen: Zufallspaare mit gleicher Koloniezahl, aber verschiedener Spezies."""
    rng = np.random.default_rng(seed)
    cand = index[index["count_class"] == "countable"].copy()
    cand["n"] = cand["image_id"].map(lambda i: len(centers.get(i, ())))
    cand = cand[cand["n"] >= MIN_COLONIES]
    rows = []
    for lo, hi in [(4, 7), (8, 20), (21, 400)]:
        sub = cand[(cand["n"] >= lo) & (cand["n"] <= hi)]
        ds = []
        for n, g in sub.groupby("n"):
            by_sp = g.groupby("species_set")["image_id"].apply(list)
            if len(by_sp) < 2:
                continue
            for _ in range(max(1, n_pairs // max(sub["n"].nunique(), 1))):
                s1, s2 = rng.choice(len(by_sp), 2, replace=False)
                a, b = rng.choice(by_sp.iloc[s1]), rng.choice(by_sp.iloc[s2])
                ds.append(np.abs(signature(centers[a]) - signature(centers[b])).mean())
        ds = np.array(ds)
        thr = threshold(hi)
        rows.append({"n_range": f"{lo}-{hi}", "random_pairs": len(ds), "threshold": thr,
                     "false_positive_rate_pct": float((ds < thr).mean() * 100) if len(ds) else float("nan"),
                     "median_dist": float(np.median(ds)) if len(ds) else float("nan")})
    return pd.DataFrame(rows)


def assign_dish_groups(index: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """Union-Find über alle Paare -> dish_group. Bilder ohne Duplikat bekommen eine eigene Gruppe.

    Gruppen-IDs: 1..k für Mehrfach-Schalen (sortiert nach kleinster image_id), danach Einzelbilder.
    """
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(pairs["image_id_a"], pairs["image_id_b"]):
        parent[find(a)] = find(b)
    roots = {i: find(i) for i in set(pairs["image_id_a"]) | set(pairs["image_id_b"])}
    members: dict[str, list[str]] = {}
    for i, r in roots.items():
        members.setdefault(r, []).append(i)
    groups = sorted(members.values(), key=lambda m: min(int(x) if x.isdigit() else 0 for x in m))
    gid = {}
    for k, m in enumerate(groups, start=1):
        for i in m:
            gid[i] = k
    out = index.copy()
    next_id = len(groups) + 1
    ids = []
    for i in out["image_id"]:
        if i in gid:
            ids.append(gid[i])
        else:
            ids.append(next_id)
            next_id += 1
    out["dish_group"] = ids
    return out


def group_sizes(index: pd.DataFrame) -> pd.Series:
    sizes = index.groupby("dish_group").size()
    return sizes[sizes > 1].value_counts().sort_index()
