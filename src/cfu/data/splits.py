"""Train/Val/Test-Splits – nachvollziehbar, gruppiert, stratifiziert, fixiert als CSV im Repo.

Zwei Split-Dateien werden erzeugt (data/splits/):

  official_v1.csv   1:1 wie im AGAR-Paper (Majchrowska et al. 2021): offizielle Train/Val-Listen,
                    zufällig 75/25 pro Subset, nur countable-Bilder. Im Paper diente das Val-Set zugleich
                    als Testset. Dieser Split hat bekannte Leakage (Mehrfach-Fotos derselben Schale in
                    Train und Val) – er dient als Vergleichs-Experiment, nicht als Hauptprotokoll.

  grouped_v1.csv    Unser Hauptprotokoll:
                    - Test  = offizielle Val-Liste, bereinigt: Schalen-Gruppen, die offiziellen Train und Val
                              überspannen, verlassen den Test komplett (-> Train/Val-Pool).
                              Test wird nur einmal am Schluss ausgewertet.
                    - Train/Val = offizielle Train-Liste, geteilt 85/15 nach Schalen-Gruppen (kein Foto
                              derselben Schale in zwei Splits), stratifiziert nach Subset × Spezies × Dichteklasse.
                    - Leere Platten (Zahl 0) werden mit denselben Regeln auf Train/Val/Test verteilt.
                    - uncountable-Bilder (Zahl = -1) sind 'unused'.

Spalten der Split-Dateien: image_id, split (train|val|test|unused), subset, count_class, n_colonies,
species, density_bin, dish_group, official_split. Jede Zeile ist damit direkt prüfbar.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cfu.data.schema import density_bin
from cfu.data.stats import chi2_independence, describe_counts, ks_two_sample

SPLIT_COLUMNS = ["image_id", "split", "subset", "count_class", "n_colonies", "species", "density_bin",
                 "dish_group", "official_split"]
USED_SPLITS = ("train", "val", "test")


def _with_meta(index: pd.DataFrame, split: pd.Series) -> pd.DataFrame:
    out = index[["image_id", "subset", "count_class", "n_colonies", "species", "dish_group", "official_split"]].copy()
    out["density_bin"] = out["n_colonies"].apply(density_bin)
    out["split"] = split.values
    return out[SPLIT_COLUMNS]


def make_official_split(index: pd.DataFrame) -> pd.DataFrame:
    """1:1 Paper-Protokoll: train/val aus den offiziellen Listen, alles andere 'unused'."""
    split = index["official_split"].where(index["official_split"].isin(["train", "val"]), "unused")
    return _with_meta(index, split)


def make_grouped_split(index: pd.DataFrame, val_frac: float = 0.15, test_frac_empty: float = 0.25,
                       seed: int = 42, verbose: bool = True) -> pd.DataFrame:
    """Gruppierter, stratifizierter Split (siehe Modul-Docstring)."""
    rng = np.random.default_rng(seed)
    df = index.copy()
    df["density_bin"] = df["n_colonies"].apply(density_bin)
    df["split"] = "unused"
    eligible = df["count_class"].isin(["countable", "empty"])

    # 1) Test = offizielle Val-Liste
    df.loc[df["official_split"] == "val", "split"] = "test"

    # 2) Leere Platten: nach Schalen-Gruppe und Subset zufällig ~25 % in den Test (wie das offizielle Verhältnis)
    empties = df[(df["count_class"] == "empty")]
    for subset, g in empties.groupby("subset"):
        groups = g["dish_group"].unique().copy()
        rng.shuffle(groups)
        n_target = int(round(test_frac_empty * len(g)))
        taken = 0
        for grp in groups:
            if taken >= n_target:
                break
            members = df.index[(df["dish_group"] == grp)]
            df.loc[members, "split"] = "test"
            taken += len(members)

    # 3) Leakage-Bereinigung: Schalen-Gruppen, die Test (offizielles Val) und offiziellen Train überspannen,
    #    verlassen den Test komplett und werden in Schritt 4 als Ganzes auf Train/Val verteilt
    moved = 0
    for grp, g in df[eligible].groupby("dish_group"):
        if len(g) < 2:
            continue
        has_test = (g["split"] == "test").any()
        has_train_side = (g["official_split"] == "train").any()
        if has_test and has_train_side:
            moved += int((g["split"] == "test").sum())
            df.loc[g.index, "split"] = "pool"

    # 4) Train/Val aus dem Rest (offizieller Train + restliche leere Platten), gruppiert + stratifiziert
    pool = df[eligible & (df["split"] != "test")].copy()
    pool["stratum"] = pool["subset"] + "|" + pool["species"] + "|" + pool["density_bin"]
    group_stratum = pool.groupby("dish_group")["stratum"].agg(lambda s: s.value_counts().index[0])
    stratum_size = pool["stratum"].value_counts().to_dict()
    val_count = {k: 0 for k in stratum_size}
    groups = group_stratum.index.to_numpy().copy()
    rng.shuffle(groups)
    assign = {}
    for grp in groups:
        st = group_stratum[grp]
        n = int((pool["dish_group"] == grp).sum())
        if val_count[st] + n <= val_frac * stratum_size[st] + 0.5 * n:  # Gruppe passt noch ins Val-Kontingent
            assign[grp] = "val"
            val_count[st] += n
        else:
            assign[grp] = "train"
    df.loc[pool.index, "split"] = pool["dish_group"].map(assign).values

    out = _with_meta(index, df["split"])
    if verbose:
        counts = out["split"].value_counts().to_dict()
        print(f"Gruppierter Split (seed {seed}): {counts}")
        print(f"  Leakage-Bereinigung: {moved} Bilder aus dem offiziellen Val in den Train/Val-Pool verschoben "
              f"(dieselbe Schale ist auch im offiziellen Train fotografiert)")
    return out


def verify_split(index: pd.DataFrame, split: pd.DataFrame, verbose: bool = True) -> dict:
    """Harte Prüfungen + Statistik. Wirft AssertionError bei Verletzung der Regeln."""
    df = split.merge(index[["image_id", "background", "species_set"]], on="image_id", how="left")
    used = df[df["split"].isin(USED_SPLITS)]
    problems = []

    # Regel 1: keine Schalen-Gruppe in mehreren Splits
    spans = used.groupby("dish_group")["split"].nunique()
    leaking = spans[spans > 1]
    if len(leaking):
        problems.append(f"{len(leaking)} Schalen-Gruppen liegen in mehreren Splits (Leakage)")

    # Regel 2: keine uncountable-Bilder im Training/Val/Test
    if (used["count_class"] == "uncountable").any():
        problems.append("uncountable-Bilder (Zahl -1) in einem Split")

    # Regel 3: Test enthält nur Bilder der offiziellen Val-Liste oder leere Platten
    bad_test = used[(used["split"] == "test") & (used["official_split"] == "train")]
    if len(bad_test):
        problems.append(f"{len(bad_test)} Test-Bilder stammen aus der offiziellen Train-Liste")

    result = {"ok": not problems, "problems": problems,
              "n_per_split": used["split"].value_counts().to_dict(),
              "groups_in_multiple_splits": int(len(leaking))}

    # Statistik: Vergleichbarkeit der Splits
    tests = {}
    if "val" in used["split"].values:
        for s in ("val", "test"):
            if s not in used["split"].values:
                continue
            tr = used[used["split"] == "train"]
            ot = used[used["split"] == s]
            tests[f"species_train_vs_{s}"] = chi2_independence(
                pd.concat([tr["species"], ot["species"]]), pd.Series(["train"] * len(tr) + [s] * len(ot)))
            tests[f"count_train_vs_{s}"] = ks_two_sample(tr["n_colonies"], ot["n_colonies"])
            for subset, g in used.groupby("subset"):
                a, b = g[g["split"] == "train"]["n_colonies"], g[g["split"] == s]["n_colonies"]
                if len(a) > 10 and len(b) > 10:
                    tests[f"count_train_vs_{s}_{subset}"] = ks_two_sample(a, b)
    result["tests"] = tests
    if verbose:
        print("Split-Prüfung:", "OK" if result["ok"] else "PROBLEME: " + "; ".join(problems))
        print("  Bilder pro Split:", result["n_per_split"])
        for k, v in tests.items():
            print(f"  {k}: stat={v['statistic']:.3f} p={v['p_value']:.3f} [{v['method']}]")
    return result


# ----------------------------------------------------------------------------------------------
# Report (Markdown + Grafiken) – damit jede/r im Repo nachvollziehen kann, wie gesplittet wurde
# ----------------------------------------------------------------------------------------------

def _md_table(df: pd.DataFrame, index: bool = True, floatfmt: str = ".1f") -> str:
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(format(v, floatfmt) if not np.isnan(v) else "")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_split_report(index: pd.DataFrame, split: pd.DataFrame, name: str, out_dir: str | Path,
                       verification: dict, extra_notes: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    df = split.merge(index[["image_id", "background"]], on="image_id", how="left")
    used = df[df["split"].isin(USED_SPLITS)]
    order = [s for s in USED_SPLITS if s in used["split"].values]

    md = [f"# Split-Report: `{name}.csv`", ""]
    md.append(f"Prüfung: **{'OK' if verification['ok'] else 'PROBLEME'}**"
              + ("" if verification["ok"] else " – " + "; ".join(verification["problems"])))
    md.append("")
    if extra_notes:
        md += [extra_notes, ""]

    md += ["## Bilder pro Split", ""]
    t = pd.crosstab([used["subset"], used["count_class"]], used["split"], margins=True)
    md += [_md_table(t), ""]

    md += ["## Spezies-Anteile pro Split (%)", ""]
    md += [_md_table((pd.crosstab(used["species"], used["split"], normalize="columns") * 100).round(1)), ""]

    md += ["## Dichteklassen pro Split (%)", ""]
    dens = pd.crosstab(used["density_bin"], used["split"], normalize="columns") * 100
    md += [_md_table(dens.round(1)), ""]

    md += ["## Koloniezahl pro Split", ""]
    rows = {s: describe_counts(used[used["split"] == s]["n_colonies"]) for s in order}
    desc = pd.DataFrame(rows).T[["n", "mean", "std", "min", "p25", "median", "p75", "p95", "max", "skew"]]
    desc["n"] = desc["n"].astype(int)
    desc.index.name = "split"
    md += [_md_table(desc), ""]

    md += ["## Statistische Tests (Vergleichbarkeit der Splits)", ""]
    md += ["Nullhypothese: gleiche Verteilung. Grosse p-Werte (> 0.05) = kein Hinweis auf einen Unterschied. "
           "Bei tausenden Bildern werden auch winzige Unterschiede signifikant – deshalb zählt die Effektgrösse: "
           "KS-Distanz D < 0.05 bzw. Cramérs V < 0.1 = vernachlässigbar.", ""]
    trows = [{"Test": k, "Statistik": round(v["statistic"], 4), "Effekt (D bzw. V)": round(v.get("cramers_v", v["statistic"]), 4),
              "p-Wert": round(v["p_value"], 4), "Methode": v["method"]}
             for k, v in verification.get("tests", {}).items()]
    if trows:
        md += [_md_table(pd.DataFrame(trows), index=False, floatfmt=".4f"), ""]

    md += ["## Schalen-Gruppen", ""]
    sizes = used.groupby("dish_group").size()
    multi = sizes[sizes > 1]
    md.append(f"- Bilder mit Mehrfach-Foto derselben Schale (in den verwendeten Splits): {int(multi.sum())} in {len(multi)} Gruppen")
    md.append(f"- Gruppen, die in mehreren Splits liegen: **{verification['groups_in_multiple_splits']}** (muss 0 sein)")
    md.append("")

    # Grafiken
    fig, axes = plt.subplots(1, len(order), figsize=(4.5 * len(order), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, order):
        v = used[(used["split"] == s) & (used["n_colonies"] >= 0)]["n_colonies"]
        ax.hist(v, bins=np.arange(0, 305, 5), color="#4C72B0")
        ax.set_title(f"{s} (n={len(v)}, Median {v.median():.0f})")
        ax.set_xlabel("Kolonien pro Bild")
    axes[0].set_ylabel("Bilder")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}_counts.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    share = pd.crosstab(used["split"], used["species"], normalize="index") * 100
    share.loc[order].plot(kind="bar", stacked=True, ax=ax, colormap="tab20", width=0.6)
    ax.set_ylabel("%")
    ax.set_title("Spezies-Anteile pro Split")
    ax.legend(fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}_species.png", dpi=110)
    plt.close(fig)

    md += ["## Grafiken", "", f"![Koloniezahl](figures/{name}_counts.png)", "", f"![Spezies](figures/{name}_species.png)", ""]

    path = out_dir / f"{name}_report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def load_split(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"image_id": str})
