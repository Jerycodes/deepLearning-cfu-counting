#!/usr/bin/env python3
"""Schritt 3: Splits erzeugen, prüfen und dokumentieren.

    python scripts/make_splits.py [--seed 42] [--val-frac 0.15]

Schreibt data/splits/official_v1.csv, data/splits/grouped_v1.csv, die Reports
data/splits/*_report.md (+ figures/) und data/splits/split_summary.json.
Beide Splits sind danach FIX: alle Experimente benutzen dieselben Dateien (Prinzip «Split fixieren», Woche 3).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.data.agar_index import load_index  # noqa: E402
from cfu.data.splits import make_grouped_split, make_official_split, verify_split, write_split_report  # noqa: E402

OFFICIAL_NOTE = """**Protokoll 1:1 wie im AGAR-Paper** (Majchrowska et al. 2021): offizielle Listen `training_lists/*.txt`,
zufällig ~75/25 pro Subset, nur countable-Bilder; das Val-Set diente im Paper zugleich als Testset.
Bekannte Schwäche: Mehrfach-Fotos derselben Schale liegen teils in Train und Val (siehe «Schalen-Gruppen»).
Dieser Split wird nur für das Vergleichs-Experiment mit dem Paper verwendet."""

GROUPED_NOTE = """**Hauptprotokoll:** Test = offizielle Val-Liste ohne Schalen, die auch im offiziellen Train fotografiert wurden;
Train/Val = offizielle Train-Liste, 85/15 nach Schalen-Gruppen und stratifiziert (Subset × Spezies × Dichteklasse);
leere Platten (Zahl 0) mit denselben Regeln verteilt; uncountable (Zahl -1) nicht verwendet."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.15)
    args = ap.parse_args()
    out = repo_root() / "data" / "splits"
    out.mkdir(parents=True, exist_ok=True)
    index = load_index(repo_root() / "data" / "index" / "agar_index.csv")
    if (index["dish_group"] < 0).any():
        raise SystemExit("dish_group fehlt – zuerst scripts/find_duplicates.py ausführen.")

    summary = {}
    official = make_official_split(index)
    official.to_csv(out / "official_v1.csv", index=False)
    v = verify_split(index, official)
    write_split_report(index, official, "official_v1", out, v, OFFICIAL_NOTE)
    summary["official_v1"] = {"n": v["n_per_split"], "groups_in_multiple_splits": v["groups_in_multiple_splits"]}

    grouped = make_grouped_split(index, val_frac=args.val_frac, seed=args.seed)
    grouped.to_csv(out / "grouped_v1.csv", index=False)
    v2 = verify_split(index, grouped)
    if not v2["ok"]:
        raise SystemExit("Gruppierter Split verletzt Regeln: " + "; ".join(v2["problems"]))
    write_split_report(index, grouped, "grouped_v1", out, v2, GROUPED_NOTE)
    summary["grouped_v1"] = {"seed": args.seed, "val_frac": args.val_frac, "n": v2["n_per_split"],
                             "groups_in_multiple_splits": v2["groups_in_multiple_splits"],
                             "tests": {k: {"statistic": round(t["statistic"], 4), "p_value": round(t["p_value"], 4)} for k, t in v2["tests"].items()}}
    with open(out / "split_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"geschrieben: {out}/official_v1.csv, grouped_v1.csv, *_report.md, split_summary.json")


if __name__ == "__main__":
    main()
