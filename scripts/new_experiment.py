#!/usr/bin/env python3
"""Neues Experiment anlegen: Config-Datei mit Hypothese + Journal-Eintrag «geplant».

    python scripts/new_experiment.py --name E03_no_augment --base E00_baseline \
        --set data.augment=false --author Jeremy \
        --why "Ohne Augmentation sollte der Val-Fehler steigen (Overfitting bei ~4'000 Bildern)."

Es entsteht configs/experiments/E03_no_augment.yaml (nur die Abweichungen vom Basis-Experiment) und
ein Eintrag «geplant» im Journal. Danach:  python -m cfu.train --config E03_no_augment
"""
import argparse
import datetime
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfu import repo_root  # noqa: E402
from cfu.config import parse_value, set_by_dotted  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="z.B. E03_no_augment (Nummer_kurzbeschreibung)")
    ap.add_argument("--base", default="E00_baseline", help="Experiment, auf dem es aufbaut")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Abweichung, z.B. data.input_size=512")
    ap.add_argument("--why", required=True, help="Hypothese: Was erwarten wir und warum?")
    ap.add_argument("--description", default="", help="Kurztitel")
    ap.add_argument("--author", default="")
    args = ap.parse_args()

    exp_dir = repo_root() / "configs" / "experiments"
    path = exp_dir / f"{args.name}.yaml"
    if path.exists():
        raise SystemExit(f"Gibt es schon: {path}")
    if not (exp_dir / f"{args.base}.yaml").exists():
        raise SystemExit(f"Basis-Experiment nicht gefunden: {args.base}")
    cfg = {"name": args.name, "description": args.description or args.name, "author": args.author,
           "created": datetime.date.today().isoformat(), "based_on": args.base, "hypothesis": args.why}
    for kv in args.set:
        k, v = kv.split("=", 1)
        set_by_dotted(cfg, k, parse_value(v))
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    journal = repo_root() / "experiments" / "JOURNAL.md"
    entry = (f"\n## {args.name} — {args.description or args.name}\n"
             f"- **Status:** geplant ({cfg['created']}, {args.author or '?'})\n"
             f"- **Hypothese / Warum:** {args.why}\n"
             f"- **Abweichung von `{args.base}`:** {', '.join(args.set) or '-'}\n"
             f"- **Resultat / Interpretation:** _(folgt nach dem Lauf – cfu.train ersetzt diesen Eintrag automatisch)_\n")
    journal.write_text(journal.read_text(encoding="utf-8").rstrip("\n") + "\n" + entry, encoding="utf-8")
    print(f"angelegt: {path}\nJournal-Eintrag ergänzt. Start:  python -m cfu.train --config {args.name}")


if __name__ == "__main__":
    main()
