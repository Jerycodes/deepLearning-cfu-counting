"""Arbeitet eine Warteschlange von Läufen nacheinander ab – unabhängig von der Rechenumgebung.

Jede Zeile der Queue-Datei (configs/queues/*.txt):
    <run_name>  <config>  [KEY=VALUE ...]
z.B.  E00_baseline_s7  E00_baseline  train.seed=7
Leere Zeilen und #-Kommentare werden ignoriert.

- Läufe mit vorhandenem experiments/runs/<run_name>/summary.json werden übersprungen (fortsetzbar nach Abbruch).
- --shard i/n verteilt die Queue auf n parallele Jobs/GPUs (Job i nimmt jede n-te Zeile).
- --set KEY=VALUE gilt zusätzlich für alle Läufe (z.B. train.num_workers=8) – ändert keine Experiment-Faktoren!
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_queue(path: Path) -> list[tuple[str, str, list[str]]]:
    jobs = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        name, config, *sets = line.split()
        jobs.append((name, config, sets))
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("queue", help="Queue-Datei, z.B. configs/queues/wave1.txt")
    ap.add_argument("--shard", default="0/1", help="i/n: nur jede n-te Zeile ab i (Parallelisierung)")
    ap.add_argument("--set", action="append", default=[], help="technische Overrides für alle Läufe")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    i, n = (int(x) for x in args.shard.split("/"))
    jobs = parse_queue(Path(args.queue))[i::n]
    failed = []
    for name, config, sets in jobs:
        if (ROOT / "experiments" / "runs" / name / "summary.json").exists():
            print(f"[skip] {name} ist schon fertig")
            continue
        cmd = [sys.executable, "-m", "cfu.train", "--config", config, "--name", name]
        for s in sets + args.set:
            cmd += ["--set", s]
        print("[run]", " ".join(cmd), flush=True)
        if args.dry_run:
            continue
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            failed.append(name)
            print(f"[fail] {name} – weiter mit dem nächsten Lauf", flush=True)
    if failed:
        print("Fehlgeschlagen:", ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
