"""Führt results.csv und JOURNAL.md vom Cluster mit den lokalen Dateien zusammen – ohne etwas zu löschen.

- results.csv: Zeilen mit Run-Namen, die lokal fehlen, werden angehängt; lokale Zeilen bleiben unverändert.
- JOURNAL.md: Einträge (ab `## <name>` mit Marker `<!-- run:NAME -->`), deren Marker lokal fehlt, werden angehängt.
Aufruf: python3 scripts/cscs/merge_results.py experiments/.cscs_inbox
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
inbox = Path(sys.argv[1])

# results.csv
local_p, remote_p = ROOT / "experiments" / "results.csv", inbox / "results.csv"
with open(local_p, newline="") as f:
    local = list(csv.DictReader(f))
with open(remote_p, newline="") as f:
    reader = csv.DictReader(f)
    remote, fields = list(reader), reader.fieldnames
have = {r["run"] for r in local}
new_rows = [r for r in remote if r["run"] not in have]
if new_rows:
    with open(local_p, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, quoting=csv.QUOTE_MINIMAL)
        w.writerows(new_rows)
print(f"results.csv: {len(new_rows)} neue Zeilen:", ", ".join(r["run"] for r in new_rows) or "-")

# JOURNAL.md
lj, rj = (ROOT / "experiments" / "JOURNAL.md").read_text(encoding="utf-8"), (inbox / "JOURNAL.md").read_text(encoding="utf-8")
blocks = re.split(r"(?m)^(?=## )", rj)
added = []
for b in blocks:
    m = re.search(r"<!-- run:(\S+) -->", b)
    if m and m.group(0) not in lj:
        lj = lj.rstrip("\n") + "\n\n" + b.rstrip("\n") + "\n"
        added.append(m.group(1))
if added:
    (ROOT / "experiments" / "JOURNAL.md").write_text(lj, encoding="utf-8")
print("JOURNAL.md: neue Einträge:", ", ".join(added) or "-")
