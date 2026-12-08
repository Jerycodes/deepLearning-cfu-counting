#!/bin/bash
# Auf dem MAC ausführen: fertige Läufe von Clariden holen und ins lokale Repo übernehmen.
# Überschreibt nichts: Run-Ordner nur, wenn lokal noch nicht vorhanden; results.csv und JOURNAL.md
# werden per scripts/cscs/merge_results.py zusammengeführt (nur neue Runs werden angehängt).
set -euo pipefail
HOST=${CSCS_HOST:-clariden}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
INBOX=$REPO/experiments/.cscs_inbox
mkdir -p "$INBOX"
# je eine Quelle pro Aufruf (macOS-openrsync kann nicht mehrere entfernte Quellen)
for f in results.csv JOURNAL.md; do
  rsync -az "$HOST:deepLearning-cfu-counting/experiments/$f" "$INBOX/"
done
# nur abgeschlossene Läufe (mit summary.json), ohne Checkpoints (die bleiben auf $SCRATCH/cfu/checkpoints)
for run in $(ssh "$HOST" 'cd deepLearning-cfu-counting/experiments/runs && ls -d */summary.json 2>/dev/null | xargs -n1 dirname'); do
  if [[ -e "$REPO/experiments/runs/$run" ]]; then
    # bestehender Lauf: nur NEUE Dateien holen (z.B. Cross-Domain-Auswertungen), nichts überschreiben
    rsync -az --ignore-existing --exclude 'checkpoints/' "$HOST:deepLearning-cfu-counting/experiments/runs/$run" "$REPO/experiments/runs/"
    continue
  fi
  rsync -az --exclude 'checkpoints/' "$HOST:deepLearning-cfu-counting/experiments/runs/$run" "$REPO/experiments/runs/"
  echo "[neu]  $run"
done
# Bildansichten (scripts/inspect_images.py), falls auf dem Cluster erzeugt
if ssh "$HOST" 'test -d deepLearning-cfu-counting/experiments/inspect'; then
  rsync -az --exclude '_TEST*' "$HOST:deepLearning-cfu-counting/experiments/inspect/" "$REPO/experiments/inspect/"
fi
# Finaler Test (cfu.evaluate --split test --final): nur neue Dateien holen, lokal nie überschreiben
if ssh "$HOST" 'test -d deepLearning-cfu-counting/experiments/final_test'; then
  rsync -az --ignore-existing "$HOST:deepLearning-cfu-counting/experiments/final_test/" "$REPO/experiments/final_test/"
  echo "[neu]  experiments/final_test/ (falls vorhanden)"
fi
python3 "$REPO/scripts/cscs/merge_results.py" "$INBOX"
