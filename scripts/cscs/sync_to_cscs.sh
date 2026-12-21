#!/bin/bash
# Auf dem MAC ausführen: Code und vorbereitete Bilder nach Clariden kopieren.
#   bash scripts/cscs/sync_to_cscs.sh                # Code + Daten (agar_lowres_1024)
#   bash scripts/cscs/sync_to_cscs.sh --code-only    # nur Code (nach Änderungen)
# Voraussetzung: «ssh clariden» funktioniert (cscs-keygen / ~/.ssh/config laut CSCS-Doku).
set -euo pipefail
HOST=${CSCS_HOST:-clariden}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PREPARED=${CFU_PREPARED_LOCAL:-$HOME/Datasets/prepared}
DATASETS=${DATASETS:-agar_lowres_1024}
SCRATCH_REMOTE=$(ssh "$HOST" 'echo $SCRATCH')
echo "Clariden-Scratch: $SCRATCH_REMOTE"

# Code inkl. .git (für git_commit im Journal), ohne Rohdaten/Checkpoints/lokale Pfade
rsync -az \
  --exclude '.venv/' --exclude 'venv/' --exclude '.DS_Store' \
  --exclude 'data/raw/' --exclude 'data/prepared/' --exclude 'checkpoints/' --exclude 'logs/' \
  --exclude 'configs/paths.local.yaml' --exclude '__pycache__/' --exclude '.pytest_cache/' --exclude '*.egg-info/' \
  --exclude 'experiments/results.csv' --exclude 'experiments/JOURNAL.md' --exclude 'experiments/runs/' \
  --exclude 'experiments/.cscs_inbox/' --exclude 'experiments/.write.lock' \
  "$REPO/" "$HOST:deepLearning-cfu-counting/"
# Resultate nur beim ersten Mal kopieren – danach ist der Cluster für seine Läufe die Quelle
# (zurückholen mit sync_from_cscs.sh), damit ein erneutes Code-Sync keine Cluster-Resultate überschreibt.
rsync -az --ignore-existing --exclude 'checkpoints/' \
  "$REPO/experiments/results.csv" "$REPO/experiments/JOURNAL.md" "$REPO/experiments/runs" \
  "$HOST:deepLearning-cfu-counting/experiments/"

if [[ "${1:-}" != "--code-only" ]]; then
  ssh "$HOST" "mkdir -p $SCRATCH_REMOTE/cfu/prepared"
  for d in $DATASETS; do
    [[ -d "$PREPARED/$d" ]] || { echo "FEHLT lokal: $PREPARED/$d (erst scripts/prepare_images.py laufen lassen)"; exit 1; }
    rsync -az --progress "$PREPARED/$d" "$HOST:$SCRATCH_REMOTE/cfu/prepared/"
  done
fi
echo "OK. Weiter auf Clariden: ssh -A $HOST; cd ~/deepLearning-cfu-counting"
