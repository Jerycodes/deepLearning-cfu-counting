#!/usr/bin/env bash
# Faktor Batchgrösse auf einem Mac mit Apple-GPU (MPS): Referenz + Batch 16 + Batch 64, nacheinander.
#
# Warum eine eigene Referenz? Die Clariden-Läufe (GH200, CUDA) und ein Mac (MPS) rechnen leicht unterschiedlich.
# Ein fairer Ein-Faktor-Vergleich braucht deshalb die Baseline auf demselben Gerät (E00_baseline_mps).
# Jeder Lauf schreibt wie immer Run-Ordner, eine Zeile in experiments/results.csv und einen Journal-Eintrag.
#
#   bash scripts/mac/run_batch_mps.sh            # alle drei Läufe (je 20 Epochen)
#   bash scripts/mac/run_batch_mps.sh --bench    # nur Kurztest: 2 Epochen, nichts wird protokolliert
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
LOG_DIR="${LOG_DIR:-$HOME/deeplearning/_tmp/logs}"
mkdir -p "$LOG_DIR"
WORKERS="${WORKERS:-6}"

if [[ "${1:-}" == "--bench" ]]; then
  python -m cfu.train --config E00_baseline --smoke --set train.num_workers="$WORKERS"
  exit 0
fi

for spec in "E00_baseline E00_baseline_mps" "E17_bs16 E17_bs16_mps" "E17_bs64 E17_bs64_mps"; do
  set -- $spec
  if [[ -f "experiments/runs/$2/summary.json" ]]; then
    echo "$2: bereits vorhanden – übersprungen"; continue
  fi
  echo "===== $2 ($(date '+%H:%M')) ====="
  python -m cfu.train --config "$1" --name "$2" --set train.num_workers="$WORKERS" 2>&1 | tee "$LOG_DIR/$2.log"
done
python scripts/results_table.py
echo "Fertig ($(date '+%H:%M')). Resultate: experiments/runs/E*_mps/, experiments/results.csv, experiments/JOURNAL.md"
