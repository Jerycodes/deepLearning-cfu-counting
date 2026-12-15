#!/usr/bin/env bash
# Eine Config mit den drei Projekt-Seeds nacheinander rechnen: 42, 7, 123.
# Namen wie im Projekt: <NAME> (Seed 42), <NAME>_s7, <NAME>_s123 – results_table fasst sie als ein Experiment zusammen.
#
# Gedacht für den Mac Studio (GitHub > Actions > Mac Studio > Run workflow), ein Auftrag pro Config, z.B.:
#   bash scripts/mac/seeds.sh E00_baseline E00_baseline_studio
#   bash scripts/mac/seeds.sh E17_bs16 E17_bs16_studio
#   bash scripts/mac/seeds.sh E17_bs64 E17_bs64_studio
# Namen mit Gerät (_studio, _mps für Jeremys MacBook): Faktoren nur mit der Referenz vom selben Gerät vergleichen.
# Fertige Läufe (summary.json vorhanden) werden übersprungen. Läuft auch mit dem alten bash 3.2 von macOS.
set -eu
cd "$(dirname "$0")/../.."
if [ "$#" -ne 2 ]; then
  echo "Aufruf: bash scripts/mac/seeds.sh <CONFIG> <RUN-NAME>" >&2
  exit 2
fi
CONFIG="$1"
NAME="$2"
for seed in 42 7 123; do
  if [ "$seed" = "42" ]; then run="$NAME"; else run="${NAME}_s${seed}"; fi
  if [ -f "experiments/runs/$run/summary.json" ]; then
    echo "$run: bereits vorhanden – übersprungen"
    continue
  fi
  echo "===== $run (Seed $seed, Start $(date '+%H:%M')) ====="
  python -m cfu.train --config "$CONFIG" --name "$run" --set train.seed="$seed" \
    --set train.num_workers="${WORKERS:-6}" --set author="${AUTHOR:-Jeremy}"
done
echo "Fertig ($(date '+%H:%M')): $NAME mit Seeds 42, 7, 123"
