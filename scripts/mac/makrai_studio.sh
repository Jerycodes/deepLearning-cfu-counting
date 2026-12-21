#!/usr/bin/env bash
# Externer Test (Makrai) auf dem Mac Studio – alle Modelle vom selben Gerät:
#   1. finales Modell (Dichtekarte, ResNet50) einmal neu trainieren: E16_density_r50_studio (Seed 42)
#   2. Makrai auswerten: dieses Modell und die drei Studio-Baselines (E00_baseline_studio, _s7, _s123)
# Warum neu trainieren? Die Checkpoints von E16 liegen nur auf Clariden. Kein AGAR-Testset – nur Makrai.
#
#   Auftrag (GitHub > Actions > Mac Studio, Branch abgabe/integration):  bash scripts/mac/makrai_studio.sh
#
# Eine fehlgeschlagene Auswertung bricht den Auftrag nicht ab, damit das Training trotzdem zurückgeschrieben wird.
set -eu
cd "$(dirname "$0")/../.."
if [ -f experiments/runs/E16_density_r50_studio/summary.json ]; then
  echo "E16_density_r50_studio: bereits trainiert – übersprungen"
else
  python -m cfu.train --config E16_density_r50 --name E16_density_r50_studio \
    --set train.num_workers="${WORKERS:-6}" --set author="${AUTHOR:-Jeremy}"
fi
for run in E16_density_r50_studio E00_baseline_studio E00_baseline_studio_s7 E00_baseline_studio_s123; do
  echo "===== Makrai: $run ====="
  python -m cfu.evaluate --run "$run" --external makrai || echo "Warnung: Makrai-Auswertung für $run fehlgeschlagen"
done
echo "Fertig: experiments/runs/<RUN>/external_makrai_predictions.csv und _metrics.json"
