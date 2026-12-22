#!/usr/bin/env bash
# E18 – Idee aus der Laborpraxis: Zählt ein Modell nur die gewünschte Spezies? Je drei Seeds (42/7/123) auf dem Mac Studio.
#   bash scripts/mac/e18_spezies.sh rein      # E18_ecoli_rein: nur E.-coli-Reinkulturen im Training,
#                                             #   danach Auswertung auf allen Val-Platten (--all-species)
#   bash scripts/mac/e18_spezies.sh zaehler   # E18_ecoli_zaehler: alle Platten, Ziel = Zahl der E.-coli-Kolonien
#                                             #   (Val enthält schon alle Platten)
# Kein Testset. Fertige Läufe werden übersprungen (seeds.sh). Läuft mit dem alten bash 3.2 von macOS.
set -eu
cd "$(dirname "$0")/../.."
case "${1:-}" in
  rein) CONFIG=E18_ecoli_rein ;;
  zaehler) CONFIG=E18_ecoli_zaehler ;;
  *) echo "Aufruf: bash scripts/mac/e18_spezies.sh rein|zaehler" >&2; exit 2 ;;
esac
NAME="${CONFIG}_studio"
bash scripts/mac/seeds.sh "$CONFIG" "$NAME"
if [ "$1" = "rein" ]; then
  for run in "$NAME" "${NAME}_s7" "${NAME}_s123"; do
    if [ -f "experiments/runs/$run/val_alle_spezies_predictions.csv" ]; then
      echo "$run: Auswertung auf allen Spezies schon vorhanden – übersprungen"
      continue
    fi
    python -m cfu.evaluate --run "$run" --split val --all-species
  done
fi
echo "Fertig ($(date '+%H:%M')): $CONFIG"
