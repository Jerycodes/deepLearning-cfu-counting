#!/usr/bin/env bash
# Faktor Batchgrösse auf einem Mac mit Apple-GPU (MPS): Referenz + Batch 16 + Batch 64, nacheinander.
#
# Warum eine eigene Referenz? Die Clariden-Läufe (GH200, CUDA) und ein Mac (MPS) rechnen leicht unterschiedlich.
# Ein fairer Ein-Faktor-Vergleich braucht deshalb die Baseline auf demselben Gerät (E00_baseline_mps).
# Jeder Lauf schreibt wie immer Run-Ordner, eine Zeile in experiments/results.csv und einen Journal-Eintrag.
#
#   bash scripts/mac/run_batch_mps.sh            # prüft die Umgebung, dann alle drei Läufe (je max. 20 Epochen)
#   bash scripts/mac/run_batch_mps.sh --check    # nur prüfen (Python, PyTorch, MPS, Daten) – schreibt nichts
#
# Python-Umgebung: .venv im Repo, sonst $VENV (Pfad zu einer venv), sonst das aktive python3.
# Fehlt sie:  python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[train,stats]"
# Abbrechen mit Ctrl-C ist sicher: Fertige Läufe werden beim nächsten Start übersprungen, ein abgebrochener neu gestartet.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
elif [[ -n "${VENV:-}" && -f "$VENV/bin/activate" ]]; then
  source "$VENV/bin/activate"
fi
export PYTORCH_ENABLE_MPS_FALLBACK=1
LOG_DIR="${LOG_DIR:-$HOME/deeplearning/_tmp/logs}"
WORKERS="${WORKERS:-6}"
AUTHOR="${AUTHOR:-Jeremy}"

python3 - <<'PY'
import sys
try:
    import torch
except ImportError:
    sys.exit("PyTorch fehlt. Einmalig: python3 -m venv .venv && source .venv/bin/activate && pip install -e \".[train,stats]\"")
try:
    from cfu.paths import get_path
except ImportError:
    sys.exit("Paket cfu fehlt in dieser Umgebung. Einmalig im Repo: pip install -e \".[train,stats]\"")
mps = torch.backends.mps.is_available()
img = get_path("prepared_root") / "agar_lowres_1024" / "images"
n = len(list(img.glob("*.jpg"))) if img.exists() else 0
print(f"Python {sys.version.split()[0]} · PyTorch {torch.__version__} · MPS {'ja' if mps else 'NEIN'} · Bilder in {img}: {n}")
if not mps:
    sys.exit("Keine Apple-GPU (MPS) gefunden – auf CPU würde ein Lauf viele Stunden dauern. Abbruch.")
if n < 4686:
    sys.exit("Bilder fehlen: prepared_root in configs/paths.local.yaml prüfen (erwartet 4686 Bilder in agar_lowres_1024/images).")
PY
if [[ "${1:-}" == "--check" ]]; then
  echo "Umgebung ok."
  exit 0
fi

mkdir -p "$LOG_DIR"
for spec in "E00_baseline E00_baseline_mps" "E17_bs16 E17_bs16_mps" "E17_bs64 E17_bs64_mps"; do
  set -- $spec
  if [[ -f "experiments/runs/$2/summary.json" ]]; then
    echo "$2: bereits vorhanden – übersprungen"; continue
  fi
  echo "===== $2 (Start $(date '+%H:%M')) ====="
  python3 -m cfu.train --config "$1" --name "$2" --set train.num_workers="$WORKERS" --set author="$AUTHOR" 2>&1 | tee "$LOG_DIR/$2.log"
done
python3 scripts/results_table.py > /dev/null
echo "Fertig ($(date '+%H:%M')). Resultate: experiments/runs/E*_mps/, experiments/results.csv, experiments/JOURNAL.md"
