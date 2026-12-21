#!/bin/bash
# Einmalig auf dem Login-Knoten von Clariden ausführen (nach scripts/cscs/sync_to_cscs.sh vom Mac):
#   ssh -A clariden
#   cd ~/deepLearning-cfu-counting && bash scripts/cscs/setup.sh
# Legt auf $SCRATCH ein venv an, das die Pakete des Containers mitbenutzt (torch, torchvision, numpy ...)
# und installiert das Projekt darüber. Prüft danach GPU, Datenpfade und die Pipeline (Smoke-Test).
set -euo pipefail
ACCOUNT=${ACCOUNT:-g234}
REPO=$HOME/deepLearning-cfu-counting
EDF=$REPO/scripts/cscs/cfu.toml
mkdir -p "$SCRATCH/cfu/prepared" "$SCRATCH/cfu/checkpoints" "$REPO/logs"

srun -A "$ACCOUNT" -p debug -N1 -t 00:30:00 --environment="$EDF" bash -c "
set -e
python -m venv --system-site-packages $SCRATCH/cfu/venv
source $SCRATCH/cfu/venv/bin/activate
pip install -q -e '.[stats]'
python -c 'import torch, torchvision; print(\"torch\", torch.__version__, \"| tv\", torchvision.__version__, \"| GPUs\", torch.cuda.device_count(), torch.cuda.get_device_name(0))'
export CFU_PREPARED_ROOT=$SCRATCH/cfu/prepared CFU_CHECKPOINT_ROOT=$SCRATCH/cfu/checkpoints
python -m cfu.paths
python -m cfu.train --config E00_baseline --smoke
"
echo "Setup fertig. Smoke-Run (E00_baseline_smoke) bitte nicht committen – er ist nur ein Pipeline-Test."
