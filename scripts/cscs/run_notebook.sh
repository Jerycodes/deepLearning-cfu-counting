#!/bin/bash
# Führt das Abgabe-Notebook auf Clariden einmal komplett aus und speichert es MIT Outputs (in place).
# Warum auf Clariden? Teil 11/13 brauchen Checkpoints (nur auf $SCRATCH) und die vorbereiteten Bilder.
# Es wird nichts trainiert (RUN = []) und das Testset nicht ausgewertet (Teil 12 lädt nur gespeicherte Resultate).
#   cd ~/deepLearning-cfu-counting && bash scripts/cscs/run_notebook.sh
set -euo pipefail
REPO=$HOME/deepLearning-cfu-counting
cd "$REPO"
mkdir -p logs
srun -A g234 -p debug -N1 -t 00:30:00 --environment="$REPO/scripts/cscs/cfu.toml" bash -c '
set -euo pipefail
source $SCRATCH/cfu/venv/bin/activate
unset MPLBACKEND   # cfu.toml setzt Agg (für Training); im Notebook sollen Plots inline erscheinen
export CFU_PREPARED_ROOT=$SCRATCH/cfu/prepared CFU_CHECKPOINT_ROOT=$SCRATCH/cfu/checkpoints
python -c "import nbconvert, ipykernel" 2>/dev/null || pip install -q nbconvert ipykernel
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1200 --ExecutePreprocessor.kernel_name=python3 --allow-errors \
  notebooks/cfu_counting.ipynb
python - <<PY
import json
nb = json.load(open("notebooks/cfu_counting.ipynb"))
errs = [(i, o.get("ename"), o.get("evalue", "")[:200]) for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"
        for o in c.get("outputs", []) if o.get("output_type") == "error"]
print("Zellen mit Fehler:", len(errs))
for e in errs: print("  Zelle", *e)
raise SystemExit(bool(errs))
PY
' 2>&1 | tee logs/notebook-$(date +%Y%m%d-%H%M).log
