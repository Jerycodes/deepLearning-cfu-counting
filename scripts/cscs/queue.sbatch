#!/bin/bash
# Arbeitet eine Queue (configs/queues/*.txt) auf EINEM GH200-Knoten ab: 4 GPUs = 4 parallele Läufe.
# Clariden vergibt Knoten exklusiv – ein Job mit nur 1 GPU würde 3 GPUs verschenken.
#   sbatch scripts/cscs/queue.sbatch configs/queues/wave1.txt
# Abgebrochen/Zeitlimit? Einfach nochmals einreichen: fertige Läufe (summary.json) werden übersprungen.
#SBATCH --account=g234
#SBATCH --job-name=cfu-queue
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log

set -euo pipefail
QUEUE=${1:?Queue-Datei angeben, z.B. configs/queues/wave1.txt}
REPO=$HOME/deepLearning-cfu-counting
EDF=$REPO/scripts/cscs/cfu.toml
export CFU_PREPARED_ROOT=$SCRATCH/cfu/prepared
export CFU_CHECKPOINT_ROOT=$SCRATCH/cfu/checkpoints
export VENV=$SCRATCH/cfu/venv
export QUEUE

echo "Job $SLURM_JOB_ID auf $(hostname) | Queue $QUEUE | $(date)"
# Pro Task genau eine GPU (SLURM_LOCALID 0..3) und ein eigener Teil der Queue (--shard i/4).
# num_workers=16: GH200 hat 72 CPU-Kerne pro GPU; Datenladen (JPEG 1024 px) ist sonst der Engpass.
# Das ist eine technische Einstellung und kein Experiment-Faktor.
srun -ul --environment="$EDF" bash -c '
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
source $VENV/bin/activate
python scripts/run_queue.py "$QUEUE" --shard $SLURM_LOCALID/$SLURM_NTASKS --set train.num_workers=16
'
echo "Fertig: $(date)"
