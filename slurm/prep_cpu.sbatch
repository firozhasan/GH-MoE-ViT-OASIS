#!/bin/bash
# CPU preprocessing (ANTs) on the CPU node: OASIS-1 raw re-processing and OASIS-2, re-runnable (skips finished subjects)
#SBATCH --partition=lab
#SBATCH --nodelist=diu-node02
#SBATCH --cpus-per-task=24
#SBATCH --mem=14G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x_%j.log
cd /srv/cluster/Firoz/others/GH-MoE-ViT
PY=/srv/cluster/Firoz/others/.venv-ghmoe/bin/python
for ds in ${DATASETS:-oasis1raw oasis2}; do
  $PY -u src/prep_t88_ours.py run $ds --workers 4 --threads 6 2>&1 | grep --line-buffered -v "WARNING\|deprecated\|^$"
done
echo "[$(date '+%F %T')] done"
