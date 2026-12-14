#!/bin/bash
# Generic GPU array job: runs line (SLURM_ARRAY_TASK_ID + 1) of $JOBFILE from the repository root.
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=12G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/%x_%A_%a.log
cd /srv/cluster/Firoz/others/GH-MoE-ViT
export PY=/srv/cluster/Firoz/others/.venv-ghmoe/bin/python
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$JOBFILE")
echo "[$(hostname) $(date '+%F %T')] $CMD"
eval "$CMD"
echo "[$(date '+%F %T')] exit $?"
