#!/bin/bash
# step 1: 8 readings of every synthetic and real hard chart, keep the ones whose readings differ
#SBATCH --job-name=grpo-filter
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
source slurm/grpo_common.sh
gpu_py rl/filter_charts.py --model "$MODEL" --train "$SYNTH" "$REAL" --out-dir "$OUT"
