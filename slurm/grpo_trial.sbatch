#!/bin/bash
# 3-step trial with the real sizes (4 charts x 8 readings): speed and GPU memory
#SBATCH --job-name=grpo-trial
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
source slurm/grpo_common.sh
gpu_py rl/train_grpo.py --model "$MODEL" --train "$SYNTH" "$REAL" --out "$OUT/trial" --max-steps 3 --charts-per-step 4 --group 8
