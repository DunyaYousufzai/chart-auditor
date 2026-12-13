#!/bin/bash
# step 3: pick the checkpoint on the 100 val charts (fair scorer, 9 readings, median). Test is NOT touched here
#SBATCH --job-name=grpo-val
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
source slurm/grpo_common.sh
gpu_py rl/eval_model.py --model "$MODEL" --label before --split val --no-refs
for s in 100 150 200 250; do
  M="$OUT/merged_step$s"
  [ -d "$M" ] || gpu_py src/merge_lora.py --base "$MODEL" --adapter "$OUT/train/adapter_step$s" --out "$M"
  gpu_py rl/eval_model.py --model "$M" --label "step$s" --split val --no-refs
done
