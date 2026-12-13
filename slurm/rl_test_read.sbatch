#!/bin/bash
# submit: a=$(bash slurm/sbatch.sh --parsable slurm/rl_test_read.sbatch); sbatch --partition=epyc2 --dependency=afterok:$a slurm/rl_test_score.sbatch
# GRPO step 100 on the 987 test charts (and the val charts the scorers need), 9 readings, T 0.7, FP8 and bf16
#SBATCH --job-name=rl-test-read
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
M=$PROJ_STORE/grpo_dunya/merged_step100
D=data/datikz_pgf; R=outputs/readings
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu_py src/run_reader.py --reader qwen --model "$M" --n 9 --temperature 0.7 --quantization fp8 \
  --manifest $D/test_hr/manifest.jsonl $D/val_hr/manifest.jsonl \
  --out $R/grpo_dunya_s100_fp8_datikz_hr_test_n9.jsonl $R/grpo_dunya_s100_fp8_datikz_hr_val_n9.jsonl
gpu_py src/run_reader.py --reader qwen --model "$M" --n 9 --temperature 0.7 \
  --manifest $D/test_hr/manifest.jsonl $D/val_hr/manifest.jsonl \
  --out $R/grpo_dunya_s100_datikz_hr_test_n9.jsonl $R/grpo_dunya_s100_datikz_hr_val_n9.jsonl
