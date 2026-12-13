#!/bin/bash
# score the step-100 readings with the report scripts (evaluator v2): benchmark v2, v1, reading errors
#SBATCH --job-name=rl-test-score
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
D=data/datikz_pgf; R=outputs/readings; O=rl/results/grpo_run1/test; mkdir -p $O
for p in grpo_dunya_s100_fp8 grpo_dunya_s100; do
  T=$R/${p}_datikz_hr_test_n9.jsonl; V=$R/${p}_datikz_hr_val_n9.jsonl
  cpu_py src/evaluate_v2.py --manifest $D/test_v2/manifest.jsonl --readings $T --val-manifest $D/val_v2/manifest.jsonl --val-readings $V --out $O/v2_$p.json
  cpu_py src/evaluate.py --manifest $D/test_hr/manifest.jsonl --readings $T --val-manifest $D/val_hr/manifest.jsonl --val-readings $V --out $O/v1_$p.json
  cpu_py src/reading_errors.py --manifest $D/test_hr/manifest.jsonl --readings $T --out $O/errors_$p.json
  cpu_py src/reading_errors.py --manifest $D/test_hr/manifest.jsonl --readings $T --n-use 1 --out $O/errors_${p}_n1.json
done
