#!/bin/bash
# step 2: GRPO, 250 steps, adapters every 25 steps. Real charts are repeated so they are ~1/3 of the kept charts
#SBATCH --job-name=grpo-train
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=slurm/logs/%x-%j.out
set -euo pipefail
source slurm/grpo_common.sh
K=$(python3 - "$OUT/keep_ids.json" <<"PY"
import json, sys
keep = json.load(open(sys.argv[1]))
real = sum(i.startswith("arxiv_") for i in keep); synth = len(keep) - real
k = max(1, round(synth / (2 * real))) if real else 1   # real x k ~ half of synth -> ~1/3 of the mix
print(k)
print(f"kept: {synth} synthetic, {real} real; real repeated x{k}", file=sys.stderr)
PY
)
REALS=$(for i in $(seq "$K"); do printf "%s " "$REAL"; done)
gpu_py rl/train_grpo.py --model "$MODEL" --train "$SYNTH" $REALS --keep "$OUT/keep_ids.json" --out "$OUT/train"
