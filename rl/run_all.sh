#!/usr/bin/env bash
# Runs the whole RL experiment, one step after the other. Run it from the repo root:
#
#     bash rl/run_all.sh ./chart-auditor-model data/hard/hard_train/manifest.jsonl
#
# argument 1 = folder of the starting model (the final merged model, extracted from the Docker image)
# argument 2 = manifest.jsonl of the generated hard charts
#
# "set -e" = stop at the first error, "set -x" = print every command before it runs
set -ex

# the model folder and the manifest file we were given
MODEL="$1"
MANIFEST="$2"

# 0. quick checks (no GPU needed): the reward is correct and the training loop runs
python rl/test_reward.py
python rl/test_train_cpu.py

# 1. let the starting model read every chart 8 times; keep only the charts where the readings differ
python rl/filter_charts.py --model "$MODEL" --train "$MANIFEST"

# 2. the "before" number on the 200 real test charts (same scoring code as the "after" number)
python rl/eval_model.py --model "$MODEL" --label before

# 3. a 3-step trial of the training. If this runs without an error, the full run will too
python rl/train_grpo.py --model "$MODEL" --train "$MANIFEST" --keep rl/out/keep_ids.json \
    --out rl/out/trial --max-steps 3 --charts-per-step 1 --group 4

# 4. the real training (about 250 steps). Adapters are saved every 25 steps in rl/out/
python rl/train_grpo.py --model "$MODEL" --train "$MANIFEST" --keep rl/out/keep_ids.json

# 5. merge the new LoRA into the model (the same script as the repo's SFT), then measure it
python src/merge_lora.py --base "$MODEL" --adapter rl/out/adapter_last --out rl/out/merged
python rl/eval_model.py --model rl/out/merged --label after
