# RL (GRPO) for the chart reader

Goal: make our chart reader better at the charts it gets wrong (lines with many points, no printed
numbers, x labels like 1000/5000/10000) by letting it practice and rewarding exact readings.

Everything for this experiment is inside this `rl/` folder. It reuses the repo's own code
(`src/readers/prompts.py`, `src/tables.py`, `src/ensemble.py`, `src/train_lora.py`, `src/merge_lora.py`).

## The idea in 5 lines
1. The model reads a chart 8 times (a bit differently each time, because we add randomness).
2. We know the true table, so we can score each reading exactly (`reward.py`).
3. Readings better than the group average are made more likely, worse ones less likely (GRPO).
4. Only a small LoRA add-on is trained. The big model stays as it is.
5. At the end we merge the add-on and measure on the 200 real test charts.

## What we need
- A GPU like the RTX 4090 (24 GB) that supports bf16. (A free Colab T4 does not.)
- The repo (this folder inside it) and the Python environment of the repo, plus `pip install -r rl/requirements.txt`.
- **The starting model**: the final merged model, extracted from the Docker image:
  ```
  docker pull --platform linux/amd64 bill1bch/chart-auditor-model:v1
  docker create --name tmp bill1bch/chart-auditor-model:v1
  docker cp tmp:/model ./chart-auditor-model
  ```
- **The hard charts** (made with `hard_charts/make_charts.py`), in this layout:
  ```
  data/hard/hard_train/manifest.jsonl
  data/hard/hard_train/images/*.png
  data/hard/hard_train/tables/*.csv
  ```

## Run everything (one command)
```
bash rl/run_all.sh ./chart-auditor-model data/hard/hard_train/manifest.jsonl
```
Or one step at a time:

| step | command | what it does |
|---|---|---|---|
| 0 | `python rl/test_reward.py` and `python rl/test_train_cpu.py` | checks the code, no GPU needed |
| 1 | `python rl/filter_charts.py --model ./chart-auditor-model --train data/hard/hard_train/manifest.jsonl` | the model reads each chart 8 times, we keep the charts where the readings differ |
| 2 | `python rl/eval_model.py --model ./chart-auditor-model --label before` | "before" score on the 200 real test charts |
| 3 | `python rl/train_grpo.py ... --max-steps 3 --charts-per-step 1 --group 4 --out rl/out/trial` | 3-step trial: shows the speed and the GPU memory |
| 4 | `python rl/train_grpo.py --model ./chart-auditor-model --train data/hard/hard_train/manifest.jsonl --keep rl/out/keep_ids.json` | the real training, 250 steps |
| 5 | `python src/merge_lora.py --base ./chart-auditor-model --adapter rl/out/adapter_last --out rl/out/merged` then `python rl/eval_model.py --model rl/out/merged --label after` | merge and measure |


## What to look at
- During training, the line `reward ... (last 10: ...)` should slowly go UP. Also `ok-cells` (share of cells within 5%).
  It is noisy, so look at the trend over 50+ steps, not at single steps. File: `rl/out/grpo_log.jsonl`.


## If something goes wrong
| problem | fix |
|---|---|
| `CUDA out of memory` while learning | add `--micro-batch 1`; still too big: `--group 6` |
| `CUDA out of memory` while reading | add `--max-new-tokens 768` |
| the reward does not go up after 100+ steps | try `--lr 5e-5`; or `--temperature 1.0` (more different readings) |
| the reward goes up but the test score does not | the hard charts are too different from real charts: also pass real DaTikZ train charts: `--train data/hard/hard_train/manifest.jsonl <datikz manifest>` (and run filter_charts.py with both) |
| filter keeps fewer than 300 charts | make more charts (`--n 6000`, other `--seed`) |
| stopped in the middle | start again with `--init-adapter rl/out/adapter_last` (use `--out rl/out/run2`) |

## Files
| file | what it is |
|---|---|
| `reward.py` | the score of one reading (0 to 1): cell credit, x labels, right shape. Names are ignored |
| `test_reward.py` | tests for the reward (including: same answer as the repo's fair scorer) |
| `filter_charts.py` | step 1: keeps only charts the model can learn from |
| `train_grpo.py` | step 4: the GRPO training |
| `test_train_cpu.py` | runs the training loop on a tiny random model (no GPU) to catch bugs early |
| `eval_model.py` | step 2 and 5: scores a model on the 200 real test charts, plus the stored scores of earlier models |
| `run_all.sh` | all steps in order |

