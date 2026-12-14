# GRPO run 1 (UBELIX, 13 Dec)

The training from `rl/README.md`, run on UBELIX with the scripts `slurm/grpo_*.sbatch`.
The rl code is the one on main, unchanged.

## Setup

| | |
|---|---|
| start model | our two-stage LoRA model, merged (`qwen4b_r16_real_hr`) |
| charts | hard synthetic charts + hard real arXiv charts (`rl_hard`) |
| filter (`grpo_filter.sbatch`) | 8 readings per chart, keep the charts whose readings differ: 1708 synthetic, 343 real kept (`keep_ids.json`) |
| mix | real charts repeated x2, so they are about 1/3 of the charts |
| training (`grpo_train.sbatch`) | 250 steps, 4 charts x 8 readings per step, lr 2e-5, LoRA r 16, temperature 0.8 (`grpo_config.json`) |
| time | 6 h 30 min on one GPU, 14.6 GB GPU memory |
| checkpoint choice (`grpo_val.sbatch`) | the 100 val charts (frontier_eval `val_hr`), 9 readings, median, evaluator v2. Test was not touched |

## Reward during training (`grpo_log.jsonl`)

Mean of the last 10 steps: 0.50 at step 10, 0.62 at 50, 0.63 at 100, 0.68 at 150, 0.64 at 200, 0.46 at 225, 0.55 at 250.
It goes up until about step 150 and becomes unstable after step 200.

## Val results (`val_tables.txt`, readings in `readings_*_val.jsonl`)

% of cells read correctly, 100 val charts:

| model | 9 readings, median | 1 reading | lines | no numbers printed | lines, no numbers, 11+ points | value wrong |
|---|---|---|---|---|---|---|
| before RL | 65.4 | 63.0 | 60.7 | 62.9 | 51.8 | 18.3 |
| **step 100** | **71.0** | 67.5 | 67.8 | 69.0 | 61.0 | 15.8 |
| step 150 | 68.5 | 68.1 | 64.6 | 66.0 | 56.7 | 19.3 |
| step 200 | 68.4 | 68.3 | 64.8 | 65.8 | 56.3 | 19.3 |
| step 250 | 67.1 | 65.1 | 63.3 | 64.4 | 57.4 | 23.6 |

- Best checkpoint: **step 100** (+5.6 points with 9 readings). The gain is on lines, charts without printed numbers and charts with many points; bars barely change (80.7 -> 81.8).
- After step 100 one reading still gets a little better until step 200, but the 9 readings become more alike, so the median helps less.
- At step 250 wrong values go up (18.3 -> 23.6 %): train longer is worse.
- Only 100 charts, and step 100 was chosen on them, so +5.6 may be a bit high. The fair number is step 100 on the test charts (below).

## Test: step 100 on the 987 test charts (`test/`)

Same charts, settings and scripts as the report (9 readings, T 0.7, evaluator v2). Scripts:
`slurm/rl_test_read.sbatch` (readings) and `slurm/rl_test_score.sbatch` (scores). "Before" is the current
model of the report (`docs/results/gains_json/v1_s4_hires_training.json`, `v1_s5_fp8.json`, `v2_s4_*`, `v2_s5_*`).

| | before | step 100 | change |
|---|---|---|---|
| cells, 9 readings, FP8 | 70.4 % | **72.0 %** | +1.6 |
| cells, 9 readings, bf16 | 69.9 % | **71.7 %** | +1.7 |
| cells, 1 reading, FP8 | 68.6 % | 70.3 % | +1.7 |
| cells, 1 reading, bf16 | 67.5 % | 70.9 % | +3.4 |
| cells on line charts, FP8 | 64.0 % | 66.4 % | +2.4 |
| v2 tables balanced, FP8 | 0.697 | 0.705 | +0.008 |
| v2 claims balanced, FP8 | 0.808 | 0.825 | +0.017 |
| table false alarms, FP8 | 49.1 % | 47.6 % | -1.5 |

- The gain on test (+1.6) is smaller than on val (+5.6): step 100 was chosen on the val charts. +1.6 is the fair number.
- Everything improves together: cells, tables, claims and false alarms. FP8 and bf16 give almost the same.
- With one reading the gain is larger (+3.4 in bf16): the model reads better at once, and the median of 9 already made up for part of that.
- Cells = `reading.median_of_n.cell_acc` (or `first_reading`) in `test/v1_*.json`; benchmark = `summary` in `test/v2_*.json`;
  error types in `test/errors_*.json`.

The step-100 model is on Docker Hub: `bill1bch/chart-auditor-model:grpo-step100` (same image as `v1`, with this model).

## Where the models are (UBELIX, not in git: 127 MB each)

- adapters: `$PROJ_STORE/grpo_dunya/train/adapter_step{25,...,250}`
- merged models: `$PROJ_STORE/grpo_dunya/merged_step{100,150,200,250}`

`PROJ_STORE=/storage/scratch/users/bc25a054/chart-auditor` (scratch: files are deleted after some weeks).
