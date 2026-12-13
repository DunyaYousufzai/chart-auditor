# Prompt engineering

**Question:** can we get better tables out of the SAME model just by changing the text we send with the chart?
No training, no new weights, no cost for Claude. We only use our own models here.

## What is in this folder

| File | What it does |
|---|---|
| `prompts.py` | All prompt ideas in one place. Run `python prompt_engineering/prompts.py` to read them. |
| `run_prompts.py` | Runs a model with the prompts on the 200 test charts and saves what the model wrote. |
| `backends.py` | The engines (vLLM = fast, transformers = slow, fake = for testing the code). |
| `fair_scorer.py` | Scores a reading against the true table by NUMBERS (names and row order do not matter). |
| `score_prompts.py` | Reads all saved results and makes one comparison table. |
| `results/` | Everything the runs save. Nothing is lost when you stop and restart. |

## Running on a Mac (Apple GPU, M-series, 16 GB)

Our model is about 8.5 GB, so it only fits in 16 GB of memory if you close other apps (browser tabs, Docker Desktop).
Use the `hf` engine with `--device mps`. (`vllm` does not work on a Mac.)

```
pip install torch transformers accelerate pillow numpy
export PYTORCH_ENABLE_MPS_FALLBACK=1        # if the Mac GPU lacks an operation, use the CPU for that one instead of crashing

# A. smoke test: 3 charts, one prompt. Look at the time and at the file in results/ours_mac/
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours_mac --backend hf --device mps \
       --prompts baseline --split val --limit 3 --max-new-tokens 600

# B. if A worked: a small comparison on 20 validation charts (the multi-step prompts take 2-3 times longer)
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours_mac --backend hf --device mps \
       --prompts baseline labels_exact notes_labels self_check --split val --limit 20 --max-new-tokens 600
python prompt_engineering/score_prompts.py --split val
```
Notes for the Mac:
- With 20 charts the result is only a first look. The 95% ranges in the table will be wide.
- If it says "out of memory", close other apps, or lower `--max-new-tokens`.
- Speed on a Mac was not measured. Time the first smoke test, then decide how many charts you can afford.

## The prompt ideas (so far)

| Name | Idea |
|---|---|
| `baseline` | The exact prompt our model was trained with. Always the reference. |
| `careful_role` | Baseline + "you are a careful tool, never guess". |
| `labels_exact` | Baseline + "copy x labels digit by digit, one row per label". Targets the wrong x labels. |
| `notes_then_table` | Step 1: write notes about axes, ticks, legend. Step 2: extract the table. |
| `notes_labels` | `notes_then_table` + the label rules. |
| `ticks_fraction` | Read each point as "between tick A and B, this far". Targets axis calibration errors. |
| `self_check` | Write the table, then check it against the chart and fix it. |

## How to use it (one step at a time)

**Step 0. Test that the code works (no GPU, 1 minute).** Run from the repo root:
```
python prompt_engineering/run_prompts.py --model none --label fake --backend fake --prompts baseline self_check --limit 20
python prompt_engineering/score_prompts.py
rm -r prompt_engineering/results/fake      # delete the test results afterwards
```
The `fake` model just replays stored Claude readings. It proves the pipeline runs. Its numbers mean nothing.

**Step 1. Run the BASE model (not fine-tuned), all prompts, on the validation charts (100).**
Use the validation split to choose prompts. Use the test split only at the end.
```
python prompt_engineering/run_prompts.py --model Qwen/Qwen3-VL-4B-Instruct --label base4b \
       --prompts all --split val --backend vllm
python prompt_engineering/score_prompts.py --split val
```
If you have no vLLM, use `--backend hf` (slower, and try `--limit 5` first).

**Step 2. Run OUR model with the same prompts.** `./chart-auditor-model` is the folder from Docker.
```
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours \
       --prompts all --split val --backend vllm
python prompt_engineering/score_prompts.py --split val
```
Warning: our model was trained with `baseline` only, so other prompts may make it worse. That is also an interesting result.

**Step 3. Run the best prompts on the TEST charts (200), with 9 readings like the repo does.**
```
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours \
       --prompts baseline notes_labels --split test --backend vllm --n 9 --temperature 0.7
python prompt_engineering/score_prompts.py --split test
```


## Running on a Mac (Apple chip, 16 GB) with OUR model only

Tested here: the scoring and the code logic. NOT tested here (no Mac, no weights): the model really running on the Mac GPU.
So the first run is a test run. Follow the steps in order.

1. Get the model folder out of Docker (once, needs about 25 GB free disk):
```
docker pull --platform linux/amd64 bill1bch/chart-auditor-model:v1
docker create --name tmp bill1bch/chart-auditor-model:v1
docker cp tmp:/model ./chart-auditor-model
docker rm tmp
```
2. Install Python packages (in a new terminal, inside the repo folder):
```
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision transformers accelerate pillow numpy
```
3. Close big apps (browser, Docker Desktop). The model needs about 8.5 GB and macOS shares the same 16 GB.
4. Test run, 3 charts, one prompt. Look at the time and at the result file:
```
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours \
       --backend hf --prompts baseline --split val --limit 3 --batch 1
```
It must print `device=mps` and `weights=8.x GiB`. Open `prompt_engineering/results/ours/baseline__val.jsonl`: the text should look like a table.
5. If that works, run the real thing on the 100 validation charts. You can stop it with Ctrl+C at any time and start the same command again: finished charts are skipped.
```
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours \
       --backend hf --prompts baseline labels_exact notes_labels self_check --split val --batch 5
python prompt_engineering/score_prompts.py --split val --no-refs
```
Use `--no-refs` if you do not want the stored rows of Claude and base Qwen in the table. The `ref/ours_stored(9)` row is useful: it is our model with 9 readings from the repo.

If it crashes with "out of memory": close more apps, and run with `--prompts baseline` only. If it says an operation is not supported on MPS, tell me the full error message.
Speed is unknown until you try it. Multi-step prompts (notes_labels, self_check, ticks_fraction) take 2 to 3 times longer than one-step prompts.
Use `--n 1` (the default): one greedy reading per chart. That is the cleanest way to compare prompts.

## How to read the result

`score_prompts.py` prints two tables and saves them in `results/summary_<split>.md` and `.csv`.
- `ok %` = how many true cells the model got within 5%. Higher is better.
- `vs baseline` = change in points with a 95% range, for example `+3.1 [+0.9, +5.2]`.
  If the range contains 0 (like `[-1.0, +4.0]`), we cannot say the prompt really helps. With 200 charts this happens often.
- `row missing`, `value wrong`, `x labels wrong` show WHAT changed, not only how much.
- The second table shows the groups where we are weak (lines, 11+ points, no printed numbers).
- Rows starting with `ref/` are the readings that are already stored in the repo (ours, Claude, base Qwen), for comparison.

## Add your own prompt

Open `prompts.py`, copy one entry in `VARIANTS`, give it a new `name` and new text in `steps`. Then run it with `--prompts your_name`.
A variant with several `steps` works like a chat: the model answers step 1 (we keep that answer), then we send step 2, and so on.
Only the answer to the LAST step is scored. The earlier answers are saved in the `notes` field so you can read them.

## Things to know

- The scorer here is NOT the repo's `evaluate.py` scorer. The repo scorer matches rows and series by name and unfairly gives 0 when a model writes the legend name instead of `series_1`. Numbers from the two scorers are not comparable.
- `--n 1` with temperature 0 is the cleanest way to compare prompts (no randomness). Use `--n 9 --temperature 0.7` only for the final numbers.
- Pick the prompts on `val`, report them on `test`. Otherwise we choose the best prompt on the same charts we report.
- Not tested here (no GPU): the `vllm` and `hf` engines with several chat steps. Run `--limit 3` first and open the result file.
