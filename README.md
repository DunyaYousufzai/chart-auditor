# Chart Auditor: reading scientific charts and checking them against the paper

A small, local, open model that **reads the numbers in bar and line charts from scientific papers and
checks them against the rest of the paper**: a table with the same data, or a sentence in the text
("A is above B for every x", "accuracy peaks at x = 10").

Course project, Generative AI, University of Neuchâtel, autumn 2026. Team: Dunya, Adriana, Bill.

**Report:** [`report/report_v2.pdf`](report/report_v2.pdf) (version 2, December 2026; what changed from
[version 1](report/report.pdf) is marked in [`report/report_v2_diff.pdf`](report/report_v2_diff.pdf)) ·
**Slides:** [`report/slides.pdf`](report/slides.pdf) (version 1 numbers)

## What is in this project

1. **Is the problem real?** We labelled the real errors of PRISMM-Bench (384 inconsistencies flagged by
   reviewers) and SPOT (91 errata and retractions): 13 % of the reviewer-flagged inconsistencies need
   reading a chart; an exact chart-vs-table cell mismatch is only ~1 %, most are text claims that the chart
   contradicts. So we check both tables and text claims.
   [`docs/results/PROBLEM_VALIDATION.md`](docs/results/PROBLEM_VALIDATION.md)
2. **A benchmark with exact ground truth:** 2,405 real pgfplots charts from DaTikZ whose numbers are
   written in the LaTeX source (test and validation: arXiv papers; training also TeX.StackExchange),
   re-rendered at 1260 px, split by paper. Benchmark v2 adds error kinds seen
   in real errata (rank flips, stale tables, duplicated series) and true/false text claims:
   22,852 checks on the 987 test charts.
3. **The model:** Qwen3-VL-4B with a two-stage LoRA (web charts, then paper charts at high resolution),
   9 readings per chart combined by the median, a rule-based checker (label alignment, unit scale,
   tolerance picked on validation), FP8 / 4-bit quantization, and abstention on the most doubtful checks.
4. **Diagnosis:** an oracle shows that 96 % of the system's errors come from reading, not from the checker;
   an error anatomy shows *how* readers fail (structure, precision, coverage), for all models including
   Claude Opus 5.5.

## Main results

All on the DaTikZ test set (real arXiv charts), scored with **evaluator v2** (see below). "Cells ±5 %" = share
of the chart's true values read within 5 %, averaged over charts. "Balanced" = mean of (share of correct items
accepted) and (mean share of each error kind caught). "Not accepted" = correct tables flagged or answered
"not sure".

### Readers (987 test charts; Claude on the 200-chart subset in `frontier_eval/`)

| Reader | Size / where | Cells ±5 % | v2 table: balanced | v2 claims: balanced |
|---|---|---|---|---|
| Oracle (true data) | — | 100 % | 0.984 | 1.000 |
| Claude Opus 5.5 (API, 1 reading, 200 charts) | API, ≈ $0.012 / chart | 91.7 % | 0.849 | 0.937 |
| **Qwen3-VL-4B + our LoRA (9 readings, bf16)** | 4B, local, 8.5 GB (5 GB in FP8: 70.4 %) | **69.9 %** | **0.698** | **0.803** |
| Qwen3-VL-8B (FP8) | 8B, local | 62.3 % | 0.627 | 0.739 |
| Qwen3-VL-4B | 4B, local | 54.6 % | 0.575 | 0.685 |
| DePlot | 0.3B | 45.7 % | 0.529 | 0.506 |
| Qwen3-VL-2B | 2B | 44.9 % | 0.504 | 0.609 |
| ChartGemma | 3B | 36.4 % | 0.406 | 0.395 |
| UniChart | 0.3B | 27.1 % | 0.345 | 0.307 |

On the same 200 charts with one reading each, our model reads 69.4 % of cells (Claude 91.7 %).

### Gains step by step

Same 987 test charts and scripts for every step ([`GAINS.md`](docs/results/GAINS.md)):

| Step | Kind | Cells ±5 % | v2 table balanced | Tables not accepted | v2 claims balanced | Weights |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B, DaTikZ images (420 px) | baseline | 46.1 % | 0.510 | 76 % | 0.637 | 8.5 GB |
| + LoRA stage 1 (synthetic + web charts) | adaptation | 54.6 % | 0.552 | 66 % | 0.649 | 8.5 GB |
| + LoRA stage 2 (paper charts) | adaptation | 59.9 % | 0.625 | 63 % | 0.748 | 8.5 GB |
| + re-render charts at 1260 px | inference | 69.5 % | 0.683 | 51 % | 0.804 | 8.5 GB |
| + stage 2 retrained at 1260 px (**our model**) | adaptation | 69.9 % | **0.698** | **48 %** | 0.803 | 8.5 GB |
| + FP8 weights | inference | **70.4 %** | 0.697 | 49 % | **0.808** | **5.0 GB** |
| + abstain when the 9 readings disagree (threshold from validation) | inference | — | 0.729* | 40 %* | 0.857† | 5.0 GB |

\* tables: the checks whose doubt is above the validation threshold (18.7 % of the test checks) answer "not
sure"; scores on the checks still answered. † claims: the 20 % with the most disagreeing verdicts set aside
([`ABSTAIN.md`](docs/results/ABSTAIN.md)).

Where the gain comes from: re-rendering the images at 1260 px lifts the *base* model from 46.1 % to 54.6 %
(+8.5, no training); adaptation then adds +15.8 at the same resolution (54.6 → 70.4 %). On ChartQA web charts
the final model still reads 97.8 % of cells (97.6 % in FP8; base model 87.4 %): no forgetting.

### Learning curve

More training data helps little: stage 2 with 0 / 25 / 50 / 75 / 100 % of the 1,029 paper charts reads
64.5 / 68.3 / 66.0 / 68.3 / 69.9 % of cells; adding 1,954 generated line charts gives 70.3 % (+1.1 points on
line charts). Imprecise values and missing rows do not shrink ([`GAINS.md`](docs/results/GAINS.md#learning-curve-would-more-data-help)).

### Evaluator v2 (December 2026)

Version 1 of the evaluator scored some correct readings as wrong: a numeric x had to be exactly the same
number (0.499 ≠ 0.5), true labels written in LaTeX (`\(\displaystyle 4\)`) never matched, and true tables
without series names (`series_1`, `series_2`) were paired with the reader's series only by order, and only
when both had the same number of series. Evaluator v2 (`src/checker.py`, `src/metrics.py`,
`src/reading_errors.py`):

- strips LaTeX from numeric labels and pairs a numeric x with the nearest x of the table when it is within
  2 % of the x range and closer than half the gap to the next x (checker and reading scores);
- for **reading scores only**, pairs the series left without a matching name with the true series whose
  values are closest. Verdicts never do this, so a swapped or duplicated series is still caught.

Every result was scored again from the stored readings with `python src/rescore_all.py <result JSONs>`
(no model was run again); `git log` shows the old and new JSONs. Effect: open models +0.3 to +4.5 points
of cells, Claude +8.2 (83.5 → 91.7 %); balanced verdict scores move by at most 0.04. Full before/after table
in the report (Table 2 of version 2).

### Web demo

`docker compose up --build` starts the model (vLLM, FP8), the FastAPI server and the React page. It checks
**a chart against a CSV table**: 9 readings, cell-wise median, the checker at 5 %, and "not sure" when the
readings disagree too much (threshold `ABSTAIN_DOUBT` = 0.2157, set on validation: on the test charts it sets
aside 18.7 % of the table checks and lowers false alarms from 41.9 % to 32.6 %). Text claims are evaluated
only on the benchmark; the demo does not take sentences.

## Repository layout

| Path | What |
|---|---|
| `src/` | all code (data, readers, training, checker, evaluation, analyses, figures) |
| `src/readers/` | chart readers: Qwen3-VL (vLLM / transformers), DePlot, UniChart, ChartGemma, Claude / GPT / Gemini APIs |
| `tests/` | unit tests of the plain-Python parts (`python -m pytest tests`) |
| `frontier_eval/` | **self-contained evaluation package**: 200 test + 100 val charts with images, tables, v1/v2 checks, and all readings (ours and Claude's). Reproduces every number without a GPU |
| `docs/results/` | one document per experiment, with the result JSONs next to it |
| `docs/figures/` | figures (PNG + PDF) |
| `report/` | LaTeX report and slides |
| `slurm/` | job scripts for the UBELIX cluster |
| `backend/`, `frontend/`, `docker/` | demo web app (FastAPI + React) with our model in Docker: `docker compose up --build` ([`docker/README.md`](docker/README.md)) |

## Setup

CPU only (evaluation, analyses, figures, tests):

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

GPU (reading with Qwen3-VL, LoRA training): `pip install -r requirements-gpu.txt` on a machine with a
24 GB GPU (we used an RTX 4090 on UBELIX, see [`slurm/README.md`](slurm/README.md)). API readers:
`pip install anthropic openai google-genai` and the key in `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` /
`GEMINI_API_KEY`.

Run every command from the repository root; the scripts import from `src/`, so either
`cd src` or set `PYTHONPATH=src`.

## Reproduce

### A. Without a GPU, in minutes (the 200-chart package)

All readings are stored in `frontier_eval/readings/`, so the scores, the error anatomy and the
comparison with Claude can be recomputed on a laptop:

```bash
export PYTHONPATH=src F=frontier_eval/data R=frontier_eval/readings
```

```bash
python src/evaluate.py --manifest $F/test_hr/manifest.jsonl --readings $R/qwen4b_lora_ours_test.jsonl --val-manifest $F/val_hr/manifest.jsonl --val-readings $R/qwen4b_lora_ours_val.jsonl
```

```bash
python src/evaluate_v2.py --manifest $F/test_v2/manifest.jsonl --readings $R/claude-opus-5-5_test.jsonl --val-manifest $F/val_v2/manifest.jsonl --val-readings $R/claude-opus-5-5_val.jsonl
```

```bash
python src/reading_errors.py --manifest $F/test_hr/manifest.jsonl --readings $R/claude-opus-5-5_test.jsonl
```

```bash
python src/abstain.py --manifest $F/test_v2/manifest.jsonl --readings $R/qwen4b_lora_ours_test.jsonl --val-manifest $F/val_v2/manifest.jsonl --val-readings $R/qwen4b_lora_ours_val.jsonl
```

```bash
python src/oracle.py --manifest $F/test_hr/manifest.jsonl --val-manifest $F/val_hr/manifest.jsonl --readings $R/qwen4b_lora_ours_test.jsonl --val-readings $R/qwen4b_lora_ours_val.jsonl
```

Replace the readings file to score another model (`qwen4b_base`, `qwen8b_base_fp8`, `claude-opus-5-5`);
`--n-use 1` uses a single reading. Running a frontier model yourself: [`frontier_eval/README.md`](frontier_eval/README.md).

### B. Full pipeline (GPU)

**1. Data.** Synthetic charts, ChartQA pairs and the DaTikZ paper charts (download DaTikZ-v3 parquet files
from Hugging Face `nllg/datikz-v3` into `data/datikz_raw/`):

```bash
python src/generate_dataset.py --out data/synthetic_v2
```

```bash
python src/chartqa_pairs.py --split train --limit 8000
```

```bash
python src/datikz_pgf.py --origin arxiv --out data/datikz_pgf/figs
```

```bash
python src/datikz_pgf.py --out data/datikz_pgf/figs_all
```

```bash
python src/arxiv_pgf.py pairs --figs data/datikz_pgf/figs --out data/datikz_pgf --origin arxiv --limit 1000
```

```bash
python src/arxiv_pgf.py pairs --figs data/datikz_pgf/figs --out data/datikz_pgf --origin arxiv --split val --skip 1000 --limit 400
```

```bash
python src/arxiv_pgf.py pairs --figs data/datikz_pgf/figs_all --out data/datikz_pgf --split train --exclude data/datikz_pgf/test/manifest.jsonl data/datikz_pgf/val/manifest.jsonl
```

Re-render at 1260 px (needs pdflatex, pdfcrop, pdftoppm), then build benchmark v2:

```bash
python src/rerender.py --manifest data/datikz_pgf/test/manifest.jsonl --split-out test_hr --size 1260
```

(same for `val`, and for `train` with `--figs data/datikz_pgf/figs_all`)

```bash
python src/bench_v2.py --manifest data/datikz_pgf/test_hr/manifest.jsonl --out data/datikz_pgf/test_v2 --subset 200 --subset-out data/datikz_pgf/subset200_ids.txt
```

```bash
python src/bench_v2.py --manifest data/datikz_pgf/val_hr/manifest.jsonl --out data/datikz_pgf/val_v2
```

**2. Training** (LoRA r = 16 on the language model, vision encoder frozen; ~2 h each on an RTX 4090).
Stage 1, web and synthetic charts:

```bash
python src/train_lora.py --train data/synthetic_v2/train/manifest.jsonl data/chartqa_pairs/train/manifest.jsonl --val data/synthetic_v2/val/manifest.jsonl data/chartqa_pairs/val/manifest.jsonl --out outputs/lora/qwen4b_r16 --epochs 2 --batch 2 --grad-accum 8 --limit-val 100 --eval-every 200
```

```bash
python src/merge_lora.py --base Qwen/Qwen3-VL-4B-Instruct --adapter outputs/lora/qwen4b_r16/adapter --out outputs/lora/qwen4b_r16/merged
```

Stage 2, paper charts at high resolution (the DaTikZ manifest three times, so paper charts weigh more):

```bash
D=data/datikz_pgf/train_hr/manifest.jsonl; python src/train_lora.py --model outputs/lora/qwen4b_r16/merged --train $D $D $D data/synthetic_v2/train/manifest.jsonl data/chartqa_pairs/train/manifest.jsonl --val data/datikz_pgf/val_hr/manifest.jsonl data/synthetic_v2/val/manifest.jsonl data/chartqa_pairs/val/manifest.jsonl --out outputs/lora/qwen4b_r16_real_hr --limit-train 1100 --epochs 2 --batch 1 --grad-accum 16 --max-side 1280 --eval-every 100
```

```bash
python src/merge_lora.py --base outputs/lora/qwen4b_r16/merged --adapter outputs/lora/qwen4b_r16_real_hr/adapter --out outputs/lora/qwen4b_r16_real_hr/merged
```

On UBELIX the same runs go through `slurm/train_lora.sbatch` (see its header).

Learning curve (`GAINS.md`): the same stage-2 run with a nested subset of the paper charts (the first 25 / 50 /
75 % of the manifest shuffled with seed 0), or with 1,954 generated line charts added once:

```bash
python -c "import random,sys; L=open('data/datikz_pgf/train_hr/manifest.jsonl').read().splitlines(); random.Random(0).shuffle(L); [open(f'data/datikz_pgf/train_hr/manifest_{p}.jsonl','w').write(chr(10).join(L[:round(len(L)*p/100)])+chr(10)) for p in (25,50,75)]"
```

```bash
python src/augment_lines.py --manifest data/datikz_pgf/train/manifest.jsonl --figs data/datikz_pgf/figs_all --out-figs data/datikz_pgf/figs_aug --out data/datikz_pgf/train_aug --k 4
```

```bash
python src/rerender.py --manifest data/datikz_pgf/train_aug/manifest.jsonl --figs data/datikz_pgf/figs_aug --split-out train_aug_hr --size 1260
```

In the stage-2 command, replace `$D $D $D` by `$S $S $S` with `S=data/datikz_pgf/train_hr/manifest_25.jsonl`
(or `_50`, `_75`), or append `data/datikz_pgf/train_aug_hr/manifest.jsonl` once for the augmented run. Each model
is then read and scored as in steps 3 and 4; `python src/plot_learning_curve.py` draws the figure from
`docs/results/lc_json/`.

**3. Reading** (9 readings per chart, temperature 0.7; add `--quantization fp8` for FP8):

```bash
python src/run_reader.py --reader qwen --model outputs/lora/qwen4b_r16_real_hr/merged --manifest data/datikz_pgf/test_hr/manifest.jsonl data/datikz_pgf/val_hr/manifest.jsonl --out outputs/readings/ours_test_n9.jsonl outputs/readings/ours_val_n9.jsonl --n 9 --temperature 0.7
```

Other readers: `--reader deplot | unichart | chartgemma | qwen-hf --quantization bnb4 | claude | openai | gemini`.

**4. Evaluation and analyses:** the commands of section A with `data/datikz_pgf/...` manifests and
`outputs/readings/...` files. Figures: `python src/plot_reading_errors.py`, `python src/plot_abstain.py`.

## Documents

| Experiment | Document |
|---|---|
| Is the problem real? (PRISMM-Bench, SPOT) | [`PROBLEM_VALIDATION.md`](docs/results/PROBLEM_VALIDATION.md) |
| Real paper charts, high resolution, LoRA stages, quantization | [`REAL_PAPERS.md`](docs/results/REAL_PAPERS.md), [`LORA.md`](docs/results/LORA.md) |
| Oracle: reading vs. checker | [`ORACLE.md`](docs/results/ORACLE.md) |
| Open models and Claude | [`OPEN_MODELS.md`](docs/results/OPEN_MODELS.md), [`frontier_eval/`](frontier_eval/) |
| Why reading fails | [`READING_ERRORS.md`](docs/results/READING_ERRORS.md) |
| Abstention | [`ABSTAIN.md`](docs/results/ABSTAIN.md) |
| Gains step by step, learning curve | [`GAINS.md`](docs/results/GAINS.md) |

## Data and licences

DaTikZ-v3 (Belouadi et al.), ChartQA (Masry et al.), PRISMM-Bench and SPOT (CC-BY 4.0) are used as
published; only derived manifests, small tables and the 300 evaluation charts in `frontier_eval/` are
stored here. Models: Qwen3-VL (Apache-2.0), DePlot (Apache-2.0), UniChart (GPL-3.0), ChartGemma (MIT).
