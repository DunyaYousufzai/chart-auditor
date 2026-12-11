# Q&A preparation

Likely questions, short answers with the numbers, and where the evidence is. Answer in this order: the
claim, the number, the file.

## Problem and novelty

**Why not just use ChatGPT / Claude?**
We measured it. Claude Opus 5.5 reads 83.5 % of cells vs. 67.9 % for our model (same 200 charts, one
reading). But it is a paid API (about $0.012 per chart: ~1,790 input + 235 output tokens), it cannot be used on
confidential submissions under review, and it still makes the same structural mistake we do (6.1 % of cells on
the wrong series; 65 % of its false alarms). Our model runs locally in 5 GB. → `OPEN_MODELS.md`,
`frontier_eval/results/`, `READING_ERRORS.md`.

**Is this a real problem, or one you invented?**
We checked real errors: in PRISMM-Bench (384 reviewer-flagged inconsistencies) 13.3 % require reading a chart;
in SPOT (91 errata/retractions) 3.3 %. The exact case "a cell differs from the table" is only ~1 %, so we widened
the goal to checking charts against tables **and** text claims. → `PROBLEM_VALIDATION.md`.

**What is new compared with fine-tuning a Hugging Face model?**
(1) The problem validation on real errors. (2) A benchmark whose ground truth is exact because it comes from the
LaTeX source, with error kinds from real errata and text claims. (3) Paper-style training charts generated from
the papers' own LaTeX. (4) A diagnosis: oracle (96 % of errors are reading), error anatomy across 8 readers
including Claude, abstention. The LoRA is one of several pieces.

**Why not ask the model directly whether chart and table agree?**
We tried ("direct judge"): F1 0.19–0.28 on synthetic and ChartQA; the model almost always says "match". Keeping
reading (model) and checking (code) separate also explains *which* cell is wrong. → `PILOT.md`.

## Data

**Where does the ground truth come from?**
DaTikZ-v3 has the TikZ code of ~145k figures. For pgfplots charts whose numbers are written in the code, the
code *is* the data: we extract the table from it, no human reading. → `src/arxiv_pgf.py`, `src/datikz_pgf.py`.

**How big is it? Is there leakage?**
987 test, 389 val (arXiv papers), 1,029 train. Split by paper: no test or val paper appears in training
(`arxiv_pgf.py pairs --exclude`). Benchmark v2: 22,852 checks on the test charts.

**Why are the errors synthetic?**
There is no dataset of real chart–table errors with ground truth. We take the *kinds* of error from real errata
(rank flip, stale table, duplicated series, false sentences) and generate them on real charts, where we know
the true values. Limitation acknowledged.

**Why 1260 px? Why re-render?**
DaTikZ ships 420×420 images stretched to a square. Re-compiling from the code at 1260 px gives +9.3 points of
reading with no training — the largest single step.

## Method

**What exactly is adapted?**
LoRA rank 16, α 32, on all linear layers of the language model (33M parameters, 0.74 %); vision encoder frozen.
Stage 1: 2,000 synthetic + 8,000 ChartQA charts. Stage 2: paper charts ×3 + 1,100 synthetic + 1,100 ChartQA, at
up to 1280 px. ~2 h each on an RTX 4090. Best checkpoint by validation loss on papers.

**What are the inference-time improvements?**
Re-rendering at 1260 px (+9.3 points), 9 readings with the median (+2.1 points over 1), FP8 weights (same
scores, 8.5 → 5.0 GB), NF4 4-bit (2.6 GB, −3.4 points), abstention on doubtful checks (table false alarms
40 % → 30 % with 20 % set aside).

**How does the checker work? (be ready to walk through `compare()` in `src/checker.py`)**
Orient the reading (tables come sideways), align labels (identical first, then normalised only when unambiguous,
then fuzzy; numbers only match the same number), find the unit factor (1, 10^±3, 10^±6, 100, 0.01), then
gap = |read − s·table| / max(|s·table|, 5 % of the largest value); flag if gap > τ. τ is picked on validation.
Mismatch if any cell is flagged; "not sure" if under half of the table was found.

**Why the 5 % floor in the gap?**
So a small value on a large axis (0.2 on a 0–30 axis) does not give a huge relative error for a reading that is
1 pixel off.

**How is τ chosen?**
Grid {2, 3, 5, 8, 10, 15 %} on the validation set, maximising F1 × (1 − not-sure rate) for v1, balanced
accuracy for v2. Never on test.

**Why median of 9 readings?**
Self-consistency: sampling at temperature 0.7 and taking the median per cell removes one-off misreadings
(+2.1 points), and the spread is a free doubt signal.

## Evaluation

**Why not just F1?**
F1 rewards flagging everything: flagging every chart already gives 0.667, and DePlot gets F1 0.765 while reading
far worse than us. We report the balanced score (mean of correct items accepted and errors caught per kind) and
the false alarms separately.

**How many datasets / variants?**
Datasets: DaTikZ papers (v1 and v2), ChartQA web charts, synthetic seen and unseen styles, the 200-chart frontier
subset, PRISMM-Bench and SPOT for problem validation. Readers: 8 (our model, Qwen3-VL 2B/4B/8B, DePlot, UniChart,
ChartGemma, Claude Opus 5.5) plus FP8 / NF4 / N = 1 variants and the learning curve.

**Did adapting to papers hurt web charts?**
No: ChartQA reading 97.6 % after stage 2 (base model 87.4 %).

**Is the difference between models significant?**
We did not run significance tests. The large gaps (69 vs. 60 vs. 52 % on 13,831 cells) are far beyond noise;
small ones (F1 0.777 vs. 0.793) we call small.

## Analysis

**What is the oracle?**
Replace the model's reading with the true data from the LaTeX: F1 0.958 and no false alarm. In 312 of 324 charts
our model gets wrong, the oracle is right → 96 % of errors are reading errors. With noise: F1 > 0.9 needs
~1 % error per cell. → `ORACLE.md`.

**So why is the reader not good enough?**
Not the checker (oracle). Not mainly size (our 4B beats the 8B). Resolution and adaptation helped. What remains:
structure (wrong series / shifted x: 36 % of false alarms), precision (33 %), and points not written (18.5 % of
cells). Structural errors are systematic: all 9 readings agree on the wrong answer. → `READING_ERRORS.md`,
`ABSTAIN.md`.

**Would more data help?**
Little. Stage 2 with 0 / 25 / 50 / 75 / 100 % of the 1,029 paper charts: the first 257 give +6.4 points of reading, the next 772 only +1.8; adding 1,954 generated line charts gives +1.1 (+2.4 on line charts). Imprecise values (~4 %) and missing rows (~14 %) do not shrink with more data. → `GAINS.md`.

**What would you do next?**
Read the legend and x ticks first, then each series anchored to them (structure); calibrate the axis from its
ticks or zoom (precision); ask for the exact x of the paper's table (coverage); extract claims from real text and
test on the PRISMM-Bench cases.

## Practical

**What hardware?** One RTX 4090 (24 GB) on the UBELIX cluster; 0.6 s per chart for 9 readings with vLLM.

**Can someone reproduce it?** Yes: the README has one command per result; all readings are stored, so every
number can be recomputed on a laptop from `frontier_eval/`.
