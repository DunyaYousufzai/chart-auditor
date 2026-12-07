# Real paper charts (from 11 Nov 2026)

Until here everything was synthetic or ChartQA (Statista/Pew), exactly where the first LoRA was trained and
where DePlot was fine-tuned. Here we test out of distribution: pgfplots charts from arXiv papers.

## Set: DaTikZ-v3 (arXiv)

[DaTikZ-v3](https://huggingface.co/datasets/nllg/datikz-v3) holds the TikZ code of arXiv figures together
with the rendered image. From the code we take the **exact table** (`src/datikz_pgf.py` + `src/arxiv_pgf.py`),
without reading anything by eye:

- only pgfplots bar or line charts, 1–4 series with the same x, 2–15 points;
- excluded: log axes, polar/3D, colorbars, points outside the axis limits, hidden axis labels, legends drawn
  outside the image (`legend to name`);
- 2,252 valid charts; **995 test** (620 lines, 330 vertical bars, 45 horizontal) and **399 val**, no paper in
  both; half match / half mismatch with the same perturbations as before.

**"Named" subset** (836 test / 333 val): single-series charts, or charts whose legend names the series. The
other 159 have several series and no legend: not even a person knows which line is which, so pairing series
is ambiguous.

## Results (test)

| Reader | Set | Cells ±5 % | F1 tuned τ | F1 adaptive | s/chart |
|---|---|---|---|---|---|
| Qwen3-VL-4B base (N=9) | arXiv, all | 44.3 % | 0.745 | 0.740 | 0.36 |
| **Qwen + LoRA** (N=9) | arXiv, all | **52.0 %** | 0.742 | 0.723 | 0.30 |
| DePlot (N=5) | arXiv, all | 40.9 % | 0.740 | 0.742 | 2.81 |
| Qwen3-VL-4B base | arXiv, named | 46.0 % | 0.736 | 0.745 | |
| **Qwen + LoRA** | arXiv, named | **58.8 %** | 0.737 | 0.723 | |
| DePlot | arXiv, named | 45.4 % | 0.744 | 0.742 | |
| *Flag everything as mismatch* | | — | 0.667 | | |
| *Reference: Qwen + LoRA on ChartQA* | | *97.7 %* | *0.94* | *0.95* | |

τ and k tuned on val (τ = 2–5 %). JSONs: `real_json/`.

Cells ±5 % by kind (whole test set, median of N):

| | Lines (620) | V bars (330) | H bars (45) | Numbers written (241) | No numbers (754) |
|---|---|---|---|---|---|
| Qwen base | 39.2 % | 52.4 % | 55.3 % | 58.5 % | 39.7 % |
| Qwen + LoRA | 42.5 % | **69.2 %** | 57.6 % | **69.8 %** | 46.3 % |
| DePlot | 34.3 % | 53.4 % | 38.6 % | 51.9 % | 37.3 % |

## Observations

1. **The domain gap is huge.** The same LoRA that reads 97.7 % of the cells on ChartQA reads 52 % on arXiv.
   Paper charts are dense lines without written numbers, with scientific notation, axis multipliers
   (`·10⁻²`), many series and small legends.
2. **The LoRA is still the best reader** (+8 points over the base, +13 on the named subset, 69 % on bars),
   although it never saw a LaTeX chart. DePlot, almost on par on ChartQA, comes last and is ~9× slower.
3. **Detection barely beats doing nothing.** F1 ≈ 0.74 for all three readers, against 0.667 for flagging
   everything. Recall is high (0.90–0.96; decimal and swap > 0.85); the problem is precision (~0.61): half
   of the matching charts are flagged, because reading unlabelled lines (interpolating pixels) does not reach
   the 2–5 % precision the comparison needs. 2 % changes are found only ~55 % of the time.
4. **Better reading does not translate into better detection here.** The LoRA reads better than DePlot but has
   the same F1: the tuned threshold adapts to each reader's error. A large jump in precision is needed.
5. **The adaptive threshold does not help** (with the LoRA it even drops from 0.742 to 0.723).
6. **Building the benchmark was part of the work.** The first run (`*_v1_*`) gave 41–49 % of cells; looking at
   false alarms we found that many were caused by our reference tables, not by the reader: labels like
   `($3\%, 20\%$)` split at the comma, labels assigned without looking at `xtick`, axes with hidden labels and
   legends outside the image. With the fixed extractor (commit c1b13a3) the LoRA goes from 48.9 % to 52.0 %.

## LoRA stage 2: trained on real LaTeX charts

Starting from the previous (merged) LoRA we train a second r = 16 LoRA on **1,047 pgfplots charts** from
DaTikZ (arXiv + tex.stackexchange) ×3, plus 1,100 synthetic and 1,100 ChartQA charts to avoid forgetting.
**No test or val paper appears in training** (the whole paper is excluded, not only the figure:
`arxiv_pgf.py pairs --exclude`). 668 steps, effective batch 16, lr 1e-4, RTX 4090, 1 h 05 min, 13.9 GB.
Validation loss on papers 0.79 → 0.57; on ChartQA it does not rise (0.02–0.06). Log and config:
`real_json/train_*`.

| Reader | Set | Cells ±5 % | F1 tuned τ | F1 adaptive |
|---|---|---|---|---|
| Qwen + LoRA | arXiv, all | 52.0 % | 0.742 | 0.723 |
| **Qwen + LoRA + papers** | arXiv, all | **60.6 %** | **0.747** | 0.738 |
| Qwen + LoRA | arXiv, named | 58.8 % | 0.737 | 0.723 |
| **Qwen + LoRA + papers** | arXiv, named | **62.9 %** | 0.745 | 0.737 |
| Qwen + LoRA | ChartQA | 97.7 % | 0.94 | 0.95 |
| **Qwen + LoRA + papers** | ChartQA | 97.6 % | 0.941 | 0.951 |

By kind: vertical bars 69 % → **74 %**, lines 43 % → **53 %**, numbers written 70 % → **80 %**.

7. **Training on the papers' style does improve reading** (+8.6 points, +10 on lines) **without forgetting
   ChartQA** (97.6 %, F1 0.95). Reading on papers goes from 44 % (base) to 61 % in two LoRA stages.
8. **But detection does not move** (F1 0.742 → 0.747). Half of the matching charts are still flagged (56 %).
   The reason is structural: a chart is flagged if *any* cell exceeds the tolerance, and a paper chart has
   10–40 cells. With 60 % of the cells within ±5 %, almost every chart has some cell outside even when it
   matches the table.

## Relative rule (negative result) and where false alarms come from

**Idea tested:** flag a cell only if its error stands out against the typical error of that chart
(`rel` × median error), optionally after a robust calibration chart ≈ a·table + b (Theil-Sen) to absorb a
misread axis (`checker.compare(rel=..., calibrate=...)`, tuned on val).

**It does not work.** On papers it lowers F1 for all four readers (LoRA + papers: 0.753 → 0.719); on ChartQA
and synthetic charts it stays the same or slightly worse. It remains as an option, off by default.

**Why:** the assumption was that reading error is even noise. Measured on the matching charts (LoRA +
papers, test):

| | Matching charts | Altered charts |
|---|---|---|
| With some cell > 5 % | 59 % | 91 % |
| Cells outside, when there are some | 5 of 14 | 3 of 11 |
| Typical error (median) | 1.0 % | 1.7 % |
| Largest error (median) | 9.9 % | 59.7 % |

Reading is very precise on most cells, but when it fails on a matching chart it fails on **several cells at
once and by a lot** (58 % of the false alarms have some cell > 30 %). This pattern cannot be told apart from
an altered table by looking at errors alone.

**Bug found on the way (commit 9a8ebe6):** in 20 % of the false alarms the checker paired different numeric
labels: `norm()` removed the dot, so "1.5" equalled "15", and fuzzy matching paired "0.5" with "5". Numeric
labels now only match the same number, never by order. Everything was re-scored (`checker_v3_json/`):
synthetic and ChartQA do not change (±0.01), papers rise a little (LoRA + papers 0.747 → **0.753**).

## Manual review of the false alarms

12 random false alarms of LoRA + papers (image, true table and reading side by side):

| Kind | Cases | Example |
|---|---|---|
| Tolerance too strict: the reader is right within 1–2 px, but the value is small against the axis | 5 | 1.7 vs 1.29 on a 0–60 axis (0.7 % of the axis, 32 % of the value) |
| Real reader error | 6 | small or rotated numbers on bars misread or swapped between series; a small bar read as 0; two invented flat curves; points where lines touch |
| Broken image | 1 | overlapping axis labels |

Over all 246 false alarms, with the worst error as a fraction of the chart's value range (≈ the axis):

| Worst error / range | False alarms | Correct detections |
|---|---|---|
| < 4 % (tolerance problem) | 37 (15 %) | 32 |
| 4–10 % | 31 | 43 |
| ≥ 10 % (bad reading) | **178 (72 %)** | 363 |

**Most false alarms are very wrong readings** (≥ 10 % of the axis), not badly set thresholds. The bottleneck
is the reader. Two concrete leads: the images are 420 px (text 5–6 px high), and large errors concentrate on
small or rotated written numbers and on lines that touch.

## High resolution: the same charts re-compiled at 1260 px

We re-compile each chart's TikZ code (`src/rerender.py`, `slurm/rerender.sbatch`: pdflatex without
shell-escape, `standalone` class, cropped and rasterised with the longest side = 1260 px). 987 of 995 test
charts and 389 of 399 val charts compile. DaTikZ also **stretches everything to a 420×420 square**; the new
version keeps the real aspect ratio. Same 987 charts and tables; only the image changes.

| Reader | Image | Cells ±5 % | Rel. error | P | R | F1 | False alarm on match | Not sure |
|---|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B base | 420 px | 43.7 % | 0.457 | 0.625 | 0.923 | 0.745 | 49.4 % | 22.8 % |
| Qwen3-VL-4B base | 1260 px | 51.9 % | 0.388 | 0.641 | 0.947 | 0.764 | 49.2 % | 18.3 % |
| LoRA + papers | 420 px | 59.4 % | 0.304 | 0.640 | 0.914 | 0.753 | 52.1 % | 9.1 % |
| LoRA + papers | 1260 px | **68.6 %** | **0.238** | **0.689** | 0.892 | **0.777** | **41.7 %** | 7.8 % |

- **Resolution explains a large part of the error**: +8.2 points of reading for the base and +9.2 for the
  LoRA, without changing the model.
- **Resolution and LoRA add up**: from 43.7 % (base, 420 px) to 68.6 % (LoRA, 1260 px).
- **First clear detection gain on papers**: the LoRA's F1 rises from 0.753 to 0.777 and false alarms on
  matching charts fall from 52 % to 42 %.
- Cost: ~0.6 s per chart with N = 9 (vs. ~0.4 s at 420 px).

### Stage-2 LoRA retrained on high-resolution images

The training set is re-compiled too (1,029 of 1,047 charts compile) and stage 2 retrained the same way (same
base, same mix, same hyper-parameters), changing only the images and `--max-side 1280`; batch 1 × grad-accum 16
= same effective batch. 1 h 48 min on one GPU. Best validation loss on papers: 0.481 (before 0.507).
Log and config: `hires_json/train_qwen4b_r16_real_hr_*`.

| Stage-2 LoRA trained on | Cells ±5 % | F1 (val threshold) | P / R / F1 at 5 % | False alarm on match (5 %) | Recall of 2 % changes |
|---|---|---|---|---|---|
| 420 px images | 68.6 % | 0.777 | 0.689 / 0.892 / 0.777 | 41.7 % | 50 % |
| 1260 px images | 68.7 % | **0.790** | 0.700 / 0.888 / 0.783 | **38.9 %** | **80 %** |

- **Reading does not improve**: the gain came from the input image, which the previous LoRA already used.
- **Detection improves a little**: F1 0.777 → 0.790 and much better recall of small changes.
- **No forgetting**: 97.6 % of cells and F1 0.941 on ChartQA.

## FP8 quantization

The best model quantized on the fly to FP8 with vLLM (`--quantization fp8`), same GPU, same charts, N = 9.

| Model | Weights on GPU | Papers: cells ±5 % | Papers: F1 | ChartQA: cells ±5 % | ChartQA: F1 | s/chart (papers / ChartQA) |
|---|---|---|---|---|---|---|
| bf16 | 8.53 GB | 68.7 % | 0.790 | 97.6 % | 0.941 | 0.63 / 0.29 |
| **FP8** | **4.98 GB** | 69.4 % | 0.788 | 97.5 % | 0.938 | 0.61 / 0.25 |

- **FP8 loses nothing measurable**: reading and F1 within ±0.01 on both sets, with 42 % less weight memory.
- Total GPU memory barely changes (~20 GB) because vLLM reserves the rest for its cache; what shrinks is the
  model, which decides which GPU it fits on.
- vLLM 0.32 has no `bitsandbytes`; the remaining 4-bit methods (AWQ, GPTQ) need a calibrated checkpoint, so
  4-bit goes through transformers.

### 4-bit (NF4, bitsandbytes, transformers)

Same model quantized to 4-bit NF4 at load time (`QwenHFReader(quantization="bnb4")`). The fair reference is
the same model in bf16 **also with transformers**. Same 987 charts, N = 9.

| Model (transformers) | Weights | Peak GPU memory | Papers: cells ±5 % | Papers: F1 (val threshold) | Papers: F1 (5 %) | s/chart |
|---|---|---|---|---|---|---|
| bf16 | 8.27 GiB | 14.4 GB | 68.0 % | 0.790 | 0.784 | 5.2 |
| **NF4** | **2.62 GiB** | **9.0 GB** | 65.4 % | 0.765 | 0.765 | 6.9 |

- **4-bit costs something**: −2.6 points of reading and −0.02 F1, for 3× smaller weights. **FP8 is the sweet
  spot**; 4-bit fits a ~10 GB GPU.
- It is slower (6.9 vs. 5.2 s/chart): bitsandbytes de-quantizes the weights at every step.
- On ChartQA reading barely changes (97.2 % vs. 97.6 %).

## CharXiv

CharXiv has real arXiv charts but only questions and answers, no data table, so it cannot measure reading
cell by cell nor checking against a table.

## Reproduce

```bash
python src/datikz_pgf.py --origin arxiv
```

```bash
python src/arxiv_pgf.py pairs --figs data/datikz_pgf/figs --out data/datikz_pgf --origin arxiv --limit 1000
```

```bash
python src/arxiv_pgf.py pairs --figs data/datikz_pgf/figs --out data/datikz_pgf --origin arxiv --split val --skip 1000 --limit 400
```

High resolution: `sbatch --nodes=1 --partition=epyc2 --account=gratis --qos=job_gratis slurm/rerender.sbatch`.
Readings: `slurm/read.sbatch` (see `slurm/README.md`); evaluation: `src/evaluate.py` with `--val-manifest`.
"Named" subset: manifest lines whose table has a single series or none called `series_*`.
