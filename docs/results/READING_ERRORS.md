# Why does reading fail?

> **December 2026:** the numbers on this page were computed with evaluator v1. The JSON files next to it now hold the evaluator v2 numbers; [`EVALUATOR_V2.md`](EVALUATOR_V2.md) explains the change and lists old and new values, and `report/report_v2.pdf` uses the new ones.

The oracle (`ORACLE.md`) showed that 96 % of the system's errors come from reading. Here we look inside
the reading: for every true cell of every chart, what did the reader do with it? (`src/reading_errors.py`).
Same 987 DaTikZ test charts (13,831 cells), same readers as in `OPEN_MODELS.md`; Claude Opus 5.5 on the
200-chart subset (`frontier_eval/results/errors_*.json`). Figures: `docs/figures/` (PNG and PDF).

| Kind | Meaning |
|---|---|
| correct | within 5 % |
| imprecise | the right point, read 5–15 % off |
| far off | more than 15 % off, no other pattern |
| wrong series | equals another series' value at the same x (legend or colours mixed up) |
| x shifted | equals the same series' value at another x |
| power of ten | ×10, /1000…: a missed axis multiplier or decimal |
| row or series not written | the reader did not write that x or that series |

Gaps use the checker's rule: |read − true| / max(|true|, 5 % of the largest value).

## 1. What happens to the cells (`reading_errors_by_model`)

| Reader | Correct | Imprecise | Far off | Wrong series / x | Power of ten or unparsed | Not written |
|---|---|---|---|---|---|---|
| **Qwen3-VL-4B + our LoRA** | **65.4 %** | 3.6 % | 4.5 % | 6.6 % | 1.4 % | 18.5 % |
| Qwen3-VL-8B | 56.5 % | 4.5 % | 6.0 % | 8.0 % | 1.0 % | 24.0 % |
| Qwen3-VL-4B | 50.6 % | 4.5 % | 6.6 % | 9.1 % | 0.9 % | 28.4 % |
| Qwen3-VL-2B | 37.3 % | 5.0 % | 9.8 % | 11.6 % | 0.8 % | 35.5 % |
| DePlot | 40.0 % | 2.3 % | 5.5 % | 6.2 % | 1.6 % | 44.4 % |
| ChartGemma | 24.0 % | 3.7 % | 11.0 % | 10.3 % | 5.2 % | 45.7 % |
| UniChart | 20.4 % | 1.5 % | 9.0 % | 8.9 % | 26.3 % | 33.9 % |

On the 200-chart subset, one reading each:

| Reader | Correct | Imprecise | Far off | Wrong series | x shifted | Not written |
|---|---|---|---|---|---|---|
| **Claude Opus 5.5** | **83.6 %** | **0.4 %** | **0.7 %** | **6.1 %** | 0.1 % | 9.0 % |
| Qwen3-VL-4B + our LoRA | 63.4 % | 3.9 % | 6.6 % | 4.7 % | 1.9 % | 17.7 % |
| Qwen3-VL-8B | 54.9 % | 4.8 % | 6.5 % | 5.1 % | 3.8 % | 24.3 % |

- **The biggest loss is not reading a value wrongly but not writing it.** 18.5 % of the cells do not appear
  in our model's reading (28 % for the base model). This happens mostly on lines with many points: with
  11–20 points per series, 26 % of the cells are not written (35 % for the base). The model summarises the
  curve at the tick positions instead of writing every point. It causes no false alarm (the checker only
  compares what it finds) but leaves cells unchecked.
- **The LoRA mostly fixed structure**: fewer rows and series left out (28.4 → 18.5 %), fewer wrong series
  or x (9.1 → 6.6 %), fewer far-off values (6.6 → 4.5 %). Fine precision barely moved (4.5 → 3.6 %).
- The LoRA increased power-of-ten errors (0.4 → 1.3 %), probably axis multipliers (×10³) written
  differently in the training data. Few, but easy to target.
- **Claude reads values almost perfectly once it has the right point** (0.4 % imprecise, 0.7 % far off),
  but **mixes up series at least as often as our model** (6.1 % vs. 4.7 %). Structure is the open problem for every reader.

## 2. What causes the false alarms (`false_alarm_causes`)

When the paper table is exactly the chart's data, everything the checker flags (5 % tolerance) is a false
alarm. Each one is charged to the most common error kind among its flagged cells.

| Main cause | Our LoRA (384 false alarms) | Qwen base (437) | Claude (17 of 200 charts) |
|---|---|---|---|
| Imprecise (5–15 %) | 33 % (128) | 29 % (126) | 24 % |
| Far off (> 15 %) | 26 % (98) | 32 % (140) | 6 % |
| Wrong series | 23 % (88) | 18 % (79) | **65 %** |
| x shifted | 13 % (51) | 19 % (83) | 0 % |
| Power of ten | 4 % (16) | 1 % (6) | 0 % |

- **Two thirds of our false alarms are not about precision**: one third are structural (wrong series or
  shifted x, 36 %) and a quarter are far-off values. Only a third is the right point read imprecisely.
- **The LoRA cut far-off values (140 → 98) and shifted x (83 → 51), but not imprecision (126 → 128) nor
  mixed-up series (79 → 88).** These are the two problems left, and they need different fixes.
- **For Claude, two thirds of its (few) false alarms are mixed-up series.**

## 3. Where reading is hard (`reading_by_chart_property`)

| | Our LoRA | Qwen base |
|---|---|---|
| Numbers written on the chart | 85 % | 67 % |
| No numbers written | 61 % | 47 % |
| Vertical / horizontal bars | 78 % / 73 % | 62 % / 54 % |
| Lines | 60 % | 46 % |
| 1–5 / 6–10 / 11–20 points per series | 79 % / 65 % / 51 % | 61 % / 52 % / 35 % |

The hard charts are **lines without written numbers and with many points**. The LoRA lifts every group by
14–18 points but does not close the gap between easy and hard charts.

## What it means: three problems, three different fixes

| Problem | Share of false alarms | Proposed fix (future work) |
|---|---|---|
| **Structure**: wrong series or x | 36 % | read the legend and the x ticks first, then each series anchored to those x |
| **Precision**: right point, read imprecisely | 33 % | calibrate the axis from its ticks and convert pixels to values; zoom on the region before reading |
| **Coverage**: points not written | 0 % (but leaves cells unchecked) | ask for the exact x of the paper's table and read only those points |

The remaining 26 % (far off) mixes the three. **A bigger model or more training is not enough**: errors have
a shape, and each shape asks for a different change in *how* the chart is read.

## Limits

- Kinds are assigned by rule; a far-off value could be a mixed-up series that does not match within 5 %.
- Some "not written" cells may be points that are hardly visible (dense curves without markers); the LaTeX
  table holds every point even when the chart does not show them one by one.

Results per model: `errors_json/` and `frontier_eval/results/errors_*.json`.
