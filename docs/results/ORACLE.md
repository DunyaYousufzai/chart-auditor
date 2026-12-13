# Oracle: is the limit the reading or the checker?

> **December 2026:** the numbers on this page were computed with evaluator v1. The JSON files next to it now hold the evaluator v2 numbers; [`EVALUATOR_V2.md`](EVALUATOR_V2.md) explains the change and lists old and new values, and `report/report_v2.pdf` uses the new ones.

Question: when the system is wrong (above all the false alarms on charts that do match), is it because the
model read badly or because the checker compares badly?

Experiment (`src/oracle.py`): instead of the model's reading, the checker gets **the chart's true data**
(from the LaTeX), either exact or with a random relative error of σ per cell. Everything else is as in
`evaluate.py`: same checker, tolerance picked on val, same 987 DaTikZ test charts (463 match, 524 have an
error inserted on purpose).

## 1. With a perfect reading the checker almost never fails

| | F1 | False alarms (matching charts) | Recall |
|---|---|---|---|
| **Perfect reading (oracle)** | **0.958** | **0 %** | 0.920 |
| Our best model (stage-2 LoRA, high resolution) | 0.793 | 38 % (5 % tolerance) | 0.971 |
| Qwen3-VL-4B base, same images | 0.763 | 44 % (5 % tolerance) | 0.946 |

The only errors the oracle misses are the smallest ones: recall 59 % for 2 % changes (chosen tolerance =
2 %), 93 % for 5 %, ≥ 98.5 % from 10 % up. It fails only where the change is as large as the tolerance.

## 2. Almost every error of the model is a reading error

For each chart the model gets wrong: does the oracle get it right (→ the reading is to blame) or does it
fail too (→ the checker or the benchmark)?

| Model error | Caused by reading | Caused by checker / benchmark |
|---|---|---|
| False alarm | 276 | 0 |
| Missed error | 5 | 9 |
| "Not sure" | 31 | 3 |
| **Total (324)** | **312 (96 %)** | **12 (4 %)** |

The 12 checker/benchmark cases are 2 % changes, right at the tolerance.

## 3. How well must a chart be read?

F1 when every cell is read with a random relative error σ (mean of 5 seeds, tolerance picked on val with
the same noise):

| σ (reading error) | 0 % | 1 % | 2 % | 3 % | 5 % | 8 % | 10 % | 15 % |
|---|---|---|---|---|---|---|---|---|
| F1 | 0.958 | 0.919 | 0.826 | 0.799 | 0.727 | 0.700 | 0.692 | 0.692 |

- F1 > 0.9 needs **every cell read within ~1 %**. At 5 % it drops to 0.73.
- From 8 % on, F1 equals flagging everything (~0.69): no checker can make up for such a reading.
- Our model reads 69 % of cells within 5 %, but with a long tail (mean relative error 24 %), hence 0.79.

## 4. A bug the oracle found

With a perfect reading, 4.8 % of the matching charts were flagged. Cause: `norm()` removes symbols, so
"1.3B" and "13B", "+" and "+++", "I^+" and "I^-" became equal and the checker paired the wrong columns.
Fix in `match_names`: identical labels first, then normalised labels only when unambiguous (test
`test_labels_that_differ_only_in_symbols`). The oracle then has 0 false alarms (F1 0.939 → 0.958). The
models barely change (±0.003 F1), because their errors come from reading.

## What it means

1. **The checker is not the problem; the reading is.** Tuning tolerances or label matching will not help
   much. The effort must go into reading: more precision per cell (zoom, calibrating the axes from the
   ticks, reading part by part) or stronger models.
2. **There is a physical limit.** A 2 % change on an unlabelled line is a few pixels in a 1260 px image.
   Results must be reported by error size, saying what is reasonable to detect.
3. **It frames the comparison with frontier models**: the question is whether they read within ~1–2 %.

Results: `oracle_json/` (oracle and the models re-scored with the fixed checker).
