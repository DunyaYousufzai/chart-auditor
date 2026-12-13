# Evaluator v2: every result scored again (December 2026)

## Why

Dunya found that some correct readings of Claude Opus 5.5 got a score of 0. Looking at the lowest-scoring
charts showed three evaluator problems, not reading problems:

1. **Numeric x labels had to be exactly equal.** A reader that writes x = 0.499 for 0.5 (or 2.02 for 2) lost
   the whole row.
2. **LaTeX in the true labels.** Some true tables extracted from the pgfplots code keep labels like
   `\(\displaystyle 4\)`, which never matched the reader's `4`.
3. **Unnamed true series.** Many true tables have no series names (`series_1`, `series_2`). The reader writes
   the legend names, so names never match; the old rule then paired series by order, and only when both tables
   had the same number of series. One extra or missing series and every cell of the chart counted as not read.

## What changed (code)

- `src/checker.py`: `match_names(..., x_tol)` strips LaTeX from numeric labels and pairs a numeric x with the
  nearest x of the table when the distance is at most 2 % of the table's x range (`X_TOL = 0.02`) and less
  than half the gap to that x's neighbour. `compare()` uses it by default (`x_tol=X_TOL`), so the web app too.
  `align(..., by_value=True)` pairs series left without a name match with the true series whose values are
  closest (median relative gap over the shared rows).
- `src/metrics.py` (cells ±5 %) and `src/reading_errors.py` (error anatomy) use x tolerance **and** series by
  value. `src/claims.py` (claim verdicts) and `compare()` (table verdicts) use **only** the x tolerance:
  pairing series by value in a verdict would hide the errors we want to catch (swapped rows, rank flip,
  duplicated series).
- `src/ensemble.py` is unchanged: the 9 readings are combined exactly as before.
- Unit tests: `tests/test_core.py::test_evaluator_v2_*`.
- `src/rescore_all.py` runs the same evaluation script again for every result JSON, from the stored readings.
  No model was run again.

## Effect, in one line

Reading scores of the open models rise by 0.3–4.5 points, Claude's by 8.2 (83.5 → 91.7 % on the 200-chart
subset). Balanced verdict scores move by at most 0.04. False alarms of the error anatomy rise slightly (more
cells are now compared, so more can be flagged). All conclusions of the report hold; the numbers that changed
the text are listed in Appendix B of `report/report_v2.pdf`, and `report/report_v2_diff.pdf` marks every change.

The Markdown documents of the other experiments (`GAINS.md`, `OPEN_MODELS.md`, ...) still quote the
evaluator v1 numbers they were written with; the JSON files next to them now hold the v2 numbers, and the
tables below give both.

## Reading and v1 detection (evaluate.py): cells within 5 %, F1 at the validation tolerance

| Result file | Cells v1 | Cells v2 | Δ | F1 v1 | F1 v2 |
|---|---|---|---|---|---|
| `docs/results/gains_json/v1_b_base_1260.json` | 51.9 | 54.6 | +2.7 | 0.763 | 0.764 |
| `docs/results/gains_json/v1_s0_base_420.json` | 43.6 | 46.1 | +2.5 | 0.747 | 0.741 |
| `docs/results/gains_json/v1_s1_lora_web_420.json` | 51.6 | 54.6 | +3.0 | 0.750 | 0.745 |
| `docs/results/gains_json/v1_s2_lora_papers_420.json` | 59.6 | 59.9 | +0.4 | 0.755 | 0.755 |
| `docs/results/gains_json/v1_s3_hires_inference.json` | 68.9 | 69.5 | +0.6 | 0.777 | 0.791 |
| `docs/results/gains_json/v1_s4_hires_training.json` | 69.0 | 69.9 | +0.9 | 0.793 | 0.791 |
| `docs/results/gains_json/v1_s4_hires_training_n1.json` | 66.9 | 67.5 | +0.6 | 0.781 | 0.781 |
| `docs/results/gains_json/v1_s5_fp8.json` | 69.6 | 70.4 | +0.8 | 0.790 | 0.784 |
| `docs/results/gains_json/v1_s6_nf4.json` | 65.6 | 66.3 | +0.7 | 0.765 | 0.775 |
| `docs/results/hires_json/lora_qwen4b_r16_real_datikz_hrsubset_hr_test_n9.json` | 68.6 | 69.5 | +0.9 | 0.777 | 0.791 |
| `docs/results/hires_json/lora_qwen4b_r16_real_datikz_hrsubset_pgf_test_n9.json` | 59.4 | 59.9 | +0.5 | 0.753 | 0.755 |
| `docs/results/hires_json/lora_qwen4b_r16_real_hr_chartqa_test_n9.json` | 97.6 | 97.8 | +0.1 | 0.941 | 0.943 |
| `docs/results/hires_json/lora_qwen4b_r16_real_hr_datikz_hrsubset_hr_test_n9.json` | 68.7 | 69.9 | +1.2 | 0.790 | 0.791 |
| `docs/results/hires_json/qwen4b_datikz_hrsubset_hr_test_n9.json` | 51.9 | 54.6 | +2.7 | 0.764 | 0.764 |
| `docs/results/hires_json/qwen4b_datikz_hrsubset_pgf_test_n9.json` | 43.7 | 46.1 | +2.5 | 0.745 | 0.741 |
| `docs/results/lc_json/v1_aug.json` | 70.1 | 70.3 | +0.2 | 0.798 | 0.795 |
| `docs/results/lc_json/v1_aug_lines.json` | 63.7 | 64.1 | +0.4 | 0.772 | 0.774 |
| `docs/results/lc_json/v1_p0.json` | 60.8 | 64.5 | +3.7 | 0.784 | 0.782 |
| `docs/results/lc_json/v1_p0_lines.json` | 52.8 | 57.7 | +4.9 | 0.760 | 0.757 |
| `docs/results/lc_json/v1_p100.json` | 69.0 | 69.9 | +0.9 | 0.793 | 0.791 |
| `docs/results/lc_json/v1_p100_lines.json` | 61.3 | 63.0 | +1.7 | 0.744 | 0.745 |
| `docs/results/lc_json/v1_p25.json` | 67.2 | 68.3 | +1.1 | 0.784 | 0.783 |
| `docs/results/lc_json/v1_p25_lines.json` | 60.6 | 62.0 | +1.4 | 0.764 | 0.764 |
| `docs/results/lc_json/v1_p50.json` | 65.6 | 66.0 | +0.4 | 0.795 | 0.794 |
| `docs/results/lc_json/v1_p50_lines.json` | 57.7 | 58.4 | +0.7 | 0.771 | 0.771 |
| `docs/results/lc_json/v1_p75.json` | 67.5 | 68.3 | +0.8 | 0.784 | 0.784 |
| `docs/results/lc_json/v1_p75_lines.json` | 60.8 | 61.8 | +1.0 | 0.770 | 0.769 |
| `docs/results/oracle_json/chartgemma_datikz_hrsubset_hr_test_n1.json` | 31.9 | 36.4 | +4.5 | 0.723 | 0.722 |
| `docs/results/oracle_json/deplot_datikz_hrsubset_hr_test_n1.json` | 44.3 | 45.7 | +1.3 | 0.765 | 0.762 |
| `docs/results/oracle_json/lora_qwen4b_r16_real_datikz_hrsubset_hr_test_n9.json` | 68.9 | 69.5 | +0.6 | 0.777 | 0.791 |
| `docs/results/oracle_json/lora_qwen4b_r16_real_hr_datikz_hrsubset_hr_test_n9.json` | 69.0 | 69.9 | +0.9 | 0.793 | 0.791 |
| `docs/results/oracle_json/qwen2b_datikz_hrsubset_hr_test_n9.json` | 40.7 | 44.9 | +4.2 | 0.724 | 0.723 |
| `docs/results/oracle_json/qwen4b_datikz_hrsubset_hr_test_n9.json` | 51.9 | 54.6 | +2.7 | 0.763 | 0.764 |
| `docs/results/oracle_json/qwen8b_fp8_datikz_hrsubset_hr_test_n9.json` | 59.8 | 62.3 | +2.5 | 0.763 | 0.771 |
| `docs/results/oracle_json/unichart_datikz_hrsubset_hr_test_n1.json` | 24.5 | 27.1 | +2.5 | 0.724 | 0.725 |
| `docs/results/quant_json/lora_qwen4b_r16_real_hr_fp8_chartqa_test_n9.json` | 97.5 | 97.6 | +0.1 | 0.938 | 0.941 |
| `docs/results/quant_json/lora_qwen4b_r16_real_hr_fp8_datikz_hrsubset_hr_test_n9.json` | 69.4 | 70.4 | +1.0 | 0.788 | 0.784 |
| `docs/results/quant_json/lora_qwen4b_r16_real_hr_hfbf16_datikz_hrsubset_hr_test_n9.json` | 68.0 | 69.4 | +1.4 | 0.790 | 0.789 |
| `docs/results/quant_json/lora_qwen4b_r16_real_hr_hfbnb4_chartqa_test_n9.json` | 97.2 | 97.3 | +0.2 | 0.938 | 0.942 |
| `docs/results/quant_json/lora_qwen4b_r16_real_hr_hfbnb4_datikz_hrsubset_hr_test_n9.json` | 65.4 | 66.3 | +0.9 | 0.765 | 0.775 |
| `frontier_eval/results/v1_claude-opus-5-5_n1.json` | 83.5 | 91.7 | +8.2 | 0.890 | 0.889 |
| `frontier_eval/results/v1_qwen4b_base_n1.json` | 47.3 | 51.3 | +3.9 | 0.726 | 0.725 |
| `frontier_eval/results/v1_qwen4b_base_n9.json` | 48.7 | 52.5 | +3.8 | 0.725 | 0.727 |
| `frontier_eval/results/v1_qwen4b_lora_ours_n1.json` | 67.9 | 69.4 | +1.6 | 0.766 | 0.768 |
| `frontier_eval/results/v1_qwen4b_lora_ours_n9.json` | 71.3 | 73.2 | +1.9 | 0.752 | 0.756 |
| `frontier_eval/results/v1_qwen8b_base_fp8_n1.json` | 57.8 | 61.6 | +3.8 | 0.718 | 0.723 |
| `frontier_eval/results/v1_qwen8b_base_fp8_n9.json` | 58.9 | 62.4 | +3.5 | 0.735 | 0.734 |

## Benchmark v2 (evaluate_v2.py): balanced scores and table false alarms ("not accepted")

| Result file | Table v1 | Table v2 | Not acc. v1 | Not acc. v2 | Claims v1 | Claims v2 |
|---|---|---|---|---|---|---|
| `docs/results/gains_json/v2_b_base_1260.json` | 0.571 | 0.575 | 64 % | 64 % | 0.675 | 0.685 |
| `docs/results/gains_json/v2_s0_base_420.json` | 0.507 | 0.510 | 76 % | 76 % | 0.626 | 0.637 |
| `docs/results/gains_json/v2_s1_lora_web_420.json` | 0.547 | 0.552 | 66 % | 66 % | 0.640 | 0.649 |
| `docs/results/gains_json/v2_s2_lora_papers_420.json` | 0.618 | 0.625 | 63 % | 63 % | 0.736 | 0.748 |
| `docs/results/gains_json/v2_s3_hires_inference.json` | 0.675 | 0.683 | 51 % | 51 % | 0.793 | 0.804 |
| `docs/results/gains_json/v2_s4_hires_training.json` | 0.682 | 0.698 | 49 % | 48 % | 0.788 | 0.803 |
| `docs/results/gains_json/v2_s4_hires_training_n1.json` | 0.661 | 0.677 | 57 % | 57 % | 0.774 | 0.788 |
| `docs/results/gains_json/v2_s5_fp8.json` | 0.683 | 0.697 | 49 % | 49 % | 0.790 | 0.808 |
| `docs/results/gains_json/v2_s6_nf4.json` | 0.660 | 0.672 | 53 % | 53 % | 0.776 | 0.789 |
| `docs/results/lc_json/v2_aug.json` | 0.688 | 0.698 | 48 % | 48 % | 0.801 | 0.816 |
| `docs/results/lc_json/v2_aug_lines.json` | 0.638 | 0.654 | 56 % | 56 % | 0.770 | 0.792 |
| `docs/results/lc_json/v2_p0.json` | 0.602 | 0.610 | 59 % | 59 % | 0.699 | 0.714 |
| `docs/results/lc_json/v2_p0_lines.json` | 0.532 | 0.543 | 67 % | 68 % | 0.651 | 0.672 |
| `docs/results/lc_json/v2_p100.json` | 0.682 | 0.698 | 49 % | 48 % | 0.788 | 0.803 |
| `docs/results/lc_json/v2_p100_lines.json` | 0.623 | 0.648 | 59 % | 58 % | 0.755 | 0.778 |
| `docs/results/lc_json/v2_p25.json` | 0.667 | 0.678 | 52 % | 52 % | 0.789 | 0.803 |
| `docs/results/lc_json/v2_p25_lines.json` | 0.620 | 0.638 | 59 % | 59 % | 0.760 | 0.781 |
| `docs/results/lc_json/v2_p50.json` | 0.662 | 0.673 | 51 % | 51 % | 0.732 | 0.744 |
| `docs/results/lc_json/v2_p50_lines.json` | 0.605 | 0.622 | 60 % | 60 % | 0.688 | 0.706 |
| `docs/results/lc_json/v2_p75.json` | 0.664 | 0.676 | 57 % | 56 % | 0.781 | 0.796 |
| `docs/results/lc_json/v2_p75_lines.json` | 0.608 | 0.627 | 66 % | 66 % | 0.755 | 0.776 |
| `docs/results/v2_json/v2_chartgemma_full.json` | 0.400 | 0.406 | 78 % | 78 % | 0.388 | 0.395 |
| `docs/results/v2_json/v2_chartgemma_sub.json` | 0.431 | 0.438 | 75 % | 75 % | 0.424 | 0.436 |
| `docs/results/v2_json/v2_deplot_full.json` | 0.522 | 0.529 | 72 % | 72 % | 0.502 | 0.506 |
| `docs/results/v2_json/v2_deplot_sub.json` | 0.534 | 0.537 | 66 % | 66 % | 0.512 | 0.511 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_full.json` | 0.675 | 0.683 | 51 % | 51 % | 0.793 | 0.804 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_hr_fp8_full.json` | 0.683 | 0.697 | 49 % | 49 % | 0.790 | 0.808 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_hr_fp8_sub.json` | 0.715 | 0.729 | 44 % | 43 % | 0.799 | 0.825 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_hr_full.json` | 0.682 | 0.698 | 49 % | 48 % | 0.788 | 0.803 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_hr_hfbnb4_full.json` | 0.660 | 0.672 | 53 % | 53 % | 0.776 | 0.789 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_hr_hfbnb4_sub.json` | 0.688 | 0.705 | 48 % | 48 % | 0.799 | 0.815 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_hr_sub.json` | 0.708 | 0.729 | 43 % | 42 % | 0.785 | 0.822 |
| `docs/results/v2_json/v2_lora_qwen4b_r16_real_sub.json` | 0.690 | 0.706 | 49 % | 48 % | 0.803 | 0.824 |
| `docs/results/v2_json/v2_oracle_full.json` | 0.984 | 0.984 | 0 % | 0 % | 1.000 | 1.000 |
| `docs/results/v2_json/v2_oracle_sub.json` | 0.981 | 0.981 | 0 % | 0 % | 1.000 | 1.000 |
| `docs/results/v2_json/v2_qwen2b_full.json` | 0.498 | 0.504 | 76 % | 76 % | 0.597 | 0.609 |
| `docs/results/v2_json/v2_qwen2b_sub.json` | 0.500 | 0.507 | 76 % | 76 % | 0.610 | 0.626 |
| `docs/results/v2_json/v2_qwen4b_full.json` | 0.571 | 0.575 | 64 % | 64 % | 0.675 | 0.685 |
| `docs/results/v2_json/v2_qwen4b_sub.json` | 0.571 | 0.579 | 64 % | 63 % | 0.685 | 0.700 |
| `docs/results/v2_json/v2_qwen8b_fp8_full.json` | 0.620 | 0.627 | 58 % | 58 % | 0.727 | 0.739 |
| `docs/results/v2_json/v2_qwen8b_fp8_sub.json` | 0.630 | 0.636 | 54 % | 54 % | 0.732 | 0.746 |
| `docs/results/v2_json/v2_unichart_full.json` | 0.338 | 0.345 | 88 % | 88 % | 0.298 | 0.307 |
| `docs/results/v2_json/v2_unichart_sub.json` | 0.341 | 0.350 | 84 % | 84 % | 0.308 | 0.322 |
| `frontier_eval/results/v2_claude-opus-5-5_n1.json` | 0.825 | 0.849 | 25 % | 23 % | 0.904 | 0.937 |
| `frontier_eval/results/v2_oracle.json` | 0.981 | 0.981 | 0 % | 0 % | 1.000 | 1.000 |
| `frontier_eval/results/v2_qwen4b_base_n1.json` | 0.563 | 0.572 | 64 % | 63 % | 0.670 | 0.685 |
| `frontier_eval/results/v2_qwen4b_base_n9.json` | 0.571 | 0.579 | 64 % | 63 % | 0.685 | 0.700 |
| `frontier_eval/results/v2_qwen4b_lora_ours_n1.json` | 0.677 | 0.695 | 54 % | 54 % | 0.782 | 0.806 |
| `frontier_eval/results/v2_qwen4b_lora_ours_n9.json` | 0.697 | 0.719 | 50 % | 50 % | 0.785 | 0.822 |
| `frontier_eval/results/v2_qwen8b_base_fp8_n1.json` | 0.628 | 0.631 | 56 % | 56 % | 0.726 | 0.743 |
| `frontier_eval/results/v2_qwen8b_base_fp8_n9.json` | 0.630 | 0.636 | 54 % | 54 % | 0.732 | 0.746 |

## Error anatomy (reading_errors.py): share of true cells, and charts with a false alarm at 5 %

| Result file | Correct v1 | Correct v2 | Wrong series v1 | Wrong series v2 | Not written v1 | Not written v2 | False alarms v1 | False alarms v2 |
|---|---|---|---|---|---|---|---|---|
| `docs/results/errors_json/chartgemma.json` | 24.0 | 28.5 | 6.0 | 6.6 | 45.8 | 37.1 | 47.3 % | 48.6 % |
| `docs/results/errors_json/deplot.json` | 40.0 | 42.1 | 3.5 | 5.0 | 44.5 | 40.0 | 43.7 % | 45.5 % |
| `docs/results/errors_json/lora_qwen4b_r16_real_hr.json` | 65.4 | 66.2 | 4.2 | 5.2 | 18.6 | 16.1 | 38.9 % | 40.9 % |
| `docs/results/errors_json/lora_qwen4b_r16_real_hr_n1.json` | 62.8 | 63.4 | 4.0 | 5.1 | 19.2 | 17.0 | 41.1 % | 42.8 % |
| `docs/results/errors_json/qwen2b.json` | 37.3 | 40.4 | 4.7 | 5.4 | 35.6 | 29.1 | 51.5 % | 52.8 % |
| `docs/results/errors_json/qwen4b.json` | 50.6 | 53.0 | 4.3 | 4.5 | 28.6 | 24.3 | 44.5 % | 45.2 % |
| `docs/results/errors_json/qwen8b_fp8.json` | 56.5 | 58.4 | 4.1 | 4.3 | 24.5 | 20.8 | 43.6 % | 45.2 % |
| `docs/results/errors_json/unichart.json` | 20.4 | 23.4 | 6.3 | 6.6 | 34.0 | 29.7 | 53.6 % | 55.4 % |
| `docs/results/lc_json/errors_aug.json` | 66.8 | 66.9 | 3.7 | 5.0 | 18.4 | 16.4 | 37.5 % | 39.3 % |
| `docs/results/lc_json/errors_p0.json` | 57.4 | 61.4 | 1.8 | 2.9 | 30.0 | 22.7 | 35.2 % | 37.0 % |
| `docs/results/lc_json/errors_p100.json` | 65.4 | 66.2 | 4.2 | 5.2 | 18.6 | 16.1 | 38.9 % | 40.9 % |
| `docs/results/lc_json/errors_p25.json` | 64.4 | 65.3 | 3.7 | 4.7 | 18.8 | 16.1 | 40.3 % | 42.1 % |
| `docs/results/lc_json/errors_p50.json` | 60.5 | 60.8 | 2.5 | 3.7 | 25.2 | 23.2 | 38.3 % | 40.1 % |
| `docs/results/lc_json/errors_p75.json` | 64.5 | 65.0 | 3.6 | 4.8 | 19.2 | 16.7 | 40.7 % | 42.4 % |
| `frontier_eval/results/errors_claude.json` | 83.6 | 93.3 | 6.1 | 3.7 | 9.1 | 1.3 | 8.5 % | 8.5 % |
| `frontier_eval/results/errors_ours_n1.json` | 63.4 | 64.9 | 4.7 | 5.9 | 17.7 | 14.6 | 38.0 % | 38.5 % |
| `frontier_eval/results/errors_ours_n9.json` | 65.8 | 67.8 | 4.9 | 6.3 | 18.0 | 13.4 | 33.5 % | 35.5 % |
| `frontier_eval/results/errors_qwen4b_n1.json` | 46.6 | 50.9 | 4.6 | 5.5 | 30.7 | 23.6 | 39.2 % | 39.2 % |
| `frontier_eval/results/errors_qwen8b_n1.json` | 54.9 | 57.9 | 5.1 | 5.4 | 24.3 | 19.4 | 38.5 % | 39.0 % |

Wrong series goes **up** for most readers: cells that v1 counted as "not written" (the series could not be
paired) are now paired by value, and some of them hold the value of another series.

## Not rescored

The pilot and early-stage results (`pilot_json`, `checker_v3_json`, most of `real_json` and `lora_json`) are
history: they compare reader versions that the report no longer uses, and they keep their v1 numbers. The
ChartQA results that the report cites were rescored.
