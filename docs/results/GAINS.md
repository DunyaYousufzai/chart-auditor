# Gains step by step

Every step is scored with the same scripts on the same 987 DaTikZ test charts (real arXiv charts,
exact values from the LaTeX source), with the tolerance picked on the validation charts. Results:
`gains_json/` (`v1_*` = benchmark v1 and reading, `v2_*` = benchmark v2).

- **Cells ±5 %**: share of the chart's true values read within 5 %.
- **v1 F1**: chart vs. one paper table (match or one error).
- **v2 table / claims, balanced**: mean of the share of correct items accepted and the mean share of each
  error kind caught (benchmark v2: 11,060 table checks, 11,792 text claims).
- **False alarms**: share of correct tables (or true claims) not accepted.

| # | Step | Kind | Cells ±5 % | v1 F1 | v2 table balanced | Table false alarms | v2 claims balanced | Weights |
|---|---|---|---|---|---|---|---|---|
| 0 | Qwen3-VL-4B, DaTikZ images (420 px) | baseline | 43.6 % | 0.747 | 0.507 | 76 % | 0.626 | 8.5 GB |
| 1 | + LoRA stage 1 (synthetic + ChartQA web charts) | adaptation | 51.6 % | 0.750 | 0.547 | 66 % | 0.640 | 8.5 GB |
| 2 | + LoRA stage 2 (paper charts) | adaptation | 59.6 % | 0.755 | 0.618 | 63 % | 0.736 | 8.5 GB |
| 3 | + charts re-rendered at 1260 px at inference | inference | 68.9 % | 0.777 | 0.675 | 51 % | 0.793 | 8.5 GB |
| 4 | + stage 2 retrained on 1260 px charts (**our model**) | adaptation | **69.0 %** | **0.793** | **0.682** | **49 %** | **0.788** | 8.5 GB |
| 5 | + FP8 weights (vLLM) | inference | 69.6 % | 0.790 | 0.683 | 49 % | 0.790 | **5.0 GB** |
| 6 | + abstain on the 20 % most doubtful checks (spread of the 9 readings) | inference | — | — | 0.711* | 41 %* | 0.834* (votes) | 5.0 GB |

\* on the checks still answered; see `ABSTAIN.md` (there, false alarms count only "mismatch" verdicts:
40 % → 30 % for tables, 10 % → 6 % for claims).

Ablations of the inference-time choices (same model as step 4):

| Variant | Cells ±5 % | v1 F1 | v2 table | v2 claims | Weights | s / chart |
|---|---|---|---|---|---|---|
| 9 readings, median (default) | 69.0 % | 0.793 | 0.682 | 0.788 | 8.5 GB | 0.63 (vLLM, 9 readings) |
| 1 reading | 66.9 % | 0.781 | 0.661 | 0.774 | 8.5 GB | — |
| NF4 4-bit weights (transformers) | 65.6 % | 0.765 | 0.660 | 0.776 | 2.6 GB | 6.9 (transformers) |
| Base model at 1260 px, no LoRA | 51.9 % | 0.763 | 0.571 | 0.675 | 8.5 GB | 0.63 |

## Reading the table

- **Total gain of reading: 43.6 % → 69.6 %** (+26 points), on the same charts. Table false alarms fall
  from 76 % to 49 %, and the balanced score on text claims rises from 0.63 to 0.79, although no claim was
  ever used in training.
- **Adaptation to the domain matters most**: stage 2 on paper charts gives +8 points, stage 1 on web charts
  +8 more; the base model at 1260 px (51.9 %) stays far below the adapted one (69.0 %).
- **The largest single step is inference-time**: re-rendering the charts at 1260 px (+9.3 points), with no
  training. Retraining on the sharper charts adds little reading but improves detection (F1 0.777 → 0.793).
- **Quantization**: FP8 keeps everything (69.6 %, 5.0 GB instead of 8.5 GB); NF4 loses 3.4 points of reading
  for 3.3× smaller weights.
- **v1 F1 hides most of this**: it moves only from 0.747 to 0.793, because F1 rewards flagging everything.
  The balanced v2 scores and the false alarms show the real change.
