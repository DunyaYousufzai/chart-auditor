# Pilot results (9 Nov 2026)

Models without fine-tuning. Readings on UBELIX (RTX 4090, vLLM 0.32). Tolerance τ and k tuned on the
validation set of each source. Full table: `summary_raw.md`; detailed metrics per run: `pilot_json/`.

## Sets

| Set | Charts | What it is |
|---|---|---|
| Synthetic, seen styles | 200 | matplotlib, styles 0–7, 1–3 series |
| Synthetic, unseen styles | 200 | ggplot / bmh / fivethirtyeight / Solarize style sheets |
| ChartQA test | 1000 | real charts (Statista, Pew, OWID) with an altered table (no pie charts) |

Half match, half mismatch (a value changed by 2–50 %, swapped labels, decimal slip).

## Main table (test)

| Reader | Set | Cells ±5 % | F1 τ=5 % | F1 tuned τ | F1 adaptive | s/chart |
|---|---|---|---|---|---|---|
| DePlot (N=5) | Synthetic, seen | 98.8 % | 0.87 | 0.86 | 0.86 | 0.83 |
| | Synthetic, unseen | 97.6 % | 0.83 | 0.86 | 0.85 | 0.78 |
| | ChartQA | 96.8 % | 0.85 | 0.93 | 0.93 | 1.47 |
| Qwen3-VL-4B (N=9) | Synthetic, seen | 94.3 % | 0.81 | 0.81 | 0.80 | 0.25 |
| | Synthetic, unseen | 92.1 % | 0.80 | 0.80 | 0.84 | 0.26 |
| | ChartQA | 87.4 % | 0.83 | 0.90 | 0.90 | 0.28 |
| B0: Qwen as direct judge | Synthetic, seen | — | 0.28 | — | — | 0.09 |
| | Synthetic, unseen | — | 0.19 | — | — | 0.10 |
| | ChartQA | — | 0.28 | — | — | 0.11 |

Qwen's s/chart includes the 9 readings (vLLM generates them in parallel).

## Observations

1. **Pipeline >> direct judge.** B0 almost always answers MATCH (recall 10–16 %), in line with Ho et al. and
   PRISMM-Bench.
2. **DePlot is the best reader, but plays at home on ChartQA**: its public checkpoint is fine-tuned on
   ChartQA. Qwen is ~5× faster per reading. The LoRA aims to close the 87 % → 97 % gap.
3. **Repeated sampling gives no uncertainty signal on these easy charts**: the 9 samples (temperature 0.7) are
   almost identical (median relative spread 0). N = 1, 3, 5 and 9 give the same result. (On paper charts the
   spread does carry signal: see `ABSTAIN.md`.)
4. **τ = 5 % is too loose for ChartQA**: the value tuned on val is 2 % and raises F1 from ~0.84 to ~0.91.
5. **Qwen's format errors** (transposed table, rows without a label) explained most of its initial error
   (cell accuracy 60 % → 94 % after fixing the parser). The LoRA also teaches the format.
