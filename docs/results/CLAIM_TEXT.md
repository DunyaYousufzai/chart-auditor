# Sentences in the web page: how well are they checked?

The web page accepts sentences about a chart ("Swin is highest on ImageNet", "loss decreases as epochs grow").
[`src/claim_text.py`](../../src/claim_text.py) turns each sentence into one of the five claim kinds of
[`src/claims.py`](../../src/claims.py) (value, highest/lowest, trend, A above B everywhere, A above B at one x),
using the row and series names the model read from the chart, with plain rules (no model). It also understands
comparisons of two rows ("Swin beats ViT on ImageNet": the table turned sideways) and "lowest".

Test: the 2,270 claims of benchmark v2 on the 200-chart test set (`frontier_eval/data/test_v2`, 195 charts
with claims, half true, half false), given as text instead of as structured claims.
[`src/evaluate_claim_text.py`](../../src/evaluate_claim_text.py); results in [`claim_text/`](claim_text/).

- **structured**: the benchmark way (structured claim, reading mapped to the true table).
- **text**: the web way: the benchmark's own sentence, parsed with the names the model read.
- **paraphrase**: the same claim in other words (3 phrasings per kind, e.g. "X peaks at 10", "A beats B at 10").
- **clean**: only claims whose names are real (1,462 of 2,270). The other claims name placeholder series
  (`series_1`, charts without a legend) or LaTeX code (`\mathbb{K}_2`); no reader writes those names, so a
  sentence cannot be matched. A user writes the names shown on the chart.

Balanced accuracy (benchmark v2 definition; "not understood" and "not sure" count as wrong), tolerance 3 % (the
claim tolerance tuned on validation for benchmark v2), 9 readings, median:

| Reader | structured | text | paraphrase | structured, clean | text, clean | paraphrase, clean |
|---|---|---|---|---|---|---|
| Ours, GRPO step 100 | 0.848 | 0.825 | 0.806 | 0.900 | **0.900** | 0.879 |
| Ours, before GRPO | 0.822 | 0.797 | 0.772 | 0.872 | 0.863 | 0.836 |
| Claude Opus 5.5 (1 reading) | 0.937 | 0.799 | 0.788 | 0.985 | 0.926 | 0.913 |

- **The parser alone** (true names, no reading errors) gives back exactly the original claim for 99.6 % of the
  benchmark sentences and 99.6 % of the paraphrases.
- **With real names, text costs nothing** for our model (0.900 = 0.900); other phrasings cost about 2 points.
- Share of sentences understood on the reading (clean): 94 % (text), 91 % (paraphrase) for GRPO. The rest are
  names the model read differently (a series it missed, an x value it read too far away).
- Claude loses more with text (0.985 → 0.926): it writes names a bit differently from the true table, which the
  structured benchmark hides by mapping the reading to the true table.
- GRPO readings: the Colab run (T4, fp16, `rl/results/grpo_run1/qwen4b_grpo_step100_colab_test.jsonl`).
  At 5 % tolerance the numbers are within 0.5 points.

Limits: the paraphrases are generated from templates, not written by authors; real papers phrase claims more
freely ("slightly better", "comparable", ranges, percentages of improvement), which the rules do not cover and
answer "not understood" with examples of what they do understand.
