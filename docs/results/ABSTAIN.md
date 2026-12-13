# Does the system know when it cannot read?

> **December 2026:** the numbers on this page were computed with evaluator v1. The JSON files next to it now hold the evaluator v2 numbers; [`EVALUATOR_V2.md`](EVALUATOR_V2.md) explains the change and lists old and new values, and `report/report_v2.pdf` uses the new ones.

Every chart is read 9 times (temperature 0.7). When the readings disagree, the model is unsure. Instead of
giving a verdict anyway, the system can answer "not sure, check by hand" on the most doubtful checks
(`src/abstain.py`). The model does not change and nothing costs more: the 9 readings already exist.

Two doubt signals per check of benchmark v2, plus a control:

- **spread**: the largest relative spread (std of the 9 readings / value) among the cells the check uses;
- **votes**: the share of the 9 single readings whose own verdict differs from the median reading's verdict;
- **random**: setting checks aside at random. A signal is useful only if it beats this.

The a % most doubtful checks are set aside (a = 0…50) and the rest is scored. Data: 987 DaTikZ test charts,
11,060 table checks and 11,792 claims, tolerance picked on val. Figure: `docs/figures/abstain_false_alarms`.

"False alarms" here = correct items flagged as errors. It does not include the "not sure" answers the
system already gave (hence lower than the 49 % / 25 % of `OPEN_MODELS.md`, which count them).

## Results (Qwen3-VL-4B + our LoRA)

| Set aside | Tables, spread signal: false alarms / errors caught | Claims, votes signal: false alarms / errors caught |
|---|---|---|
| 0 % | 40 % / 86 % | 10 % / 82 % |
| 10 % | 35 % / 84 % | 8 % / 85 % |
| 20 % | **30 % / 83 %** | **6 % / 86 %** |
| 30 % | 22 % / 81 % | 5 % / 86 % |
| 50 % | 12 % / 79 % | 5 % / 86 % |
| Random, 20 % | 39 % / 86 % | 10 % / 82 % |

- **Setting aside the 20 % most doubtful checks cuts table false alarms from 40 % to 30 %** while hardly
  losing errors (86 → 83 %). At 30 % they fall to 22 %. At random nothing changes (39 %): the signal is real.
- **For claims, the useful signal is votes**: with 20 % set aside, false alarms go from 10 % to 6 % and
  more errors are caught (82 → 86 %).

## The finding: on tables, the model is confidently wrong

On tables, **votes do not help** (false alarms even rise, 40 → 41 %). The 9 readings give the same wrong
verdict: the error is **systematic**, not noise. This matches `READING_ERRORS.md`: a third of the false
alarms are mixed-up series or shifted x, and if the model assigns the legend wrongly it does so all 9 times.
Reading more often does not fix that; *how* the chart is read has to change.

What does reveal the error is the **spread of the values**: even when the verdict repeats, the numbers read
vary more on the hard points (lines without written numbers).

## Adaptation also improves the doubt

| Model | Tables: balanced, 0 % → 30 % set aside (spread) | Claims: balanced, 0 % → 30 % set aside (votes) |
|---|---|---|
| **Qwen3-VL-4B + our LoRA** | 0.682 → **0.732** | 0.788 → **0.838** |
| Qwen3-VL-8B | 0.620 → 0.657 | 0.727 → 0.743 |
| Qwen3-VL-4B base | 0.571 → 0.590 | 0.675 → 0.700 |

With the base models, abstaining lowers false alarms but many errors are lost (the 4B base goes from
catching 79 % to 70 % with 30 % set aside). In ours the doubt sits in the right places: little is lost.

## In practice

A reviewer can choose: with 20–30 % of the charts marked "check by hand", the rest comes out with far fewer
false alarms. The doubt is free when reading several times with a local model; with an API model it would
cost 9 times more.

## Limits

- Only 9 readings per chart; the spread is noisy on charts with few cells.
- Both signals are chosen and measured on the same test set; nothing is tuned on it (there is no threshold
  to pick: the whole curve is reported), but a combined signal would have to be chosen on val.

Results per model: `abstain_json/`.
