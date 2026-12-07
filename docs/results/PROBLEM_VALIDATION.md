# Is the problem real?

Our benchmark creates its errors on purpose (a value changed by 2–50 %, rows swapped, a decimal moved).
Before going further we need to know whether such errors happen in real papers. We found no dataset of
real chart–table inconsistencies and no study of how often they occur, so we went through the two
datasets that do contain **real errors**:

- **PRISMM-Bench** ([arXiv 2510.16505](https://arxiv.org/abs/2510.16505), ICLR 2026): 384 inconsistencies
  flagged by reviewers on OpenReview (ICLR 2024–2025), 353 papers.
- **SPOT** ([arXiv 2505.11855](https://arxiv.org/abs/2505.11855),
  [data](https://huggingface.co/datasets/amphora/SPOT-MetaData), CC-BY 4.0): 91 errors that led to an
  erratum (59) or a retraction (32), in 83 published papers from all fields.

## Method

Each case was labelled by hand from its description, according to whether finding it **requires reading
the data of a chart**, and what the chart is compared with:

| Label | Meaning | Real example |
|---|---|---|
| `numeric_chart_vs_table_or_text` | a chart value disagrees with the table or the text (our v1 case) | "the best accuracy in Table 1 does not match Figure 2(c)" |
| `ranking_chart_vs_table` | the order of two methods differs between chart and table | "the table says A beats B; in the chart B beats A" |
| `text_claim_vs_chart` | a sentence of the text (trend, comparison) is contradicted by the chart | "the text says it uses less GPU memory; the figure shows the opposite" |
| `chart_vs_chart` | two charts of the paper disagree, or one is a copy of the other | "the curve for [H+]=3.5 is a copy of the one for 3.0" |
| `chart_internal_sanity` | the chart is impossible or inconsistent in itself | "error bars below 0 on a success rate" |
| `no_chart_data` | diagrams, images, names, equations, references | — |

Per-case labels: `validation/prismm_chart_tags.csv` and `validation/spot_chart_tags.csv`.

## Results

| Label | PRISMM-Bench (n = 384) | SPOT (n = 91) |
|---|---|---|
| `numeric_chart_vs_table_or_text` | 3 (0.8 %) | 1 (1.1 %) |
| `ranking_chart_vs_table` | 3 (0.8 %) | 0 |
| `text_claim_vs_chart` | 20 (5.2 %) | 0 |
| `chart_vs_chart` | 5 (1.3 %) | 1 (1.1 %) |
| `chart_internal_sanity` | 20 (5.2 %) | 1 (1.1 %) |
| **Total that needs reading a chart** | **51 (13.3 %)** | **3 (3.3 %)** |
| `no_chart_data` | 333 (86.7 %) | 88 (96.7 %) |

SPOT is dominated by mathematical proofs (37) and duplicated images (27); it has few data charts because
many of its papers are from mathematics and biology.

## What it means

1. **Our original case is real but rare.** "A chart cell differs from the table" is ~1 % of real errors.
   A project that only claims that would solve a marginal problem.
2. **The broader problem is common.** In PRISMM, **1 in 7–8 inconsistencies** found by reviewers requires
   reading the data of a chart; most compare the chart with **a sentence of the text**, or check that the
   chart makes sense. Current models solve PRISMM poorly (27.8–53.9 % according to its authors).
3. **Reading is the shared piece.** All these categories need what we built: reading exact values from the
   chart. What changes is what they are compared with (a table, the text, another chart, common sense).

**Conclusion:** the project holds if its goal moves from "find cells that differ between chart and table"
to **"read the data of scientific charts and check it against the rest of the paper"**. The v1 benchmark
becomes the chart–table part of that task, and benchmark v2 adds the other error kinds.

## A more realistic benchmark

New error kinds, taken from the real cases and generated from the exact DaTikZ data (`src/bench_v2.py`,
`src/claims.py`):

| New error | Based on | How it is generated |
|---|---|---|
| False text claim | `text_claim_vs_chart` (20 cases) | sentences from the data ("A is above B for every x", "the curve peaks at x = 10") and their false version |
| Rank flip | `ranking_chart_vs_table` | two methods swapped in one row of the table |
| Stale table | errata of the "we re-ran the experiment" kind | every cell moved by a few percent |
| Duplicated series | SPOT (copied XRD curve), PRISMM case 297 | one series copied over another |

## Limits of this review

- Labelled by one person from short descriptions; a second annotator and an agreement score are missing.
- PRISMM only holds what reviewers **noticed**: fine numeric errors (5 % on an unlabelled curve) are exactly
  the ones a human misses, so the real rate may be higher.
- SPOT is small and mixes all fields.
- A direct measurement (comparing, in the LaTeX source of arXiv papers, the numbers of pgfplots charts with
  the tables and text of the same paper) is left for future work.
