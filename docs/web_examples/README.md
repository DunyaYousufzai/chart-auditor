# Files to try the web page

A real chart from the test set (arXiv 2404.05892, chart `arxiv_datikz_00005_056319`), which our GRPO model reads
correctly (all 18 values within 5 %).

**Option "Image + CSV"**

| Upload | Expected answer |
|---|---|
| `memory_chart.png` + `memory_table.csv` | Match |
| `memory_chart.png` + `memory_table_wrong.csv` (Mamba at 8192 changed from 13.9 to 16.9) | Possible mismatch at 8192 / Mamba |
| `memory_chart.png` + the sentences of `memory_sentences.txt` (no table needed) | see below |

Paste `memory_sentences.txt` in the "Sentences" box (one per line). With the GRPO model's reading:

| Sentence | True? | Answer |
|---|---|---|
| Mamba is above Finch for every sequence length | yes | Chart agrees |
| Flash Attention v2 is higher than Mamba at 16384 | yes | Chart agrees |
| At 8192, Finch uses 11.8 GB | yes | Chart agrees |
| Finch increases as sequence length grows | yes | Chart agrees |
| At 4096, Mamba is 9.5 | no (6.9) | Chart disagrees |
| Finch is above Flash Attention v2 for every sequence length | no | Chart disagrees |
| Mamba is highest at 2048 | no (16384) | Chart disagrees |

**Option "LaTeX file"**: upload `backend/app/samples/sample_paper.tex` (or press the demo button). It has two
charts; the second one's table was changed on purpose, so the exact check finds a mismatch. Sentences can be added
for each chart, e.g. "Swin is highest on ImageNet".
