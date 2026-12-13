# Prompt results (test split)

All numbers are % of true cells. `ok` = reading within 5% (fair scorer: names ignored). `+/-` columns compare with the `baseline` prompt of the SAME model: difference in points and a 95% range (if the range includes 0, we cannot say the prompt really helps).

## Overall

| run | charts | ok % | vs baseline | value wrong | row missing | series missing | unparsed | rows right | series right | x labels wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| ours/baseline | 200 | 74.0 |  | 15.3 | 7.7 | 3.0 | 0.0 | 82 | 87 | 38 |
| ours/labels_exact | 200 | 73.3 | -0.7 [-2.1, +0.6] | 16.3 | 7.5 | 2.8 | 0.0 | 82 | 87 | 38 |
| ours/ticks_fraction | 200 | 64.4 | -9.6 [-13.8, -5.8] | 19.0 | 12.5 | 2.3 | 1.8 | 76 | 88 | 44 |
| ref/claude_stored(1) | 200 | 95.3 |  | 1.8 | 2.2 | 0.7 | 0.0 | 92 | 90 | 14 |
| ref/ours_stored(9) | 200 | 74.7 |  | 14.0 | 8.5 | 2.8 | 0.0 | 81 | 88 | 39 |
| ref/base8b_stored(9) | 200 | 62.3 |  | 20.4 | 15.6 | 1.7 | 0.0 | 72 | 84 | 47 |
| ref/base4b_stored(9) | 200 | 54.2 |  | 23.4 | 19.8 | 2.4 | 0.1 | 64 | 72 | 53 |

## `ok %` by chart group

| run | bars | lines | numbers printed | no numbers | 11+ points | 3-4 series |
|---|---|---|---|---|---|---|
| ours/baseline | 83.4 | 70.5 | 86.4 | 71.5 | 60.3 | 67.1 |
| ours/labels_exact | 83.8 | 69.4 | 86.4 | 70.7 | 58.6 | 66.2 |
| ours/ticks_fraction | 80.7 | 58.4 | 82.1 | 60.8 | 43.3 | 59.3 |
| ref/claude_stored(1) | 93.6 | 95.9 | 91.7 | 96.0 | 93.8 | 92.7 |
| ref/ours_stored(9) | 83.8 | 71.3 | 84.9 | 72.6 | 60.6 | 68.1 |
| ref/base8b_stored(9) | 71.3 | 59.0 | 79.2 | 58.9 | 38.9 | 59.5 |
| ref/base4b_stored(9) | 62.0 | 51.4 | 66.5 | 51.7 | 39.7 | 48.9 |
