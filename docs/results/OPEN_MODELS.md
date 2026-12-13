# Comparison with Other Open Models

> **December 2026:** the numbers on this page were computed with evaluator v1. The JSON files next to it now hold the evaluator v2 numbers; [`EVALUATOR_V2.md`](EVALUATOR_V2.md) explains the change and lists old and new values, and `report/report_v2.pdf` uses the new ones.

Same 987 paper charts (DaTikZ test, 1260 px), same checker, tolerance selected on val. Only
who reads the chart changes. Benchmark v2 (`bench_v2.py`): "balanced" = average between accepting what
is correct and detecting each type of error; false alarms are the part of what is correct that is
marked as an error.

| Reader | Size | Readings | Cells ±5% | v2 table: balanced | v2 table: false alarms | v2 statements: balanced | v2 statements: false alarms |
|---|---|---|---|---|---|---|---|
| Oracle (real data) | — | — | 100% | 0.984 | 0% | 1.000 | 0% |
| **Qwen3-VL-4B + our LoRA** | 4B | 9 | **69.0%** | **0.682** | **49%** | **0.788** | **25%** |
| Qwen3-VL-8B base (FP8) | 8B | 9 | 59.8% | 0.620 | 58% | 0.727 | 31% |
| Qwen3-VL-4B base | 4B | 9 | 51.9% | 0.571 | 64% | 0.675 | 37% |
| Qwen3-VL-2B base | 2B | 9 | 40.7% | 0.498 | 76% | 0.597 | 45% |
| DePlot (chart → table) | 0.3B | 1 | 44.3% | 0.522 | 72% | 0.502 | 53% |
| ChartGemma | 3B | 1 | 31.9% | 0.400 | 78% | 0.388 | 64% |
| UniChart (chart → table) | 0.3B | 1 | 24.5% | 0.338 | 88% | 0.298 | 72% |

- **The tools that already exist for converting charts into tables (DePlot, UniChart, ChartGemma) read paper charts poorly**: they were trained on web charts. It is the same domain problem as with the base Qwen.
- **Adaptation matters more than size**: our adapted 4B reads 9 points better than the unadapted 8B (69.0% versus 59.8%) and wins in both parts of v2.
- **LoRA also improves text statements** (0.675 → 0.788) without having been trained for that: it improves reading, and reading is useful for any verification.
- TinyChart is not included: it requires the code from its own repository. ChartGemma does not document a table prompt; we used the only one of four tested that returned tables.
- In v1, DePlot has an F1 (0.765) almost equal to ours despite reading much worse, because F1 rewards marking everything as an error. That is why v2 uses the balanced metric.

Results: `v2_json/v2_<model>_full.json` (987 charts) and `_sub.json` (the 200 used in the comparison with frontier models), readings and v1 in `oracle_json/`.