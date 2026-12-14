"""How good is our reader? Numbers shown next to every result.

Source: our own test of 200 real charts from arXiv papers (frontier_eval/), scored with the fair scorer
(prompt_engineering/fair_scorer.py, rl/reward.py): share of table cells whose value the reader got
within 5% of the truth. Ours = final model (GRPO step 100, bill1bch/chart-auditor-model:grpo-step100), 9 readings,
median; readings rl/results/grpo_run1/qwen4b_grpo_step100_colab_test.jsonl, scored with rl/eval_model.py.
Before GRPO it was 74.5 / 83.8 / 71.0. Claude Opus 5.5 = one reading.
"""

OURS = {"all": 77.4, "bars": 84.2, "lines": 74.9}
CLAUDE = {"all": 95.1, "bars": 93.6, "lines": 95.7}


def evaluation(chart_type=None):
    """The note for the page. chart_type: 'line', 'v_bar', 'h_bar' or None (unknown)."""
    key = "lines" if chart_type == "line" else "bars" if chart_type in ("v_bar", "h_bar") else "all"
    label = {"all": "all charts", "bars": "bar charts", "lines": "line charts"}[key]
    ours, big = OURS[key], CLAUDE[key]
    return {
        "group": label, "ours": ours, "larger": big, "gap": round(big - ours, 1), "charts": 200, "tolerance": 5,
        "text": (f"On our test of 200 real paper charts ({label}), our small model read {ours:.1f}% of the values "
                 f"within 5%. A large model such as Claude Opus 5.5 read {big:.1f}%, about {big - ours:.0f} points "
                 f"more. Use our reader as a fast, free, private first check; for important charts confirm by hand."),
    }
