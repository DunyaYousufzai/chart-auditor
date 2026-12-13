"""All the prompts we want to try, in ONE place.

A "prompt variant" is a small recipe:
  name         short id, used as the file name of the results
  description  one line, so we remember what the idea was
  system       optional "role" message that is put before everything else
  steps        a list of messages we send to the model, one after the other.
               - The FIRST step is sent together with the chart image.
               - If there are several steps, the model answers each one (greedy, no randomness)
                 and its answer is kept in the chat. Only the answer to the LAST step is the
                 final table that we score. Earlier answers are only "thinking notes".

To try a new idea: copy one entry in VARIANTS, change the text, give it a new name. Nothing else to edit.

IMPORTANT: our fine-tuned model was TRAINED with exactly the "baseline" prompt, so it may react
badly to other texts. The base Qwen (not fine-tuned) is the one that should gain the most.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

# The repo folder "src" has the exact prompt that the model was trained with. We re-use it,
# so "baseline" can never drift away from what the repo does.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from readers.prompts import READ_PROMPT  # noqa: E402
# # noqa: E402 is a Python comment that tells code linters (like Flake8 or Ruff) to ignore a specific style warning 
# on that line—specifically, an import statement that is not placed at the very top of the file.


@dataclass
class Variant:
    name: str
    description: str
    steps: list                      # list of strings, last one produces the final table
    system: str = None               # optional system message
    tags: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Building blocks (small texts that we glue together below)
# ---------------------------------------------------------------------------

# Extra rules aimed at the two failures we measured: wrong x labels (40% of our readings)
# and missing rows (rows are missing in 8.5% of cells).
LABEL_RULES = """

Extra rules:
- Copy every x-axis label exactly as it is printed on the chart, character by character. Never shorten, round, translate or invent labels. If the labels are numbers (for example 1000, 5000, 10000), copy every digit.
- Write one row for every printed label (or for every marker or bar if there are no labels). Do not skip any."""

# Step 1 of the "notes first" idea: make the model look at the axes BEFORE it reads any value.
NOTES_PROMPT = """Look at this chart carefully. Do NOT extract the table yet. First write short notes:
1. X-axis: its title, and every printed tick label in order (copy them exactly).
2. Y-axis: its title, the lowest and the highest printed tick, and the step between two ticks.
3. Legend: every entry and how it looks (colour, line style, marker). If there is no legend, say so.
4. How many data points each series has.
Keep the notes short. Plain text only."""

# Step 2 of the "notes first" idea: now extract, and point the model back to its own notes.
USE_NOTES = """Now extract the data table. Use your notes: copy the x labels exactly from note 1, write one row for each point (note 4), and use the y-axis ticks from note 2 to read the values.

"""

# For the "ticks and fractions" idea: read each point RELATIVE to the two nearest ticks.
FRACTION_PROMPT = """For every series and every point, say between which two printed y-axis ticks the point lies, and how far between them (a fraction from 0 to 1, where 0 is the lower tick and 1 is the upper tick).
Write one line per point in this form:
series | x label | lower tick | upper tick | fraction
Plain text only, no table of final values yet."""

FRACTION_TO_TABLE = """Now convert your lines into the final table. For each point: value = lower tick + fraction * (upper tick - lower tick).

"""

# For the "check yourself" idea.
CHECK_PROMPT = """Now check your table against the chart:
1. Are all x labels exactly as printed on the chart?
2. Is any point missing?
3. Is any value clearly wrong when compared with the y-axis?
Output ONLY the corrected, complete table in the same format (no comments)."""


# ---------------------------------------------------------------------------
# The variants
# ---------------------------------------------------------------------------
VARIANTS = {v.name: v for v in [
    Variant(
        name="baseline",
        description="The exact prompt our model was trained with (the repo's READ_PROMPT). Always run this first.",
        steps=[READ_PROMPT],
    ),
    Variant(
        name="careful_role",
        description="Same prompt, plus a system message that tells the model to be careful and never guess.",
        system="You are a careful chart-to-table extraction tool. You never guess: you copy what is printed and you measure what is drawn.",
        steps=[READ_PROMPT],
    ),
    Variant(
        name="labels_exact",
        description="Baseline plus two rules: copy x labels digit by digit, and write one row per label (no skipped rows).",
        steps=[READ_PROMPT + LABEL_RULES],
    ),
    Variant(
        name="notes_then_table",
        description="Two steps: first write notes about axes, ticks, legend and point counts; then extract the table using the notes.",
        steps=[NOTES_PROMPT, USE_NOTES + READ_PROMPT],
        tags=["multi-step"],
    ),
    Variant(
        name="notes_labels",
        description="notes_then_table plus the label rules in the last step (our best guess for a strong combination).",
        steps=[NOTES_PROMPT, USE_NOTES + READ_PROMPT + LABEL_RULES],
        tags=["multi-step"],
    ),
    Variant(
        name="ticks_fraction",
        description="Three steps: notes; then each point as a fraction between two y ticks; then convert to numbers. Targets axis calibration errors.",
        steps=[NOTES_PROMPT, FRACTION_PROMPT, FRACTION_TO_TABLE + READ_PROMPT],
        tags=["multi-step"],
    ),
    Variant(
        name="self_check",
        description="Two steps: write the table, then look at the chart again and correct labels, missing points and wrong values.",
        steps=[READ_PROMPT, CHECK_PROMPT],
        tags=["multi-step"],
    ),
]}


def get_variants(names):
    """names: list of variant names, or ['all']. Returns a list of Variant objects."""
    if names == ["all"]:
        return list(VARIANTS.values())
    missing = [n for n in names if n not in VARIANTS]
    if missing:
        raise SystemExit(f"unknown prompt(s) {missing}. Available: {list(VARIANTS)}")
    return [VARIANTS[n] for n in names]


if __name__ == "__main__":
    # `python prompts.py` prints every variant, so you can read them without opening the code.
    for v in VARIANTS.values():
        print(f"\n===== {v.name}  ({len(v.steps)} step{'s' if len(v.steps) > 1 else ''}) =====\n{v.description}")
        if v.system:
            print(f"[system] {v.system}")
        for i, s in enumerate(v.steps, 1):
            print(f"--- step {i} ---\n{s}")
