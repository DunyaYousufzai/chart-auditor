"""The reward: how good is one chart reading? A number between 0 and 1.

In RL ("reinforcement learning") the model writes an answer, we give the answer a score (the
"reward"), and the model is nudged to write more of the answers that got a high score.
Here the score is easy to compute, because for every training chart we know the TRUE table.

The score of one reading is built from three simple parts:
  credit   For every true cell: 1.0 if the model's number is within 5% (same tolerance as the repo),
           then it falls slowly to 0 at 30% off. (So "nearly right" is better than "very wrong".)
           A cell the model did not write at all gets 0.
  x_ok     1 if the x labels are right (e.g. 1000, 5000, 10000), else 0. If the labels are words, 1.
  shape_ok 1 if the model wrote the right number of rows AND the right number of series, else 0.
  reward = credit * (0.70 + 0.15 * x_ok + 0.15 * shape_ok)
So a reading with wrong numbers gets about 0 even if its shape is right (nothing to cheat with).

Like the fair scorer, this ignores the NAMES of rows and series and only looks at the numbers
(a model may write the legend name where the truth says "series_1").

Run `python rl/test_reward.py` to check this file.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

# make the repo's src/ folder importable (we need tables.parse_model_output)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tables import parse_model_output  # noqa: E402

TOL = 0.05        # a cell is "ok" when it is within 5% (same as the repo)
SOFT_END = 0.30   # the partial credit reaches 0 when the cell is 30% off


def to_number(text):
    """'1,000' -> 1000.0; anything that is not a number -> None."""
    try:
        return float(str(text).replace(",", "").strip())
    except ValueError:
        return None


def row_candidates(read_rows, true_rows):
    """Possible ways to match the model's rows to the true rows.
    Each way is a list: for every TRUE row, the index of the model's row (or None)."""
    n_true, n_read = len(true_rows), len(read_rows)
    # same number of rows: assume the same rows, in normal order or in reversed order
    if n_read == n_true:
        return [list(range(n_true)), list(range(n_true - 1, -1, -1))]
    # different number of rows: match by x value if all labels are numbers, otherwise by name
    tx = [to_number(x) for x in true_rows]
    rx = [to_number(x) for x in read_rows]
    all_numeric = all(v is not None for v in tx) and all(v is not None for v in rx) and n_read > 0
    matching = []
    for i, name in enumerate(true_rows):
        j = None
        if all_numeric:
            span = (max(tx) - min(tx)) or 1.0
            dist, k = min((abs(rx[k] - tx[i]), k) for k in range(n_read))
            if dist <= 0.03 * span:          # close enough to count as the same x position
                j = k
        elif name in read_rows:
            j = read_rows.index(name)
        matching.append(j)
    return [matching]


def cell_credit(got, want, biggest, soft):
    """Score of one cell. soft=False -> 1 or 0 (is it within 5%?). soft=True -> partial credit."""
    gap = abs(got - want) / max(abs(want), TOL * biggest)   # relative error (never stricter than 5% of the chart's max)
    if gap <= TOL:
        return 1.0
    if not soft:
        return 0.0
    return max(0.0, 1.0 - (gap - TOL) / (SOFT_END - TOL))


def score_table(read, true, soft=True):
    """Compare a reading (tables.Table or None) with the true Table.
    Returns {"credit": mean cell credit, "ok": share of cells within 5%, "counts": Counter of outcomes}.
    Outcomes: ok, value_wrong, row_missing, series_missing, unparsed (the same words as the fair scorer)."""
    # truth cells by POSITION {(row number, series number): number}; (names can repeat, e.g. x = 11, 11, 12)
    true_cells = {(ri, si): v for ri, vals in enumerate(true.values) for si, v in enumerate(vals) if v is not None}
    n_cells = len(true_cells)
    if n_cells == 0:
        return {"credit": 0.0, "ok": 0.0, "counts": Counter()}
    if read is None or not read.rows or not read.series:
        return {"credit": 0.0, "ok": 0.0, "counts": Counter(unparsed=n_cells)}
    biggest = max(abs(v) for v in true_cells.values()) or 1.0   # biggest true value in the chart
    best = None
    for rows_map in row_candidates(read.rows, true.rows):
        S, C = len(true.series), len(read.series)
        # score[s, c] = total credit we get if model column c is used for true series s
        score = np.zeros((S, C))
        for si in range(S):
            for c in range(C):
                for ri in range(len(true.rows)):
                    if (ri, si) not in true_cells:
                        continue
                    j = rows_map[ri]
                    got = None if j is None else read.values[j][c]
                    if got is None:
                        continue                         # row missing: no credit
                    score[si, c] += cell_credit(got, true_cells[(ri, si)], biggest, soft)
        # best way to pair true series with model columns (each column used at most once)
        rows_idx, cols_idx = linear_sum_assignment(-score)
        total = float(score[rows_idx, cols_idx].sum())
        if best is None or total > best[0]:
            best = (total, rows_map, dict(zip(rows_idx.tolist(), cols_idx.tolist())))
    total, rows_map, assign = best
    # now count what happened to every true cell (always with the strict 5% rule)
    counts = Counter()
    for si in range(len(true.series)):
        for ri in range(len(true.rows)):
            if (ri, si) not in true_cells:
                continue
            if si not in assign:
                counts["series_missing"] += 1
                continue
            j = rows_map[ri]
            got = None if j is None else read.values[j][assign[si]]
            if got is None:
                counts["row_missing"] += 1
            else:
                ok = cell_credit(got, true_cells[(ri, si)], biggest, False) == 1.0
                counts["ok" if ok else "value_wrong"] += 1
    # in strict mode "total" is the number of ok cells; in soft mode it is the credit
    return {"credit": total / n_cells if soft else counts["ok"] / n_cells,
            "ok": counts["ok"] / n_cells, "counts": counts}


def x_labels_ok(read, true):
    """True if the x labels are right. Labels that are words are not checked (always True).
    This catches 'wrote 100, 500, 1000 instead of 1000, 5000, 10000'."""
    tx = [to_number(x) for x in true.rows]
    if any(v is None for v in tx):
        return True                                       # words, not numbers: not checked
    if read is None:
        return False
    rx = [to_number(x) for x in read.rows]
    if len(rx) != len(tx) or any(v is None for v in rx):
        return False
    def same(a_list, b_list):
        return all(abs(a - b) <= 0.02 * max(abs(b), 1e-9) + 1e-9 for a, b in zip(a_list, b_list))
    # bars may be listed top-to-bottom or bottom-to-top, so the reversed order is accepted as well
    return same(rx, tx) or same(rx[::-1], tx)


def reward_from_table(read, true):
    """Reward of an already parsed reading. Returns a dict; the key "reward" is the number to learn from."""
    sc = score_table(read, true, soft=True)
    xok = x_labels_ok(read, true)
    shape = read is not None and len(read.rows) == len(true.rows) and len(read.series) == len(true.series)
    reward = sc["credit"] * (0.70 + 0.15 * xok + 0.15 * shape)
    return {"reward": reward, "credit": sc["credit"], "ok": sc["ok"], "x_ok": float(xok),
            "shape_ok": float(shape), "parsed": read is not None, "counts": sc["counts"]}


def reward_from_text(text, true):
    """Reward of the raw text the model wrote (we parse it with the repo's own parser)."""
    return reward_from_table(parse_model_output(text), true)
