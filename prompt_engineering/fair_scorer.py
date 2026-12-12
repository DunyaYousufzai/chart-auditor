"""A fair way to score a chart reading against the true table.

Why do we need our own scorer?
  The repo's scorer finds rows and series by their NAME. But a model may write the legend name
  ("Hermit") where the true table says "series_1", or list the bars top-to-bottom while the truth
  is bottom-to-top. Then the scorer says "missing" although the numbers are perfect.
  This scorer only cares about the NUMBERS:
    - If the model wrote the same number of rows as the truth, rows are matched by position
      (we try the normal order and the reversed order and keep the better one).
    - If the number of rows differs, rows are matched by their x value (if numeric) or by name.
    - Series are matched with the best possible assignment (any column of the model may match
      any true series).
  The same rule is used for every model, so the comparison is fair.

Each true cell gets ONE of these outcomes:
  ok              the model's number is within 5% (same tolerance as the repo)
  value_wrong     the cell exists but the number is more than 5% off
  row_missing     the model has no row for this x position
  series_missing  the model has fewer series than the truth
  unparsed        the model's text could not be read as a table at all
"""
import itertools
from collections import Counter

TOLERANCE = 0.05          # 5% of the value (but never stricter than 5% of the biggest value in the chart)


def to_number(text):
    """'1,000' -> 1000.0; anything that is not a number -> None."""
    try:
        return float(str(text).replace(",", "").strip())
    except ValueError:
        return None


def row_candidates(read_rows, true_rows):
    """Return a list of possible matchings. Each matching is a list: for every TRUE row, the index of
    the model's row (or None)."""
    n_true, n_read = len(true_rows), len(read_rows)
    if n_read == n_true:
        # same length: assume the same rows, in normal or in reversed order
        return [list(range(n_true)), list(range(n_true - 1, -1, -1))]
    # different length: match by x value if everything is numeric, else by name
    tx = [to_number(x) for x in true_rows]
    rx = [to_number(x) for x in read_rows]
    all_numeric = all(v is not None for v in tx) and all(v is not None for v in rx)
    matching = []
    for i, name in enumerate(true_rows):
        j = None
        if all_numeric:
            span = (max(tx) - min(tx)) or 1.0
            dist, k = min((abs(rx[k] - tx[i]), k) for k in range(n_read))
            if dist <= 0.03 * span:       # close enough to count as the same x position
                j = k
        elif name in read_rows:
            j = read_rows.index(name)
        matching.append(j)
    return [matching]


def score_cells(read, true):
    """Score one reading. `read` and `true` are tables.Table objects (read may be None).
    Returns a Counter with the outcome of every true cell."""
    true_cells = true.cells()                       # {(row, series): number}
    if read is None or not read.rows or not read.series:
        return Counter(unparsed=len(true_cells))
    read_cells = read.cells()
    biggest = max(abs(v) for v in true_cells.values()) or 1.0
    best = None
    for rows_map in row_candidates(read.rows, true.rows):
        # every way to assign the model's series to the true series (or to nothing)
        options = list(range(len(read.series))) + [None] * len(true.series)
        seen = set()
        for assign in itertools.permutations(options, len(true.series)):
            if assign in seen:
                continue
            seen.add(assign)
            used = [a for a in assign if a is not None]
            if len(used) != len(set(used)):         # one model column cannot serve two true series
                continue
            c = Counter()
            for si, s in enumerate(true.series):
                for ri, r in enumerate(true.rows):
                    if (r, s) not in true_cells:
                        continue
                    want = true_cells[(r, s)]
                    j, col = rows_map[ri], assign[si]
                    if col is None:
                        c["series_missing"] += 1
                        continue
                    got = None if j is None else read_cells.get((read.rows[j], read.series[col]))
                    if got is None:
                        c["row_missing"] += 1
                        continue
                    gap = abs(got - want) / max(abs(want), TOLERANCE * biggest)
                    c["ok" if gap <= TOLERANCE else "value_wrong"] += 1
            if best is None or c["ok"] > best["ok"]:
                best = c
    return best


def x_labels_wrong(read, true):
    """True if the chart has numeric x labels and the model wrote different ones (different count or value).
    This is the 'wrote 100, 500, 1000 instead of 1000, 5000, 10000' problem."""
    tx = [to_number(x) for x in true.rows]
    if any(v is None for v in tx):
        return None                                  # not applicable: labels are words
    if read is None:
        return True
    rx = [to_number(x) for x in read.rows]
    if len(rx) != len(tx) or any(v is None for v in rx):
        return True
    return any(abs(a - b) > 0.02 * max(abs(b), 1e-9) + 1e-9 for a, b in zip(rx, tx))
