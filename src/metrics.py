"""Measures for the chart auditor. Small, and simple."""
import csv
import io


def parse_table(text):
    """Turn CSV text into {label: number}. A header line is skipped."""
    table = {}
    for row in csv.reader(io.StringIO(text.strip())):
        if len(row) < 2:
            continue
        label = row[0].strip()
        raw = row[1].strip().replace("%", "")
        try:
            value = float(raw)
        except ValueError:
            continue  # the header line, or something that is not a number
        table[label] = value
    return table


def relative_error(c, t):
    """|c - t| / |t|.  c = value from the chart, t = value in the table."""
    if t == 0:
        return abs(c - t)  # cannot divide by zero
    return abs(c - t) / abs(t)


def relaxed_correct(c, t, tol=0.05):
    """True if the chart value is within tol (5%) of the true value."""
    return relative_error(c, t) <= tol


def table_scores(pred, true, tol=0.05):
    """Score a table that the model wrote (pred) against the true table.

    pred, true: dictionaries like {"Spain": 32242.0, ...}
    """
    n = len(true)
    found = [label for label in true if label in pred]
    errors = [relative_error(pred[label], true[label]) for label in found]
    correct = sum(e <= tol for e in errors)
    return {
        "n": n,
        "coverage": len(found) / n if n else 0.0,           # labels the model found
        "relaxed_acc": correct / n if n else 0.0,           # missing label = wrong
        "mean_rel_err": sum(errors) / len(errors) if errors else None,
    }


def precision_recall_f1(tp, fp, fn):
    """tp = true flags, fp = false alarms, fn = missed mismatches."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1