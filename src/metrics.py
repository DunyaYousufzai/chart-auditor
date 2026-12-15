"""Scores for the two questions of the project.

1. How well does the reader read a chart?   (reading_scores)
   - cell_acc@5%   share of true cells read within 5% (after aligning labels)
   - mean_rel_err  mean relative error of the aligned cells
   - coverage      share of true cells the reader found at all
   - rnss          Relative Number Set Similarity (ChartQA / Pix2Struct metric):
                   ignores labels, matches the numbers one-to-one, 1 = perfect
2. How well are mismatches found?           (detection_scores)
   - precision, recall, F1 of "mismatch", over the examples where the tool decided
   - not_sure_rate share of "not sure" answers
   - strict_*      the same, counting "not sure" as a flag (it is sent to a person)
"""

# defaultdict creates dictionaries that automatically assign a default value when a key does not exist.
from collections import defaultdict

# Imports functions and constants from checker.py.
# X_TOL: tolerance used when comparing row/category labels.
# align: matches corresponding cells between predicted and true tables.
# orient: checks and corrects table orientation (rows and columns).
from checker import X_TOL, align, orient


# Calculates RNSS (Relative Normalized Similarity Score).
# pred_vals = numerical values predicted by the model.
# true_vals = actual correct numerical values.
# Returns a score between 0 and 1, where 1 means a perfect match.
def rnss(pred_vals, true_vals):

    # Tries to import an algorithm that finds the best matching between two sets of values.
    try:
        from scipy.optimize import linear_sum_assignment

    # If SciPy is unavailable, uses a simpler greedy matching approach instead.
    except ImportError:  # small fallback: greedy matching
        linear_sum_assignment = None

    # If either list is empty, returns 0 because there is nothing meaningful to compare.
    if not pred_vals or not true_vals:
        return 0.0

    # Calculates the relative difference between one predicted value and one true value.
    def cost(p, t):

        # Divides the absolute difference by the true value.
        # max(..., 1e-9) prevents division by zero.
        # min(1.0, ...) limits the maximum error to 1 (100%).
        return min(1.0, abs(p - t) / max(abs(t), 1e-9))

    # Uses greedy matching if SciPy is unavailable.
    if linear_sum_assignment is None:

        # Creates a copy of predicted values and initializes the total error.
        left, total = list(pred_vals), 0.0

        # Goes through each true value and tries to find its closest prediction.
        for t in true_vals:

            # If no predictions remain, counts this true value as a complete error.
            if not left:
                total += 1
                continue

            # Finds the predicted value with the smallest relative error.
            i = min(range(len(left)), key=lambda i: cost(left[i], t))

            # Adds the matching error and removes that prediction so it cannot be reused.
            total += cost(left.pop(i), t)

        # Converts the total matching error into a similarity score.
        # Unmatched predictions are also penalized.
        return 1 - (total + len(left)) / max(len(pred_vals), len(true_vals))

    # Imports NumPy to create and process numerical arrays.
    import numpy as np

    # Creates a cost matrix.
    # Each cell represents the relative error between one prediction and one true value.
    # Rows represent predictions and columns represent true values.
    m = np.array([[cost(p, t) for t in true_vals] for p in pred_vals])

    # Finds the globally optimal matching with the smallest total cost.
    # r contains matched prediction indices.
    # c contains their corresponding true-value indices.
    r, c = linear_sum_assignment(m)

    # Calculates the final similarity score.
    # Penalizes both matching errors and differences in the number of values.
    # float() converts the result into a standard Python float.
    return float(1 - (m[r, c].sum() + abs(len(pred_vals) - len(true_vals))) /
                 max(len(pred_vals), len(true_vals)))


# Evaluates how accurately the model extracted a table from an image.
# pred = predicted table from the model.
# true = correct reference table.
# tol = maximum relative error allowed for a cell to count as correct (default 5%).
def reading_scores(pred, true, tol=0.05):
    """pred, true: tables.Table (pred may be None)."""

    # Converts the correct table into a dictionary of {(row, series): value}.
    tc = true.cells()

    # If the model failed to produce a table, returns zero accuracy and coverage.
    if pred is None:
        return {"cell_acc": 0.0, "mean_rel_err": 1.0, "coverage": 0.0, "rnss": 0.0, "parsed": 0}

    # Corrects the predicted table orientation if rows and columns are switched.
    # X_TOL controls the tolerance used when comparing category labels.
    pred = orient(pred, true, X_TOL)

    # Converts the predicted table into a dictionary of cell coordinates and values.
    pc = pred.cells()

    # Matches corresponding cells between the predicted and correct tables.
    # x_tol controls label matching tolerance.
    # by_value=True allows the evaluator to consider numerical values when aligning cells.
    pairs, _, _ = align(pred, true, x_tol=X_TOL, by_value=True)  # evaluator v2

    # Keeps only matched cells that actually exist in both tables.
    pairs = [(a, b) for a, b in pairs if a in pc and b in tc]

    # Calculates the relative error for every matched cell.
    # An error of 0 means a perfect match.
    # An error of 0.05 means a 5% difference.
    # min(1.0, ...) limits the maximum error to 100%.
    errs = [min(1.0, abs(pc[a] - tc[b]) / max(abs(tc[b]), 1e-9)) for a, b in pairs]

    # Gets the total number of reference cells.
    # max(1, ...) prevents division by zero.
    n = max(1, len(tc))

    # Returns all table-reading evaluation metrics.
    return {

        # Percentage of reference cells that were correctly predicted within the allowed tolerance.
        # Missing cells are not counted as correct because the denominator is all true cells.
        "cell_acc": sum(e <= tol for e in errs) / n,

        # Average relative error across all reference cells.
        # Missing cells count as 100% error.
        "mean_rel_err": (sum(errs) + (len(tc) - len(errs))) / n,  # missing cells count as 100% error

        # Measures how many reference cells were successfully matched.
        # 1.0 means all reference cells were covered.
        "coverage": len(errs) / n,

        # Compares all predicted numerical values with all true numerical values.
        # This score does not require matching the same row/column positions.
        "rnss": rnss(list(pc.values()), list(tc.values())),

        # Indicates that a table was successfully parsed.
        "parsed": 1,
    }


# Calculates the average of each metric across multiple evaluation results.
# rows is a list of dictionaries containing metrics from different examples.
def mean_dict(rows):

    # Returns an empty dictionary if there are no results.
    if not rows:
        return {}

    # Gets the metric names from the first result.
    keys = rows[0].keys()

    # Calculates the average value of each metric across all results.
    return {k: sum(r[k] for r in rows) / len(rows) for k in keys}


# Evaluates how well the model detects mismatches between tables.
# labels = actual answers (ground truth).
# verdicts = model predictions.
# Possible labels: match or mismatch.
# Possible verdicts: match, mismatch or not_sure.
def detection_scores(labels, verdicts):
    """labels: 'match'/'mismatch'; verdicts: 'match'/'mismatch'/'not_sure'."""

    # Initializes counters for classification results.
    # tp = true positives: correctly detected mismatches.
    # fp = false positives: incorrectly detected mismatches.
    # fn = false negatives: missed mismatches.
    # tn = true negatives: correctly identified matches.
    # ns = number of uncertain predictions.
    tp = fp = fn = tn = ns = 0

    # Additional counters for strict evaluation.
    stp = sfp = sfn = 0

    # Compares each actual label with its corresponding model prediction.
    for y, v in zip(labels, verdicts):

        # Determines whether the actual answer is a mismatch.
        pos = y == "mismatch"

        # If the model is uncertain, increases the not-sure counter.
        if v == "not_sure":
            ns += 1

        # If the model predicts a mismatch, checks whether it is correct.
        elif v == "mismatch":
            tp += pos
            fp += not pos

        # Otherwise, the model predicts a match.
        else:
            fn += pos
            tn += not pos

        # Strict evaluation treats both mismatch and not_sure as potential mismatch warnings.
        flag = v in ("mismatch", "not_sure")

        # Counts correctly flagged actual mismatches.
        stp += flag and pos

        # Counts correctly flagged actual matches as false positives.
        sfp += flag and not pos

        # Counts actual mismatches that were not flagged.
        sfn += (not flag) and pos

    # Calculates precision, recall and F1-score from the classification counters.
    def prf(tp, fp, fn):

        # Precision: out of all predicted mismatches, how many were actually mismatches?
        p = tp / (tp + fp) if tp + fp else 0.0

        # Recall: out of all actual mismatches, how many did the model detect?
        r = tp / (tp + fn) if tp + fn else 0.0

        # F1: combines precision and recall into one balanced score.
        f = 2 * p * r / (p + r) if p + r else 0.0

        # Returns all three metrics.
        return p, r, f

    # Calculates the normal precision, recall and F1-score.
    p, r, f = prf(tp, fp, fn)

    # Calculates strict precision, recall and F1-score.
    # Here, not_sure is also considered a warning that a mismatch may exist.
    sp, sr, sf = prf(stp, sfp, sfn)

    # Gets the total number of evaluated examples.
    n = len(labels)

    # Returns the detection evaluation metrics.
    return {

        # Number of evaluated examples.
        "n": n,

        # Normal precision: reliability of mismatch predictions.
        "precision": p,

        # Normal recall: percentage of actual mismatches detected.
        "recall": r,

        # Normal F1-score: balance between precision and recall.
        "f1": f,

        # Percentage of predictions where the model answered not_sure.
        "not_sure_rate": ns / max(1, n),

        # Strict precision: reliability when not_sure is also treated as a warning.
        "strict_precision": sp,

        # Strict recall: percentage of mismatches detected or flagged as uncertain.
        "strict_recall": sr,

        # Strict F1-score: balance between strict precision and strict recall.
        "strict_f1": sf,

        # Accuracy: percentage of all examples classified correctly.
        "accuracy": (tp + tn) / max(1, n)
    }


# Calculates mismatch recall separately for different groups.
# groups = group assigned to each example, e.g. change size or mismatch type.
# labels = actual answers.
# verdicts = model predictions.
def recall_by(groups, labels, verdicts):
    """Recall of mismatches split by a group (e.g. size of change or kind)."""

    # Creates two dictionaries that automatically start at zero for new groups.
    # hit = number of correctly detected mismatches in each group.
    # tot = total number of actual mismatches in each group.
    hit, tot = defaultdict(int), defaultdict(int)

    # Goes through each example, its group, actual answer and model prediction.
    for g, y, v in zip(groups, labels, verdicts):

        # Ignores examples that are not actual mismatches.
        if y != "mismatch":
            continue

        # Counts the actual mismatches in this group.
        tot[g] += 1

        # Counts correctly detected mismatches in this group.
        hit[g] += v == "mismatch"

    # Calculates recall for each group.
    # round(..., 3) keeps three decimal places.
    # sorted(..., key=str) sorts group names consistently, even if they have different types.
    return {g: round(hit[g] / tot[g], 3) for g in sorted(tot, key=str)}
