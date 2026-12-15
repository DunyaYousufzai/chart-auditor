"""Combine N readings of the same chart into one table plus an uncertainty per cell.

Each reading is a tables.Table (or None if the model wrote nothing usable).
Readings may disagree on labels ("ResNet" vs "Resnet") or on the number of rows,
so we first align every reading to a reference reading, then take per cell:
  value  = median of the N values
  spread = standard deviation of the N values (absolute units; checker makes it relative)
"""

import statistics  # Provides statistical calculations such as median and population standard deviation.
from collections import Counter  # Counts how often each item appears in a collection.

from checker import match_names, orient  # Imports helpers to match row/column names and align table orientation.
from tables import Table  # Imports the Table data structure.


def _reference(readings):
    """The reading whose shape (rows x series) is the most common; ties -> first."""
    # Count how often each table shape appears.
    # A shape is represented by (number of rows, number of series/columns).
    shapes = Counter((len(r.rows), len(r.series)) for r in readings)

    # Find the most common shape.
    # most_common(1) returns a list containing the most frequent shape and its count.
    # If multiple shapes tie, Counter keeps the first encountered shape.
    shape = shapes.most_common(1)[0][0]

    # Return the first reading whose shape matches the most common shape.
    # This table will be used as the reference for combining all readings.
    return next(r for r in readings if (len(r.rows), len(r.series)) == shape)


def combine(readings):
    """Return (median_table, spread, info). median_table is None if no reading is usable."""
    # Keep only readings that:
    # - are not None,
    # - contain at least one row,
    # - contain at least one series/column.
    ok = [r for r in readings if r is not None and r.rows and r.series]

    # Store basic information about the input readings.
    # n is the total number supplied; n_ok is the number considered usable.
    info = {"n": len(readings), "n_ok": len(ok)}

    # If there are no usable readings, return no table, an empty spread dictionary,
    # and the information dictionary.
    if not ok:
        return None, {}, info

    # Select the most common table shape as the reference structure.
    ref = _reference(ok)

    # Create a dictionary entry for every reference table cell.
    # Each entry starts with an empty list that will collect values from readings.
    # Keys are (row_name, series_name) pairs.
    collected = {(r, s): [] for r in ref.rows for s in ref.series}

    # Process each usable reading one at a time.
    for rd in ok:
        # Reorient the current reading to match the reference table's orientation.
        # This handles cases where rows and columns have been swapped.
        rd = orient(rd, ref)

        # Match the current reading's row names to the reference row names.
        # The result maps names from the current reading to corresponding reference names.
        rows = match_names(rd.rows, ref.rows)

        # If no row names matched, but both tables have the same number of rows,
        # fall back to matching rows by their positions.
        if not rows and len(rd.rows) == len(ref.rows):
            rows = dict(zip(rd.rows, ref.rows))

        # Match the current reading's series/column names to the reference names.
        cols = match_names(rd.series, ref.series)

        # If some columns did not match, but both tables have the same number of columns,
        # fall back to matching columns by their positions.
        if len(cols) < len(ref.series) and len(rd.series) == len(ref.series):
            cols = dict(zip(rd.series, ref.series))

        # Convert the current table into a dictionary of cell values.
        # Each key is (row_name, series_name), and each value is the cell's number.
        cells = rd.cells()

        # Go through every cell in the current reading.
        for (r, s), v in cells.items():
            # Translate the current row and column names into reference names.
            # If a name has no match, .get() returns None.
            key = (rows.get(r), cols.get(s))

            # Only collect values that correspond to a valid reference table cell.
            if key in collected:
                collected[key].append(v)

    # Prepare the final table values and a dictionary for measuring variation.
    values, spread = [], {}

    # Build the combined table one row at a time, using the reference row order.
    for r in ref.rows:
        row = []

        # Process every series/column in the reference table.
        for s in ref.series:
            # Retrieve all collected values for this particular cell.
            vs = collected[(r, s)]

            # If at least one reading provided a value for this cell:
            if vs:
                # Use the median as the combined value.
                # The median is less sensitive to unusually high or low readings than the mean.
                row.append(statistics.median(vs))

                # Calculate population standard deviation to measure variation.
                # If only one value exists, its spread is defined as zero.
                spread[(r, s)] = statistics.pstdev(vs) if len(vs) > 1 else 0.0
            else:
                # If no reading provided a value for this cell, store None.
                row.append(None)

        # Add the completed row to the final table values.
        values.append(row)

    # Create a new Table using the reference table's labels and the calculated median values.
    # Return the combined table, per-cell spread, and information about the readings.
    return Table(ref.x_name, list(ref.series), list(ref.rows), values), spread, info


def is_stable(prev, cur, eps=0.01):
    """True when the median table barely moved after adding readings (for early stopping)."""
    # Cannot compare tables if either the previous or current table is missing.
    if prev is None or cur is None:
        return False

    # Convert both tables into dictionaries of cell values.
    a, b = prev.cells(), cur.cells()

    # If the tables have different cell coordinates, they cannot be compared directly.
    if a.keys() != b.keys():
        return False

    # Check every cell to see whether its value changed by no more than the tolerance.
    # eps is the relative change tolerance (default 0.01 = 1%).
    # max(abs(a[k]), 1e-9) prevents division by zero or an extremely small denominator.
    # all() returns True only if every cell passes the stability check.
    return all(abs(a[k] - b[k]) <= eps * max(abs(a[k]), 1e-9) for k in a)


def combine_until_stable(readings, n_min=3, eps=0.01):
    """Use readings one by one and stop once the median is stable.

    Returns (table, spread, info) with info["n_used"] = readings actually needed.
    Lets us measure how much early stopping saves without re-running the model.
    """
    # Start without a previous combined table.
    prev = None

    # Try combining progressively larger groups of readings:
    # first reading, then first two, then first three, and so on.
    for n in range(1, len(readings) + 1):
        # Combine the first n readings.
        # This recalculates the median table and spread using the available readings.
        cur, spread, info = combine(readings[:n])

        # Only allow early stopping after at least n_min readings have been used.
        # Compare the current median table with the previous iteration's table.
        if n >= n_min and is_stable(prev, cur, eps):
            # Record how many readings were needed before stability was reached.
            info["n_used"] = n

            # Return the stable table, its spread, and the information dictionary.
            return cur, spread, info

        # Save the current table so it can be compared with the next iteration.
        prev = cur

    # If stability was never reached, use all available readings.
    # Record the total number of readings used.
    info["n_used"] = len(readings)

    # Return the final combined table, spread, and information.
    return cur, spread, info
