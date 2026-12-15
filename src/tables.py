"""One small table format shared by the generator, the readers and the checker.

A table looks like this (CSV or " | " separated):

    Model,CIFAR-10,ImageNet        <- header: x label name, then one column per series
    ResNet,93.1,76.2
    ViT,98.1,81.0

A chart with one series is the same with a single value column.
In Python we keep it as a Table: row labels, series names and a grid of numbers.
"""


import csv  # Used to read and write CSV (comma-separated values) files.
import io  # Allows us to work with text as if it were a file, without creating an actual file.
import re  # Used for regular expressions to find and recognize numbers and text patterns.
from dataclasses import dataclass, field  # Helps create classes for storing structured data with less code.


# Creates a Table class to store information extracted from a chart or table.
@dataclass
class Table:
    x_name: str                 # Name of the first column, e.g. "Model".
    series: list                # Names of the value columns, e.g. ["CIFAR-10", "ImageNet"].
    rows: list                  # Names of the rows, e.g. ["ResNet", "ViT"].
    values: list = field(default_factory=list)  # Stores numerical values. values[i][j] means row i and series j. None means an empty cell.

    # Converts the table into a dictionary.
    def cells(self):
        """Dictionary {(row, series): value} without empty cells."""

        # Creates an empty dictionary to store the table values.
        out = {}

        # Goes through every row and its index.
        for i, r in enumerate(self.rows):

            # Goes through every column and its index.
            for j, s in enumerate(self.series):

                # Gets the value at the current row and column.
                v = self.values[i][j]

                # Only stores cells that contain a value.
                if v is not None:
                    out[(r, s)] = v

        # Returns the dictionary containing non-empty cells.
        return out

    # Finds the largest absolute numerical value in the table.
    def max_abs(self):

        # Extracts the absolute values of all non-empty cells.
        # abs() removes the negative sign when calculating the magnitude.
        vals = [abs(v) for v in self.cells().values()]

        # Returns the largest value, or 0.0 if the table is empty.
        return max(vals) if vals else 0.0

    # Switches rows and columns.
    def transpose(self):
        """Rows become series and series become rows (readers sometimes write the table sideways)."""

        # Reorganizes the values so rows become columns and columns become rows.
        values = [[self.values[i][j] for i in range(len(self.rows))] for j in range(len(self.series))]

        # Creates and returns a new Table with the transposed data.
        # "x" becomes the new first-column name.
        return Table("x", list(self.rows), list(self.series), values)

    # Creates an independent copy of the table.
    def copy(self):

        # Copies the column names, row names and individual value lists.
        # This prevents changes to the copied lists from affecting the original lists.
        return Table(self.x_name, list(self.series), list(self.rows),
                     [list(r) for r in self.values])

    # Converts the table into CSV format.
    def to_csv(self, dec=None):

        # Creates an in-memory text buffer to store the CSV output.
        buf = io.StringIO()

        # Creates a CSV writer.
        # lineterminator="\n" means each CSV row ends with a new line.
        w = csv.writer(buf, lineterminator="\n")

        # Writes the header row containing the first column name and series names.
        w.writerow([self.x_name] + self.series)

        # Goes through each row and its corresponding numerical values.
        for r, vals in zip(self.rows, self.values):

            # Writes the row name and formatted numerical values into the CSV.
            w.writerow([r] + [fmt_number(v, dec) for v in vals])

        # Returns the complete CSV content as a string.
        return buf.getvalue()


# Converts a Table object into pipe-separated text.
# This is the format expected from the chart-reading model.
def to_pipe(table):
    """The text a reader should write: same format as READ_PROMPT asks for.

    Model | CIFAR-10 | ImageNet
    ResNet | 93.1 | 76.2
    """

    # Creates the header line with column names separated by |.
    lines = [" | ".join([table.x_name] + table.series)]

    # Goes through every row and its values.
    for r, vals in zip(table.rows, table.values):

        # Converts the row into pipe-separated text.
        # fmt_number() ensures numerical values are formatted consistently.
        lines.append(" | ".join([r] + [fmt_number(v) for v in vals]))

    # Combines all lines into one string, separated by new lines.
    return "\n".join(lines)


# Converts a numerical value into a readable string.
# dec controls how many decimal places should be displayed.
def fmt_number(v, dec=None):

    # If the value is missing, returns an empty string.
    if v is None:
        return ""

    # If no decimal precision is specified, uses a compact number format.
    # Values larger than or equal to 1e15 are converted directly to strings.
    if dec is None:
        return f"{v:g}" if abs(v) < 1e15 else str(v)

    # If dec=0, rounds the number to the nearest integer.
    if dec == 0:
        return str(int(round(v)))

    # Otherwise, displays the number with the requested decimal places.
    return f"{v:.{dec}f}"


# ---------- Reading numbers written by people or models ----------

# Regular expression used to find numbers inside text.
# Handles positive and negative numbers, decimal numbers, commas and scientific notation.
_NUM = re.compile(r"[-+−]?\d[\d,\s]*\.?\d*(?:[eE][-+]?\d+)?|[-+−]?\.\d+")


# Regular expression used to check whether an entire cell contains a valid number.
# Supports currencies, negative values, decimals, scientific notation and percentages.
_PURE_NUM = re.compile(r"[$€£]?\s*[-+−]?(\d[\d,\s]*\.?\d*|\.\d+)([eE][-+]?\d+)?\s*%?")


# Extracts a numerical value from a text cell.
def parse_number(text):
    """'82.4%' -> 82.4, '1,234' -> 1234, '$5.2' -> 5.2, '—' -> None."""

    # If the input is None, there is no number to extract.
    if text is None:
        return None

    # Converts the input into a string, removes spaces at the beginning/end
    # and replaces the special minus symbol with a normal minus sign.
    t = str(text).strip().replace("−", "-")

    # Returns None if the cell is empty.
    if not t:
        return None

    # Searches for the first number inside the text.
    m = _NUM.search(t)

    # If no number is found, returns None.
    if not m:
        return None

    # Extracts the number and removes spaces inside it.
    s = m.group(0).replace(" ", "")

    # Handles commas that may represent thousands separators or decimal separators.
    if "," in s:

        # If commas follow the thousands format, removes them.
        # Example: 1,234 becomes 1234.
        if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", s):
            s = s.replace(",", "")

        # Otherwise, treats the comma as a decimal separator.
        # Example: 3,5 becomes 3.5.
        else:
            s = s.replace(",", ".")

    # Tries to convert the extracted number into a floating-point number.
    try:
        return float(s)

    # If conversion fails, returns None instead of stopping the program.
    except ValueError:
        return None


# Reads a clean CSV table and converts it into a Table object.
def from_csv(text):
    """Read a table we wrote ourselves (clean CSV, header first)."""

    # Reads the CSV text and converts it into a list of rows.
    rows = list(csv.reader(io.StringIO(text.strip())))

    # The first CSV row contains column names.
    # All remaining rows contain the actual table data.
    header, body = rows[0], rows[1:]

    # Creates and returns a Table object using the CSV information.
    return Table(
        x_name=header[0],  # First header cell becomes the first column name.
        series=header[1:],  # Remaining header cells become the value column names.
        rows=[r[0] for r in body],  # First cell of each data row becomes its row name.
        values=[[parse_number(c) for c in r[1:len(header)]] +
                [None] * (len(header) - len(r)) for r in body],  # Converts cells into numbers and fills missing columns with None.
    )


# Checks whether a cell contains only a valid numerical value.
def _is_num(cell):

    # Removes surrounding spaces and checks whether the complete cell matches the number pattern.
    # Returns True if it is a number and False otherwise.
    return bool(_PURE_NUM.fullmatch(cell.strip()))


# Reads tables where categories are arranged horizontally across the first row.
def _parse_wide(grid):
    """Read a "wide" table: categories along the first line, one line per series.

        Year | 2014 | 2015 | 2016          <- categories (may be numbers, like years)
        130 | 220 | 280                    <- values without a series name, or
        Revenue | 130 | 220 | 280          <- values with a series name

    Qwen3-VL writes single-series charts like this. Returns None if grid is not wide.
    """

    # Checks whether the table has enough columns and whether its structure looks like a wide table.
    # Requires at least 3 categories and fewer value lines than categories.
    # If the structure does not match, returns None.
    if len(grid) < 2 or len(grid[0]) < 4 or len(grid) - 1 >= len(grid[0]) - 1:
        return None

    # Extracts the category names from the first row, excluding the first cell.
    cats = grid[0][1:]

    # Creates empty lists for series names and their values.
    series, values = [], []

    # Goes through each data row after the category header.
    for k, row in enumerate(grid[1:]):

        # Case 1: The row contains only numerical values and no series name.
        if len(row) == len(cats) and all(_is_num(c) for c in row):

            # Creates an automatic series name.
            name, cells = f"series_{k + 1}", row

        # Case 2: The first cell is a series name and the remaining cells are numbers.
        elif len(row) == len(cats) + 1 and not _is_num(row[0]) and all(_is_num(c) for c in row[1:]):

            # Uses the first cell as the series name and the remaining cells as values.
            name, cells = row[0], row[1:]

        # If neither structure matches, this is probably not a wide table.
        else:
            return None

        # Stores the series name.
        series.append(name)

        # Converts the numerical cells into floating-point values.
        values.append([parse_number(c) for c in cells])

    # Reorganizes the values so each category becomes a row
    # and each series becomes a column.
    rows = [[values[j][i] for j in range(len(series))] for i in range(len(cats))]

    # Returns the resulting Table object.
    return Table(x_name=grid[0][0], series=series, rows=cats, values=rows)


# Converts text generated by the chart-reading model into a structured Table object.
def parse_model_output(text):
    """Turn what a chart reader wrote into a Table, or None if it is unusable.

    Handles DePlot style ("TITLE | x <0x0A> Model | Acc <0x0A> A | 80"),
    pipe tables, markdown tables, and plain CSV, with or without ``` fences.
    """

    # Checks whether the input is empty or contains only spaces.
    if not text or not text.strip():
        return None

    # Replaces special newline representations with actual newline characters.
    # This allows the function to handle different output formats from models.
    t = text.replace("<0x0A>", "\n").replace("\\n", "\n")

    # Removes Markdown code block markers such as ``` and ```csv.
    t = re.sub(r"```[a-zA-Z]*", "", t)

    # Splits the text into separate lines.
    # strip() removes surrounding spaces, and if l.strip() removes empty lines.
    lines = [l.strip() for l in t.splitlines() if l.strip()]

    # Removes Markdown separator rows such as |---|---|.
    lines = [l for l in lines if not re.fullmatch(r"[|\s:\-]+", l)]

    # If no usable lines remain, returns None.
    if not lines:
        return None

    # Detects whether the table uses pipes or commas as separators.
    # If at least half the lines contain a pipe, assumes pipe-separated format.
    sep = "|" if sum("|" in l for l in lines) >= len(lines) / 2 else ","

    # If the table uses pipes, splits each line at the pipe characters.
    if sep == "|":
        grid = [[c.strip() for c in l.strip("|").split("|")] for l in lines]

    # Otherwise, reads the text as CSV using the CSV reader.
    else:
        grid = [[c.strip() for c in r] for r in csv.reader(io.StringIO("\n".join(lines)))]

    # DePlot sometimes adds a title line starting with "TITLE".
    # This line is not part of the actual table, so it is removed.
    if grid and grid[0] and grid[0][0].upper().startswith("TITLE"):
        grid = grid[1:]

    # Removes rows that contain fewer than two cells.
    # A valid table row should have at least a label and one value.
    grid = [g for g in grid if len(g) >= 2]

    # If no valid rows remain, returns None.
    if not grid:
        return None

    # Helper function that calculates the proportion of numerical cells in a row.
    def numeric_share(row):

        # Ignores the first cell because it usually contains the row label.
        cells = row[1:]

        # Counts how many remaining cells contain valid numbers.
        # Divides by the number of cells to calculate the numerical proportion.
        # max(1, ...) prevents division by zero.
        return sum(bool(_PURE_NUM.fullmatch(c.strip())) for c in cells) / max(1, len(cells))

    # Checks whether the table follows the wide-table structure.
    wide = _parse_wide(grid)

    # If it is a wide table, returns the correctly structured Table immediately.
    if wide is not None:
        return wide

    # Determines whether the first row is a header or numerical data.
    # If fewer than 50% of its value cells are numbers, treats it as a header.
    if numeric_share(grid[0]) < 0.5:

        # Uses the first row as the column names.
        header, body = grid[0], grid[1:]

    # Otherwise, assumes there is no header row.
    else:

        # Creates automatic column names such as series_1 and series_2.
        # Keeps all rows as data.
        header, body = ["x"] + [f"series_{j}" for j in range(1, len(grid[0]))], grid

    # Determines the expected number of columns based on the header.
    width = len(header)

    # Keeps only data rows containing at least one recognizable number.
    # This also handles cells containing additional text, such as "82.4 (±0.3)".
    body = [r for r in body if any(parse_number(c) is not None for c in r[1:])]

    # If no rows contain usable numerical values, returns None.
    if not body:
        return None

    # Creates an empty list to store the cleaned numerical values.
    values = []

    # Processes each remaining data row.
    for r in body:

        # Adds empty cells if the row is too short.
        # Removes extra cells if the row is too long.
        # This ensures every row has exactly the expected width.
        r = (r + [""] * width)[:width]

        # Extracts the numerical values from all cells except the row label.
        # parse_number() converts text into numbers and returns None for missing values.
        values.append([parse_number(c) for c in r[1:]])

    # Creates and returns the final Table object.
    # header[0] becomes the first column name.
    # header[1:] becomes the series names.
    # The first cell of each data row becomes its row label.
    # values contains the extracted numerical data.
    return Table(x_name=header[0], series=header[1:],
                 rows=[r[0] for r in body], values=values)
