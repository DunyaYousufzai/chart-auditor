"""Make many paper-style charts (drawn with LaTeX pgfplots, like DaTikZ) together with their EXACT tables.

Why: our model reads simple synthetic charts almost perfectly, but fails on real paper charts:
lines without printed numbers, many points, 3-5 lines, round-number x labels (1000, 5000, 10000),
axes with multipliers, log axes, legends inside the plot. This script draws exactly those, with random
data and random styles, so the model can practise on them. We choose the numbers ourselves, so the
correct table of every chart is known exactly.

Needs: python3, pillow, and LaTeX with pgfplots (pdflatex) plus pdftoppm (poppler).
    Mac:    brew install --cask mactex-no-gui   (big) and  brew install poppler
    Colab:  apt-get install -y texlive-latex-extra texlive-pictures texlive-fonts-recommended poppler-utils

Usage (from the repo root):
    python rl/make_charts.py --out data/hard --n 40 --preview        # small test + preview picture
    python rl/make_charts.py --out data/hard --n 3000 --seed 1       # the real dataset

Result layout (the same layout as the repo's other datasets, so train_lora.py can read it):
    data/hard/hard_train/manifest.jsonl     one line per chart
    data/hard/hard_train/images/<id>.png    the chart picture (longest side 1260 pixels)
    data/hard/hard_train/tables/<id>.csv    the exact correct table
"""
# command line options
import argparse
# writing the table files
import csv
# writing the manifest file
import json
# maths helpers (exp, sin, ceil, log)
import math
# helpers for folders
import os
# random numbers
import random
# text cleaning
import re
# copying files
import shutil
# running other programs (pdflatex, pdftoppm)
import subprocess
# temporary folders for the LaTeX files
import tempfile
# using several CPU cores at once
from multiprocessing import Pool
# a clean way to write file paths
from pathlib import Path

# Pillow: used to check the picture and to build the preview sheet
from PIL import Image

# ----------------------------------------------------------------------------------------------
# 1. WORD LISTS (what the charts talk about)
# ----------------------------------------------------------------------------------------------

# Each topic is (x axis label, y axis label, kind of y numbers, kind of x numbers).
# y kinds: pct 0-100, unit 0-1, time (wide positive), count (large integers), small (tiny numbers),
#          error (falls towards 0), db (negative numbers), temp (20-1200)
# x kinds: int (1,2,3..), step (nice steps like 50,100,150), years, decimal (0.1,0.2..), pow (2,4,8.. or 10,100..)
TOPICS = [
    ("Epoch", "Accuracy (\\%)", "pct", "int"),
    ("Training epochs", "Test error", "error", "step"),
    ("Number of nodes", "Runtime [s]", "time", "step"),
    ("Number of supply and demand offers", "Computational time [s]", "time", "pow"),
    ("Batch size", "Throughput (images/s)", "count", "pow"),
    ("Year", "Number of publications", "count", "years"),
    ("Signal-to-noise ratio (dB)", "Bit error rate", "small", "step"),
    ("Temperature [K]", "Resistivity [$\\Omega$ m]", "temp", "step"),
    ("Iteration", "Loss", "error", "step"),
    ("Sample size $n$", "Mean squared error", "small", "pow"),
    ("Learning rate", "F1 score", "unit", "decimal"),
    ("Threshold $\\tau$", "Precision", "unit", "decimal"),
    ("Distance [m]", "Received power [dBm]", "db", "step"),
    ("Frequency [GHz]", "Gain [dB]", "db", "decimal"),
    ("Time [ms]", "Latency (ms)", "time", "step"),
    ("Number of users", "Energy ($\\mu$J)", "count", "step"),
    ("Dropout rate", "Validation accuracy", "unit", "decimal"),
    ("Context length", "Perplexity", "time", "pow"),
    ("Problem size", "Speedup", "time", "pow"),
    ("Round", "Success rate (\\%)", "pct", "int"),
    ("Voltage (V)", "Current density (mA/cm$^2$)", "count", "decimal"),
    ("Number of layers", "Top-1 accuracy", "pct", "int"),
]

# names of the series (the legend entries)
METHODS = ["Ours", "Baseline", "LSTM", "GRU", "Transformer", "CNN", "MLP", "SVM", "Random forest", "k-NN",
           "XGBoost", "ResNet", "ViT", "BERT", "Proposed", "Naive", "Greedy", "Exact", "Heuristic", "Method A",
           "Method B", "Method C", "Adam", "SGD", "Full", "Pruned", "Quantized", "Oracle"]
# a pair of names that often appear together in papers
PAIRS = [("Without aggregation", "With aggregation"), ("Before", "After"), ("Training", "Validation"),
         ("Theory", "Simulation"), ("Static", "Dynamic"), ("Serial", "Parallel"), ("Train", "Test")]
# Groups of words for the categories of bar charts (and for lines with words on the x axis).
# Each group is (axis label, words, keep_order). Ordered groups (months, tasks) are used from the start of the list.
GROUPS = [
    ("Dataset", ["MNIST", "CIFAR-10", "CIFAR-100", "ImageNet", "SST-2", "IMDB", "SVHN", "Fashion-MNIST", "COCO", "VOC", "Cora", "PubMed"], False),
    ("Model", ["LSTM", "GRU", "BERT", "ResNet", "ViT", "CNN", "MLP", "SVM", "Random forest", "k-NN", "XGBoost", "Transformer"], False),
    ("Month", ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], True),
    ("Task", ["Task A", "Task B", "Task C", "Task D", "Task E", "Task F", "Task G", "Task H", "Task I", "Task J"], True),
    ("City", ["Berlin", "Paris", "Rome", "Madrid", "Vienna", "Bern", "Oslo", "Athens", "Lisbon", "Prague"], False),
    ("Scenario", ["Scenario 1", "Scenario 2", "Scenario 3", "Scenario 4", "Scenario 5", "Scenario 6", "Scenario 7", "Scenario 8", "Scenario 9", "Scenario 10"], True),
    ("Method", ["Ours", "Baseline", "Naive", "Greedy", "Exact", "Heuristic", "Pruned", "Quantized", "Oracle", "Full"], False),
    ("Region", ["North", "South", "East", "West", "Central", "Coast", "Alps", "Plains"], False),
]


def pick_categories(rng, n):
    """Choose a group and n words from it. Returns (axis label, list of words). n is cut to the group size."""
    # choose a group at random
    label, words, ordered = rng.choice(GROUPS)
    # cannot have more categories than words
    n = min(n, len(words))
    # ordered groups keep their natural order, the others are shuffled
    return label, (words[:n] if ordered else rng.sample(words, n))


# colour names that LaTeX knows (all with xcolor)
COLORS = ["blue", "red", "green!60!black", "orange", "violet", "brown", "cyan!70!black", "magenta", "black", "gray",
          "teal", "olive", "blue!60!black", "red!70!black", "purple", "darkgray"]
# plot markers
MARKS = ["*", "o", "square*", "triangle*", "x", "+", "diamond*", "square", "star"]
# line styles
DASHES = ["solid", "dashed", "dotted", "dashdotted", "densely dashed"]
# where the legend can sit
LEGEND_POS = ["north west", "north east", "south east", "south west", "outer north east"]


# ----------------------------------------------------------------------------------------------
# 2. SMALL HELPERS
# ----------------------------------------------------------------------------------------------

def plain(text):
    """Turn a LaTeX label like 'Accuracy (\\%)' into plain text 'Accuracy (%)' (used in the table header)."""
    # the LaTeX percent sign and thin space become normal characters
    t = text.replace("\\%", "%").replace("\\,", " ").replace("$", "")
    # drop LaTeX commands such as \mu or \Omega
    t = re.sub(r"\\[a-zA-Z]+", "", t)
    # drop braces
    t = t.replace("{", "").replace("}", "")
    # collapse repeated spaces
    return " ".join(t.split())


def fnum(v, dec):
    """Write a number with at most `dec` decimals and no useless zeros: 4.000 -> '4', 3.700 -> '3.7'."""
    # fixed number of decimals first
    s = f"{v:.{dec}f}"
    # remove trailing zeros after the decimal point
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    # avoid '-0' and the empty string
    return "0" if s in ("-0", "") else s


def pick(rng, items, weights):
    """Choose one item with the given probabilities (weights need not add up to 1)."""
    # random.choices returns a list; we want the single element
    return rng.choices(items, weights=weights, k=1)[0]


# ----------------------------------------------------------------------------------------------
# 3. THE DATA (x values and curves)
# ----------------------------------------------------------------------------------------------

def make_x_numeric(rng, n, kind):
    """Return n increasing x numbers in round steps, and the number of decimals they need."""
    # plain counting 1,2,3,... (sometimes starting at 0)
    if kind == "int":
        start = rng.choice([0, 1])
        return [start + i for i in range(n)], 0
    # round steps such as 50,100,150 or 0,20,40
    if kind == "step":
        step = rng.choice([1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000])
        start = rng.choice([0, step, 10 * step])
        return [start + i * step for i in range(n)], 0
    # calendar years, one per step or five years apart
    if kind == "years":
        step = rng.choice([1, 1, 2, 5])
        start = rng.randint(1985, 2018)
        return [start + i * step for i in range(n)], 0
    # decimals such as 0.1, 0.2, 0.3
    if kind == "decimal":
        step = rng.choice([0.05, 0.1, 0.2, 0.25, 0.5])
        start = rng.choice([0, step])
        dec = 2 if step in (0.05, 0.25) else 1
        return [round(start + i * step, dec) for i in range(n)], dec
    # powers of 2 or of 10 (n limited so the numbers stay readable)
    base = rng.choice([2, 10])
    first = rng.choice([1, 2, 3]) if base == 2 else rng.choice([1, 10])
    return [first * base ** i for i in range(min(n, 9))], 0


def curve(rng, n, shape):
    """One curve of n numbers between 0 and 1 in a given shape (later scaled to the real range)."""
    # positions 0..1 along the x axis
    t = [i / max(n - 1, 1) for i in range(n)]
    # random steepness and position parameters
    c = rng.uniform(1.5, 6.0)
    m = rng.uniform(0.2, 0.8)
    w = rng.uniform(0.12, 0.35)
    p = rng.uniform(1.5, 3.0)
    f = rng.uniform(1.0, 3.5)
    if shape == "rise":      # fast growth that saturates
        raw = [1 - math.exp(-c * x) for x in t]
    elif shape == "decay":   # fast fall that flattens
        raw = [math.exp(-c * x) for x in t]
    elif shape == "linear":  # straight line
        raw = list(t)
    elif shape == "power":   # slow start, fast end
        raw = [x ** p for x in t]
    elif shape == "bump":    # one peak
        raw = [math.exp(-((x - m) / w) ** 2) for x in t]
    elif shape == "sigmoid":  # S-shape
        raw = [1 / (1 + math.exp(-10 * (x - m))) for x in t]
    else:                    # "wiggle": slow trend plus a wave
        raw = [0.6 * x + 0.25 * (1 + math.sin(2 * math.pi * f * x)) / 2 for x in t]
    # rescale so the smallest is 0 and the largest is 1
    lo, hi = min(raw), max(raw)
    span = (hi - lo) or 1.0
    norm = [(r - lo) / span for r in raw]
    # flip some curves upside down so we get falling curves too
    return [1 - v for v in norm] if rng.random() < 0.25 else norm


def y_range(rng, ytype):
    """Lowest value, highest value and number of decimals for each kind of y numbers."""
    if ytype == "pct":
        return rng.uniform(20, 60), rng.uniform(75, 100), rng.choice([1, 2])
    if ytype == "unit":
        return rng.uniform(0.1, 0.5), rng.uniform(0.65, 1.0), rng.choice([2, 3, 4])
    if ytype == "time":
        return rng.uniform(0.5, 20), rng.uniform(100, 2000), rng.choice([0, 1, 2])
    if ytype == "count":
        return rng.uniform(100, 5000), rng.uniform(2e4, 2e6), 0
    if ytype == "small":
        return rng.uniform(1e-4, 1e-3), rng.uniform(5e-3, 5e-2), rng.choice([4, 5])
    if ytype == "error":
        return rng.uniform(0.01, 0.2), rng.uniform(0.5, 2.0), rng.choice([2, 3])
    if ytype == "db":
        return rng.uniform(-60, -30), rng.uniform(-15, 0), 1
    # "temp"
    return rng.uniform(20, 300), rng.uniform(400, 1200), rng.choice([0, 1])


def make_series(rng, n_points, n_series, ytype, log_y):
    """All series of one chart. Returns (list of lists of numbers, decimals used)."""
    lo, hi, dec = y_range(rng, ytype)
    # a log axis needs positive numbers that span at least one factor of 10
    if log_y:
        lo, hi = rng.uniform(0.5, 5), rng.uniform(200, 5000)
        dec = rng.choice([0, 1, 2])
    shapes = ["rise", "decay", "linear", "power", "bump", "sigmoid", "wiggle"]
    # 'close' charts have lines that run almost on top of each other (a known failure of our model)
    close = n_series > 1 and rng.random() < 0.3
    base = curve(rng, n_points, rng.choice(shapes))
    out = []
    # the 0..1 curves of all series, collected first so that they can be rescaled together
    curves = []
    for k in range(n_series):
        if close:
            # same shape as the base, shifted by a small amount, plus tiny noise
            c = [v + (k * rng.uniform(0.02, 0.07)) + rng.gauss(0, 0.01) for v in base]
        else:
            # an independent shape, squeezed to a random height
            raw = curve(rng, n_points, rng.choice(shapes))
            amp = rng.uniform(0.5, 1.0)
            off = rng.uniform(0, 1 - amp)
            c = [off + amp * v for v in raw]
        # measurement noise: none, small or visible
        sd = rng.choice([0, 0, 0.01, 0.025, 0.04])
        c = [v + rng.gauss(0, sd) for v in c]
        curves.append(c)
    # squeeze everything back into 0..1 if the shifts pushed some curve outside (cutting would make equal flat tops)
    top = max(max(c) for c in curves)
    bottom = min(min(c) for c in curves)
    if top > 1.0 or bottom < 0.0:
        span = (top - bottom) or 1.0
        curves = [[(v - bottom) / span for v in c] for c in curves]
    for c in curves:
        # scale to the real range (geometric for log axes, linear otherwise)
        vals = [lo * (hi / lo) ** v for v in c] if log_y else [lo + (hi - lo) * v for v in c]
        out.append([round(v, dec) for v in vals])
    # a log axis cannot show 0, and a flat chart is not interesting: nudge if needed
    if log_y:
        out = [[max(v, 10 ** (-dec)) for v in s] for s in out]
    return out, dec


# ----------------------------------------------------------------------------------------------
# 4. THE CHART RECIPE (spec) AND ITS LATEX
# ----------------------------------------------------------------------------------------------

def build_spec(rng):
    """Decide everything about one chart: type, data, names, style. Returns a dict."""
    # which chart type: lines are the weak spot of our model, so they are the majority
    kind = pick(rng, ["line", "v_bar", "h_bar"], [60, 28, 12])
    # pick a topic (axis labels and the kind of numbers)
    xlabel, ylabel, ytype, xkind = rng.choice(TOPICS)
    spec = {"kind": kind, "xlabel": xlabel, "ylabel": ylabel}

    if kind == "line":
        # many points are the second weak spot: 65% of the lines get 11-30 points
        n = rng.randint(4, 10) if rng.random() < 0.35 else rng.randint(11, 30)
        n_series = pick(rng, [1, 2, 3, 4, 5], [20, 30, 25, 15, 10])
        # words on the x axis (rare), otherwise numbers
        spec["x_is_cat"] = rng.random() < 0.08
        # a log y axis (rare)
        spec["log_y"] = rng.random() < 0.06 and ytype in ("time", "count", "error")
        # a log x axis (rare, only with a few points and power-like x values)
        spec["log_x"] = (not spec["x_is_cat"]) and xkind == "pow"
        if spec["x_is_cat"]:
            n = min(n, 12)
            # words from one themed group; the axis label matches the words
            spec["xlabel"], xs = pick_categories(rng, n)
            n = len(xs)
            spec["x_labels"] = xs
            spec["x_values"] = list(range(1, n + 1))
        else:
            if spec["log_x"]:
                n = min(n, 8)
            xv, xdec = make_x_numeric(rng, n, xkind)
            n = len(xv)
            spec["x_values"] = xv
            spec["x_labels"] = [fnum(v, xdec) for v in xv]
    else:
        # bar charts: 3-10 categories
        n = rng.randint(3, 10)
        n_series = pick(rng, [1, 2, 3, 4], [30, 35, 25, 10])
        spec["x_is_cat"] = True
        spec["log_y"] = False
        spec["log_x"] = False
        # sometimes the categories are round numbers (like 1000, 5000, 10000): our model drops zeros there
        if rng.random() < 0.3:
            xv, xdec = make_x_numeric(rng, n, xkind)
            n = len(xv)
            xs = [fnum(v, xdec) for v in xv]
        else:
            # words from one themed group; the axis label matches the words
            spec["xlabel"], xs = pick_categories(rng, n)
            n = len(xs)
        spec["x_labels"] = xs
        spec["x_values"] = list(range(1, n + 1))

    # the y data
    ys, dec = make_series(rng, n, n_series, ytype, spec["log_y"])
    spec.update(n=n, n_series=n_series, ys=ys, dec=dec, ytype=ytype)

    # legend: nearly always for several series, sometimes for one
    spec["legend"] = (rng.random() < 0.9) if n_series > 1 else (rng.random() < 0.2)
    if spec["legend"]:
        style = pick(rng, ["methods", "pair", "param"], [60, 20, 20])
        if style == "pair" and n_series == 2:
            names = list(rng.choice(PAIRS))
        elif style == "param":
            sym = rng.choice(["k", "\\alpha", "N", "T", "\\lambda"])
            vals = sorted(rng.sample([0.1, 0.5, 1, 2, 4, 5, 8, 10, 16, 32, 64], n_series))
            names = [f"${sym}={v}$" for v in vals]
        else:
            names = rng.sample(METHODS, n_series)
    else:
        names = [f"series_{k + 1}" for k in range(n_series)]
    spec["names"] = names

    # printed numbers: common on bars, rare on lines with few points
    spec["print_values"] = (rng.random() < 0.45) if kind != "line" else (rng.random() < 0.08 and n <= 8)

    # ---- style choices (pure looks) ----
    spec["width_cm"] = round(rng.uniform(8, 14), 1)
    spec["height_cm"] = round(rng.uniform(5, 9), 1)
    spec["font"] = rng.choice(["", "\\small", "\\footnotesize", "\\large"])
    spec["grid"] = rng.choice(["", "", "grid=major", "ymajorgrids=true", "grid=both"])
    spec["axis_lines"] = rng.choice(["", "", "", "axis lines=left"])
    spec["tick_align"] = rng.choice(["", "tick align=outside", "tick align=inside"])
    spec["legend_pos"] = rng.choice(LEGEND_POS)
    spec["default_cycle"] = rng.random() < 0.3      # let pgfplots choose colours and markers itself
    spec["title"] = rng.random() < 0.08
    spec["thousands"] = rng.choice(["", "", "1000 sep={}", "1000 sep={,}"])
    # switch off the automatic 'x10^3' multiplier (only for ordinary numbers: for tiny or huge numbers the
    # plain tick labels would be unreadable even for a person)
    spec["scaled_off"] = rng.random() < 0.3 and ytype not in ("small", "count")
    spec["ymin_zero"] = rng.random() < 0.5
    spec["colors"] = rng.sample(COLORS, n_series)
    spec["marks"] = [rng.choice(MARKS) if rng.random() < 0.65 else "none" for _ in range(n_series)]
    spec["dashes"] = [rng.choice(DASHES) if rng.random() < 0.4 else "solid" for _ in range(n_series)]
    spec["thick"] = rng.choice(["thick", "very thick", ""])
    return spec


def nice_ticks(values, rng, labels):
    """Pick which x positions get a tick label (not every point when there are many)."""
    n = len(values)
    # with few points: label all of them, or let LaTeX decide
    if n <= 10 and rng.random() < 0.6:
        return list(values)
    # otherwise label about 5-9 evenly spread points
    target = rng.randint(5, 9)
    step = max(1, math.ceil(n / target))
    return [values[i] for i in range(0, n, step)]


def to_tex(spec, rng):
    """Write the LaTeX document that draws the chart."""
    kind, n, n_series = spec["kind"], spec["n"], spec["n_series"]
    dec = spec["dec"]
    opts = []                                            # list of axis options (joined with commas at the end)
    # size of the drawing area
    opts.append(f"width={spec['width_cm']}cm, height={spec['height_cm']}cm")
    # font size of everything (labels, ticks)
    if spec["font"]:
        opts.append(f"font={spec['font']}")
    # axis titles (for horizontal bars the numbers run along x and the categories along y, so the labels swap)
    if kind == "h_bar":
        opts.append("xlabel={%s}, ylabel={%s}" % (spec["ylabel"], spec["xlabel"]))
    else:
        opts.append("xlabel={%s}, ylabel={%s}" % (spec["xlabel"], spec["ylabel"]))
    # optional frame style, grid and tick direction
    for key in ("axis_lines", "grid", "tick_align"):
        if spec[key]:
            opts.append(spec[key])
    # optional number format for tick labels (thousands separator)
    if spec["thousands"]:
        # (full key path '/pgf/number format/...' on purpose: the short '.cd' form changes the key path for later options)
        opts.append("yticklabel style={/pgf/number format/%s}" % spec["thousands"])
        # words on the x axis have no numbers to format, so only numeric x axes get it
        if not spec["x_is_cat"]:
            opts.append("xticklabel style={/pgf/number format/%s}" % spec["thousands"])
    # switch off '10^3' multipliers on the axes
    if spec["scaled_off"]:
        opts.append("scaled ticks=false")
    # optional title (rare in papers)
    if spec["title"]:
        opts.append("title={%s}" % spec["ylabel"])
    # log axes
    if spec["log_y"]:
        opts.append("ymode=log")
    if spec["log_x"]:
        base = 2 if spec["x_values"][0] in (1, 2, 3) and spec["x_values"][1] == 2 * spec["x_values"][0] else 10
        opts.append("xmode=log, log basis x=%d" % base)

    # ---- x axis ticks ----
    xv, xl = spec["x_values"], spec["x_labels"]
    if spec["x_is_cat"]:
        # words on the axis: put them at positions 1..n and name the ticks
        opts.append("xtick={%s}, xticklabels={%s}" % (",".join(str(v) for v in xv), ",".join(xl)))
        # long lists of words are turned so they do not overlap
        if n > 6 or max(len(s) for s in xl) > 8:
            opts.append("x tick label style={rotate=35, anchor=east}")
    elif spec["log_x"]:
        # a log axis with a handful of points: write a tick under every point
        opts.append("xtick=data")
    else:
        # numeric x: label every point (few points) or about 5-9 evenly spaced points
        ticks = nice_ticks(xv, rng, xl)
        opts.append("xtick={%s}" % ",".join(fnum(v, 3) for v in ticks))

    # ---- chart type specific options ----
    # thickness of one bar in points: the bars of one chart must fit next to each other along the category axis
    # (vertical bars share the WIDTH of the picture, horizontal bars share its HEIGHT; 28.45 points = 1 cm)
    along = spec["height_cm"] if kind == "h_bar" else spec["width_cm"]
    bar_w = max(2, min(18, int(along * 28.45 * 0.7 / (n * (n_series + 1)))))
    if kind == "v_bar":
        opts.append("ybar, bar width=%dpt, enlarge x limits=0.15" % bar_w)
        opts.append("ymin=0" if min(min(s) for s in spec["ys"]) >= 0 else "enlarge y limits=0.1")
    elif kind == "h_bar":
        # turn the chart on its side; 'y dir=reverse' puts the first category at the TOP
        opts.append("xbar, bar width=%dpt, y dir=reverse, enlarge y limits=0.12" % bar_w)
        opts.append("ytick={%s}, yticklabels={%s}" % (",".join(str(v) for v in xv), ",".join(xl)))
        opts.append("xmin=0, enlarge x limits={upper, value=0.25}")
        # for horizontal bars the category axis is y, so x tick settings above do not apply
        opts = [o for o in opts if not o.startswith("xtick=") and not o.startswith("x tick label style")]
    else:
        # lines: sometimes force the y axis to start at 0
        if spec["ymin_zero"] and not spec["log_y"] and min(min(s) for s in spec["ys"]) >= 0:
            opts.append("ymin=0")
    # printed numbers next to bars / points
    if spec["print_values"]:
        opts.append("nodes near coords={\\pgfmathprintnumber[fixed, precision=%d]{\\pgfplotspointmeta}}, "
                    "every node near coord/.append style={font=\\tiny}" % dec)
    # legend
    if spec["legend"]:
        pos = spec["legend_pos"]
        opts.append("legend pos=%s, legend cell align=left, legend style={font=\\footnotesize}" % pos)

    # ---- the data of every series ----
    plots = []
    for k in range(n_series):
        # coordinates "(x,y)" for every point
        if kind == "h_bar":
            # horizontal bars: the number runs along x, the category position along y, so the pair is (value, position)
            pts = " ".join("(%s,%s)" % (fnum(y, dec + 2), fnum(x, 6)) for x, y in zip(xv, spec["ys"][k]))
        else:
            # everything else: (position or x number, value)
            pts = " ".join("(%s,%s)" % (fnum(x, 6), fnum(y, dec + 2)) for x, y in zip(xv, spec["ys"][k]))
        # style of this series (skipped when pgfplots may choose itself)
        if spec["default_cycle"]:
            style = ""
        elif kind == "line":
            parts = [f"color={spec['colors'][k]}", spec["dashes"][k], spec["thick"]]
            parts.append("mark=" + spec["marks"][k])
            if spec["marks"][k] != "none":
                parts.append("mark size=1.8pt")
            style = "[" + ", ".join(p for p in parts if p) + "]"
        else:
            style = "[fill=%s, draw=black]" % spec["colors"][k]
        plots.append("\\addplot%s coordinates {%s};" % (style, pts))
        if spec["legend"]:
            plots.append("\\addlegendentry{%s}" % spec["names"][k])
    # no-markers line without legend still needs a style: pgfplots' default adds markers, which is fine

    # glue the document together
    return ("\\documentclass[tikz,border=3pt]{standalone}\n"
            "\\usepackage{pgfplots}\n\\usepackage{amsmath,amssymb}\n\\pgfplotsset{compat=1.16}\n"
            "\\begin{document}\n\\begin{tikzpicture}\n\\begin{axis}[%s]\n%s\n\\end{axis}\n"
            "\\end{tikzpicture}\n\\end{document}\n") % (",\n  ".join(opts), "\n".join(plots))


# ----------------------------------------------------------------------------------------------
# 5. DRAWING ONE CHART AND SAVING ITS FILES
# ----------------------------------------------------------------------------------------------

def make_one(job):
    """Draw chart number i: build the recipe, compile LaTeX, make a PNG, write the true table. Returns a record or None."""
    # unpack the work order
    root, split, seed, i, size = job
    # one random generator per chart, so every chart is reproducible and workers do not disturb each other
    rng = random.Random(seed * 1_000_003 + i)
    cid = f"hard_{i:05d}"
    try:
        spec = build_spec(rng)
        tex = to_tex(spec, rng)
        # work in a throw-away folder so parallel workers never touch each other's files
        with tempfile.TemporaryDirectory() as tmp:
            # write the LaTeX source
            Path(tmp, "chart.tex").write_text(tex)
            # compile to PDF (stop at the first error; give up after 90 seconds)
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "chart.tex"],
                               cwd=tmp, capture_output=True, text=True, timeout=90)
            if r.returncode != 0 or not Path(tmp, "chart.pdf").exists():
                # keep the real reason: the first line that LaTeX marks with '!' (plus the line after it)
                lines = r.stdout.splitlines()
                bang = [k for k, l in enumerate(lines) if l.startswith("!")]
                why = " ".join(lines[bang[0]:bang[0] + 2]) if bang else (r.stderr.strip() or "pdflatex failed")
                return {"id": cid, "error": "LaTeX: " + why[:300]}
            # turn the PDF into a PNG whose longest side is `size` pixels
            subprocess.run(["pdftoppm", "-png", "-scale-to", str(size), "-singlefile", "chart.pdf", "chart"],
                           cwd=tmp, check=True, capture_output=True, timeout=60)
            png = Path(tmp, "chart.png")
            # make sure it is a plain RGB picture without transparency
            Image.open(png).convert("RGB").save(png)
            # destination folders
            img_dir = Path(root, split, "images")
            tab_dir = Path(root, split, "tables")
            img_dir.mkdir(parents=True, exist_ok=True)
            tab_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(png, img_dir / f"{cid}.png")
        # the exact correct table: header = x label + series names, one row per x position
        with open(Path(root, split, "tables", f"{cid}.csv"), "w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow([plain(spec["xlabel"])] + [plain(nm) for nm in spec["names"]])
            for r_i, label in enumerate(spec["x_labels"]):
                w.writerow([label] + [fnum(spec["ys"][k][r_i], spec["dec"]) for k in range(spec["n_series"])])
        # one line of the manifest (same keys as the repo's other datasets)
        return {"id": cid, "source": "hard_synth", "split": split,
                "chart_type": spec["kind"], "n_points": spec["n"], "n_series": spec["n_series"],
                "value_labels": bool(spec["print_values"]),
                "image": f"{split}/images/{cid}.png", "table": f"{split}/tables/{cid}.csv",
                "features": {"log_y": spec["log_y"], "log_x": spec["log_x"], "legend": spec["legend"],
                             "cat_x": spec["x_is_cat"], "default_cycle": spec["default_cycle"]}}
    except Exception as e:
        # any other problem (pdftoppm missing, timeout, ...): skip this chart, the others continue,
        # but remember WHAT went wrong so that main() can print it
        return {"id": cid, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def preview(root, split, count=24):
    """Put the first `count` charts into one picture, so you can look at them quickly."""
    ids = sorted(p.stem for p in Path(root, split, "images").glob("*.png"))[:count]
    # nothing was drawn, so there is nothing to show
    if not ids:
        print("no charts were made, so there is no preview")
        return
    # each chart is shrunk to fit a 400 x 260 cell
    cell_w, cell_h, cols = 400, 260, 4
    rows = math.ceil(len(ids) / cols)
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), "white")
    for j, cid in enumerate(ids):
        im = Image.open(Path(root, split, "images", f"{cid}.png")).convert("RGB")
        im.thumbnail((cell_w - 8, cell_h - 8))
        sheet.paste(im, ((j % cols) * cell_w + 4, (j // cols) * cell_h + 4))
    out = Path(root, "preview.png")
    sheet.save(out)
    print("preview picture:", out)


def main():
    # command line options
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="folder for the dataset, e.g. data/hard")
    ap.add_argument("--n", type=int, default=40, help="how many charts to draw")
    ap.add_argument("--seed", type=int, default=1, help="change it to get a different set of charts")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="parallel LaTeX processes")
    ap.add_argument("--split", default="hard_train", help="folder name inside --out")
    ap.add_argument("--size", type=int, default=1260, help="longest side of the pictures in pixels (like the test charts)")
    ap.add_argument("--preview", action="store_true", help="also save preview.png with the first 24 charts")
    args = ap.parse_args()

    # check the programs we need exist
    for prog in ("pdflatex", "pdftoppm"):
        if shutil.which(prog) is None:
            raise SystemExit(f"'{prog}' not found. See the install lines at the top of this file.")

    # TEST FIRST: draw one chart alone, in a throw-away folder. If LaTeX is not set up correctly we learn it
    # now, with the real error message, instead of after 40 silent failures.
    with tempfile.TemporaryDirectory() as probe_dir:
        probe = make_one((probe_dir, "probe", args.seed, 0, args.size))
    if "error" in probe:
        print("\nThe test chart could not be drawn. The reason:\n  " + probe["error"])
        print("\nIf it says a file like pgfplots.sty or standalone.cls was not found, LaTeX packages are missing."
              "\nWith MacTeX/BasicTeX run:  sudo tlmgr update --self && sudo tlmgr install pgfplots pgf standalone xkeyval"
              "\n(open a NEW terminal afterwards). Then run this script again.")
        raise SystemExit(1)

    # one work order per chart
    jobs = [(args.out, args.split, args.seed, i, args.size) for i in range(args.n)]
    records = []
    # the reasons of failed charts, counted, so we can print the most common ones at the end
    errors = {}
    # run the jobs in parallel and collect the results as they finish
    with Pool(args.workers) as pool:
        for k, rec in enumerate(pool.imap_unordered(make_one, jobs, chunksize=2), 1):
            if "error" in rec:
                errors[rec["error"]] = errors.get(rec["error"], 0) + 1
            else:
                records.append(rec)
            if k % 25 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} tried, {len(records)} ok", flush=True)
    # show why charts failed (if any), most frequent reason first
    for msg, cnt in sorted(errors.items(), key=lambda kv: -kv[1])[:3]:
        print(f"  {cnt} charts failed because: {msg}")
    # write the manifest sorted by id
    records.sort(key=lambda r: r["id"])
    manifest = Path(args.out, args.split, "manifest.jsonl")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text("".join(json.dumps(r) + "\n" for r in records))
    print(f"done: {len(records)} charts, {len(jobs) - len(records)} failed. Manifest: {manifest}")
    # a quick summary of what we made
    n_line = sum(r["chart_type"] == "line" for r in records)
    n_many = sum(r["n_points"] > 10 for r in records)
    n_nonum = sum(not r["value_labels"] for r in records)
    print(f"lines: {n_line}, with 11+ points: {n_many}, without printed numbers: {n_nonum}")
    if args.preview:
        preview(args.out, args.split)


if __name__ == "__main__":
    main()