"""Learning curve: does more paper training data still help?

Stage 2 is retrained with 0 %, 25 %, 50 %, 75 % and 100 % of the 1,029 paper training charts (same base, mix and
hyper-parameters), and once more with 1,954 generated paper-style line charts added (augment_lines.py).
Each model reads the 987 test charts 9 times; scores come from evaluate.py / evaluate_v2.py, on all charts
and on line charts only.

    python src/plot_learning_curve.py --dir docs/results/lc_json --out docs/figures

Writes learning_curve.png/.pdf and prints the table.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
POINTS = [("p0", 0), ("p25", 257), ("p50", 514), ("p75", 772), ("p100", 1029)]


def load(d, name):
    f = d / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def row(d, key):
    a, al = load(d, f"v1_{key}"), load(d, f"v1_{key}_lines")
    b, bl = load(d, f"v2_{key}"), load(d, f"v2_{key}_lines")
    if not (a and al and b and bl):
        return None
    return {"cells": 100 * a["reading"]["median_of_n"]["cell_acc"],
            "cells_lines": 100 * al["reading"]["median_of_n"]["cell_acc"],
            "f1": a["detection_fixed"]["f1"], "f1_lines": al["detection_fixed"]["f1"],
            "v2_table": b["summary"]["table"]["balanced"], "v2_table_lines": bl["summary"]["table"]["balanced"],
            "v2_claims": b["summary"]["claim"]["balanced"], "v2_claims_lines": bl["summary"]["claim"]["balanced"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="docs/results/lc_json")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    d, out = Path(args.dir), Path(args.out)
    rows = [(n, row(d, k)) for k, n in POINTS]
    rows = [(n, r) for n, r in rows if r]
    aug = row(d, "aug")

    print(f"{'paper charts':>12} {'cells':>6} {'lines':>6} {'F1':>6} {'F1 ln':>6} {'v2 tab':>7} {'v2 ln':>6} {'claims':>7}")
    for n, r in rows + ([("+1954 aug", aug)] if aug else []):
        print(f"{n!s:>12} {r['cells']:6.1f} {r['cells_lines']:6.1f} {r['f1']:6.3f} {r['f1_lines']:6.3f} "
              f"{r['v2_table']:7.3f} {r['v2_table_lines']:6.3f} {r['v2_claims']:7.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    xs = [n for n, _ in rows]
    panels = [("Cells read within 5 % (%)", [("All charts", "cells", C[0]), ("Line charts", "cells_lines", C[1])]),
              ("v1 F1 and v2 table score", [("v1 F1, all", "f1", C[0]), ("v1 F1, lines", "f1_lines", C[1]),
                                            ("v2 table balanced, all", "v2_table", C[2])])]
    for ax, (ylabel, series) in zip(axes, panels):
        for label, key, color in series:
            ys = [r[key] for _, r in rows]
            ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, label=label)
            if aug:
                ax.plot([xs[-1] + 250], [aug[key]], color=color, marker="*", markersize=11, linestyle="none")
        ax.set_xscale("linear")
        ticks = xs + ([xs[-1] + 250] if aug else [])
        ax.set_xticks(ticks, [str(x) for x in xs] + (["1029\n+ 1954\nnew lines"] if aug else []), fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("Paper charts in stage-2 training", color=INK2, fontsize=9)
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8.5)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("Learning curve: more paper charts in training (star: with generated line charts)", x=0.0,
                 ha="left", fontsize=11, color=INK)
    fig.text(0.0, -0.12, "Data: 987 DaTikZ test charts (614 line charts), 9 readings, tolerance picked on val",
             fontsize=7.5, color=INK2)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"learning_curve.{ext}", dpi=200, bbox_inches="tight", facecolor=BG)
    print("saved", out / "learning_curve.png")


if __name__ == "__main__":
    main()
