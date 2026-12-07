"""Figures for the reading-error analysis (reading_errors.py), as PNG and PDF for slides and report.

    python src/plot_reading_errors.py --dir docs/results/errors_json --out docs/figures

1. reading_errors_by_model   what happens to the cells of the 987 DaTikZ test charts, per reader
2. false_alarm_causes        why the checker flags charts whose table is correct (ours vs. base)
3. reading_by_chart_property share of cells read correctly by chart property (ours vs. base)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# categorical slots in the fixed reference order (blue, orange, aqua, yellow, magenta)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
OK_GREY = "#d9d8d4"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

MODELS = [("lora_qwen4b_r16_real_hr", "Qwen3-VL-4B + our LoRA"), ("qwen8b_fp8", "Qwen3-VL-8B"),
          ("qwen4b", "Qwen3-VL-4B"), ("qwen2b", "Qwen3-VL-2B"), ("deplot", "DePlot"),
          ("chartgemma", "ChartGemma"), ("unichart", "UniChart")]
GROUPS = [("Correct (within 5 %)", ["ok"], OK_GREY),
          ("Imprecise (5–15 %)", ["imprecise"], C[0]),
          ("Far off (> 15 %)", ["far_off"], C[1]),
          ("Wrong series or x", ["series_mixup", "row_shift"], C[2]),
          ("Power of ten / unparsed", ["magnitude", "unparsed", "cell_missing"], C[3]),
          ("Row or series not written", ["row_missing", "series_missing"], C[4])]
SOURCE = "Data: 987 DaTikZ test charts (arXiv, exact values from the LaTeX source), 13,831 cells"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    plt.close(fig)


def fig_by_model(data, out):
    fig, ax = plt.subplots(figsize=(9, 3.9))
    names = [label for key, label in MODELS if key in data][::-1]
    keys = [key for key, _ in MODELS if key in data][::-1]
    left = [0.0] * len(keys)
    for gname, cats, color in GROUPS:
        vals = [100 * sum(data[k]["cells"].get(c, 0) for c in cats) for k in keys]
        ax.barh(names, vals, left=left, color=color, edgecolor="#fcfcfb", linewidth=2, height=0.66, label=gname)
        if gname.startswith("Correct"):
            for y, v in enumerate(vals):
                ax.text(v - 1.2, y, f"{v:.0f} %", va="center", ha="right", fontsize=8.5, color=INK)
        left = [a + b for a, b in zip(left, vals)]
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of true cells (%)", color=INK2, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2))
    ax.set_title("What each reader does with the cells of a chart", loc="left", fontsize=11, color=INK)
    fig.text(0.0, -0.2, SOURCE, fontsize=7.5, color=INK2)
    save(fig, out, "reading_errors_by_model")


def fig_false_alarms(data, out):
    causes = [("imprecise", "Imprecise\n(5–15 %)"), ("far_off", "Far off\n(> 15 %)"),
              ("series_mixup", "Wrong\nseries"), ("row_shift", "Wrong x\n(shifted)"), ("magnitude", "Power\nof ten")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    w = 0.38
    for i, (key, label, color) in enumerate([("lora_qwen4b_r16_real_hr", "Qwen3-VL-4B + our LoRA", C[0]),
                                             ("qwen4b", "Qwen3-VL-4B base", C[1])]):
        fa = data[key]["false_alarms"]
        vals = [100 * fa["main_cause"].get(c, 0) for c, _ in causes]
        xs = [j + (i - 0.5) * w for j in range(len(causes))]
        ax.bar(xs, vals, width=w - 0.04, color=color, label=f"{label}: {fa['n_false_alarm']} false alarms "
                                                            f"in {fa['n_charts']} correct tables")
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.8, f"{v:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(causes)), [lab for _, lab in causes], fontsize=8.5)
    ax.set_ylabel("Share of false alarms (%)", color=INK2, fontsize=9)
    ax.set_ylim(0, 45)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("Main reading error behind each false alarm (checker at 5 %)", loc="left", fontsize=11, color=INK)
    fig.text(0.0, -0.08, "Data: 987 DaTikZ test charts (arXiv); the paper table is the chart's own data, "
             "so every flag is a false alarm", fontsize=7.5, color=INK2)
    save(fig, out, "false_alarm_causes")


def fig_by_property(data, out):
    props = [("value_labels=True", "Numbers\nwritten"), ("value_labels=False", "No numbers\nwritten"),
             ("chart_type=v_bar", "Vertical\nbars"), ("chart_type=h_bar", "Horizontal\nbars"),
             ("chart_type=line", "Lines"), ("n_points=1-5", "1–5\npoints"), ("n_points=6-10", "6–10\npoints"),
             ("n_points=11-20", "11–20\npoints")]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    w = 0.38
    for i, (key, label, color) in enumerate([("lora_qwen4b_r16_real_hr", "Qwen3-VL-4B + our LoRA", C[0]),
                                             ("qwen4b", "Qwen3-VL-4B base", C[1])]):
        vals = [100 * data[key]["cells_by"].get(p, {}).get("ok", 0) for p, _ in props]
        xs = [j + (i - 0.5) * w for j in range(len(props))]
        ax.bar(xs, vals, width=w - 0.04, color=color, label=label)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(props)), [lab for _, lab in props], fontsize=8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Cells read within 5 % (%)", color=INK2, fontsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.set_title("Where reading is hard", loc="left", fontsize=11, color=INK)
    fig.text(0.0, -0.1, SOURCE, fontsize=7.5, color=INK2)
    save(fig, out, "reading_by_chart_property")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="docs/results/errors_json")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    data = {p.stem: json.loads(p.read_text()) for p in Path(args.dir).glob("*.json")}
    out = Path(args.out)
    fig_by_model(data, out)
    fig_false_alarms(data, out)
    fig_by_property(data, out)
    print("saved figures to", out)


if __name__ == "__main__":
    main()
