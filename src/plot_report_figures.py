"""Report figures that summarise several experiments.

    python src/plot_report_figures.py --out docs/figures

1. gains_by_step   reading and v2 scores after each adaptation / inference step (docs/results/gains_json)
2. oracle_noise    checker F1 when a perfect reading gets a relative error sigma (docs/results/oracle_json)
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, BG = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
G = Path("docs/results/gains_json")
STEPS = [("s0_base_420", "Qwen3-VL-4B\n420 px"), ("s1_lora_web_420", "+ LoRA 1\n(web)"),
         ("s2_lora_papers_420", "+ LoRA 2\n(papers)"), ("s3_hires_inference", "+ 1260 px\ninference"),
         ("s4_hires_training", "+ LoRA 2\nat 1260 px"), ("s5_fp8", "+ FP8")]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def gains(out):
    rows = []
    for key, label in STEPS:
        a = json.loads((G / f"v1_{key}.json").read_text())
        b = json.loads((G / f"v2_{key}.json").read_text())["summary"]
        rows.append((label, 100 * a["reading"]["median_of_n"]["cell_acc"], 100 * b["table"]["balanced"],
                     100 * b["claim"]["balanced"]))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    xs = range(len(rows))
    for i, (name, color) in enumerate([("Cells read within 5 %", C[0]), ("v2 table checks (balanced)", C[1]),
                                       ("v2 text claims (balanced)", C[2])]):
        ys = [r[i + 1] for r in rows]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, label=name)
        other = [r[2 if i == 0 else 1] for r in rows] if i < 2 else None
        for k, (x, y) in enumerate(zip(xs, ys)):
            below = other is not None and y < other[k]
            ax.text(x, y + (-3.4 if below else 1.3), f"{y:.0f}", ha="center", fontsize=7.5, color=INK2)
    for x in (1, 2, 4):
        ax.axvspan(x - 0.5, x + 0.5, color="#f0efec", zorder=0)
    ax.text(1.0, 34, "adaptation", ha="center", fontsize=7.5, color=INK2)
    ax.text(3.0, 34, "inference", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(list(xs), [r[0] for r in rows], fontsize=8)
    ax.set_ylim(30, 85)
    ax.set_ylabel("%", color=INK2, fontsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title("Gains step by step (shaded: training steps)", loc="left", fontsize=11, color=INK)
    fig.text(0.0, -0.1, "Data: 987 DaTikZ test charts (arXiv), 9 readings per chart, tolerance picked on val",
             fontsize=7.5, color=INK2)
    save(fig, out, "gains_by_step")


def oracle(out):
    d = json.loads(Path("docs/results/oracle_json/oracle_datikz_hr_test.json").read_text())
    xs = [100 * r["sigma"] for r in d["sweep"]]
    ys = [r["f1"] for r in d["sweep"]]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(xs, ys, color=C[0], linewidth=2, marker="o", markersize=5, label="Checker with a noisy perfect reading")
    ax.axhline(d["model"]["f1"], color=C[1], linewidth=1.5, linestyle="--", label=f"Our model (F1 {d['model']['f1']:.3f})")
    ax.axhline(0.667, color="#8a8984", linewidth=1.2, linestyle=":", label="Flag everything (F1 0.667)")
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.008, f"{y:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xlabel("Relative reading error per cell, σ (%)", color=INK2, fontsize=9)
    ax.set_ylabel("Detection F1 (benchmark v1)", color=INK2, fontsize=9)
    ax.set_ylim(0.62, 1.0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    style(ax)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.set_title("How well must a chart be read?", loc="left", fontsize=11, color=INK)
    fig.text(0.0, -0.08, "Data: 987 DaTikZ test charts; true values from the LaTeX plus Gaussian noise, 5 seeds",
             fontsize=7.5, color=INK2)
    save(fig, out, "oracle_noise")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    gains(out)
    oracle(out)
    print("saved figures to", out)


if __name__ == "__main__":
    main()
