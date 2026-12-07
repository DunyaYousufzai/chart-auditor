"""Figure for abstain.py: false alarms on the checks still answered when the most doubtful are set aside.

    python src/plot_abstain.py --json docs/results/abstain_json/lora_qwen4b_r16_real_hr.json --out docs/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = ["#2a78d6", "#eb6834"]
INK, INK2, GRID, BASE = "#0b0b0b", "#52514e", "#e4e3df", "#8a8984"
SIGNALS = [("spread", "Spread of the 9 readings", C[0], "-"), ("votes", "Disagreement of the 9 verdicts", C[1], "-"),
           ("random", "Random (baseline)", BASE, "--")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="docs/results/abstain_json/lora_qwen4b_r16_real_hr.json")
    ap.add_argument("--out", default="docs/figures")
    args = ap.parse_args()
    d = json.loads(Path(args.json).read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for ax, (ct, title) in zip(axes, [("table", "Table checks"), ("claim", "Text claims")]):
        for key, label, color, ls in SIGNALS:
            rows = [r for r in d["curves"][key] if r["check"] == ct]
            xs = [100 * r["abstain"] for r in rows]
            ys = [100 * r["false_alarm"] for r in rows]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=2, marker="o", markersize=4, label=label)
            ax.text(xs[-1] + 1, ys[-1], f"{ys[-1]:.0f} %", va="center", fontsize=8, color=INK2)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Checks set aside as \"not sure\" (%)", color=INK2, fontsize=9)
        ax.set_xlim(0, 57)
        ax.set_ylim(0, None)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8.5)
    axes[0].set_ylabel("False alarms on answered checks (%)", color=INK2, fontsize=9)
    axes[1].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Setting aside the most doubtful checks (Qwen3-VL-4B + our LoRA, 9 readings per chart)",
                 x=0.0, ha="left", fontsize=11, color=INK)
    fig.text(0.0, -0.06, "Data: benchmark v2 on 987 DaTikZ test charts (11,060 table checks, 11,792 claims); "
             "tolerance picked on val", fontsize=7.5, color=INK2)
    out = Path(args.out)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"abstain_false_alarms.{ext}", dpi=200, bbox_inches="tight", facecolor="#fcfcfb")
    print("saved", out / "abstain_false_alarms.png")


if __name__ == "__main__":
    main()
