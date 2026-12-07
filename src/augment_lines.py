"""More paper-style line charts: the training charts' own LaTeX, with new numbers.

Real paper charts with their exact data are scarce (1,450 recent arXiv papers gave 21 usable charts;
DaTikZ's arXiv charts are all used). So we keep each training line chart's code exactly as written
(axes, legend, colours, fonts, style) and only change the y values of its \\addplot coordinates:
  - each series is scaled by a random factor in [0.85, 1.15],
  - each point moves by a random relative step (sd 6 %),
  - values are clipped to the range of the original data, so they stay inside the axis limits.
The new true table is extracted from the new code with the same extractor (arxiv_pgf.extract_figures),
so the labels are exact by construction. Charts whose data comes from a table block are skipped.

    python src/augment_lines.py --manifest data/datikz_pgf/train/manifest.jsonl --figs data/datikz_pgf/figs_all \
        --out-figs data/datikz_pgf/figs_aug --out data/datikz_pgf/train_aug --k 4
then render them: FIGS=data/datikz_pgf/figs_aug SPLITS=train_aug bash slurm/sbatch.sh ... slurm/rerender.sbatch
"""
import argparse
import json
import random
import re
from pathlib import Path

from arxiv_pgf import PLOT_RE, balanced, extract_figures
from tables import from_csv

PAIR = re.compile(r"\(\s*([^,()]+?)\s*,\s*([^,()]+?)\s*\)")


def decimals(s):
    s = s.strip()
    return len(s.split(".")[1]) if "." in s and "e" not in s.lower() else 0


def new_code(code, rng, lo, hi):
    """Code with every coordinates block's y values changed, or None if a plot uses a table block."""
    out, last = [], 0
    for pm in PLOT_RE.finditer(code):
        if pm.group(2) != "coordinates":
            return None
        end = balanced(code, pm.end() - 1, "{", "}")
        body = code[pm.end():end - 1]
        factor = rng.uniform(0.85, 1.15)

        def repl(m):
            try:
                y = float(m.group(2).strip().replace("{", "").replace("}", ""))
            except ValueError:
                return m.group(0)
            v = y * factor + rng.gauss(0, 0.06) * max(abs(y), 0.05 * max(abs(lo), abs(hi)))
            v = min(max(v, lo), hi)
            d = decimals(m.group(2))
            return f"({m.group(1)},{v:.{max(d, 2) if abs(v) < 10 else d}f})"

        out.append(code[last:pm.end()])
        out.append(PAIR.sub(repl, body))
        last = end - 1
    out.append(code[last:])
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, help="the training manifest (only its line charts are used)")
    ap.add_argument("--figs", default="data/datikz_pgf/figs_all")
    ap.add_argument("--out-figs", default="data/datikz_pgf/figs_aug")
    ap.add_argument("--out", default="data/datikz_pgf/train_aug")
    ap.add_argument("--k", type=int, default=4, help="new charts per training chart")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out, out_figs = Path(args.out), Path(args.out_figs)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    root = Path(args.manifest).parent.parent
    recs = [json.loads(l) for l in open(args.manifest) if json.loads(l)["chart_type"] == "line"]
    made, skipped = 0, 0
    with open(out / "manifest.jsonl", "w") as man:
        for r in recs:
            fid = r["id"].removeprefix("arxiv_")
            code = (Path(args.figs) / fid / "fig.tex").read_text(errors="ignore")
            true = from_csv((root / r["table"]).read_text())
            vals = [v for row in true.values for v in row if v is not None]
            lo, hi = min(vals), max(vals)
            for k in range(args.k):
                rng = random.Random(f"{args.seed}-{fid}-{k}")
                code2 = new_code(code, rng, lo, hi)
                figs = list(extract_figures(code2, Path("/nonexistent"))) if code2 else []
                if len(figs) != 1 or figs[0]["chart_type"] != "line":
                    skipped += 1
                    continue
                t2 = from_csv(figs[0]["table"])
                if t2.rows != true.rows or t2.series != true.series:
                    skipped += 1
                    continue
                aid = f"{fid}_aug{k}"
                (out_figs / aid).mkdir(parents=True, exist_ok=True)
                (out_figs / aid / "fig.tex").write_text(code2)
                (out / "tables" / f"arxiv_{aid}.csv").write_text(figs[0]["table"])
                man.write(json.dumps({**{x: r[x] for x in ("source", "paper", "chart_type", "n_points", "n_series",
                                                            "value_labels")},
                                      "id": f"arxiv_{aid}", "split": "train_aug", "augmented_from": r["id"],
                                      "image": None, "table": f"{out.name}/tables/arxiv_{aid}.csv"}) + "\n")
                made += 1
    print(f"{len(recs)} line charts -> {made} new charts ({skipped} skipped)")


if __name__ == "__main__":
    main()
