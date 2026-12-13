"""Score every saved run and print ONE comparison table.

    python prompt_engineering/score_prompts.py                # scores everything in results/ (test split)
    python prompt_engineering/score_prompts.py --split val
    python prompt_engineering/score_prompts.py --no-refs      # hide the stored reference rows

What it needs: the true tables (frontier_eval/data/...), and the repo's src/ folder (for the table parser
and for combining several readings by their median).

Outputs (also saved in results/):
  summary_<split>.md   the tables below, readable
  summary_<split>.csv  the same numbers for a spreadsheet / the report
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))

from ensemble import combine                                    # noqa: E402  (median of several readings)
from tables import from_csv, parse_model_output                 # noqa: E402  (text -> Table)
from fair_scorer import score_cells, x_labels_wrong             # noqa: E402

# chart groups we report separately (they were the weak spots in our analysis)
GROUPS = [
    ("bars", lambda r: r["chart_type"] != "line"),
    ("lines", lambda r: r["chart_type"] == "line"),
    ("numbers printed", lambda r: bool(r["value_labels"])),
    ("no numbers", lambda r: not r["value_labels"]),
    ("11+ points", lambda r: r["n_points"] > 10),
    ("3-4 series", lambda r: r["n_series"] >= 3),
]


def load_truth(split, data_root):
    manifest = {}
    for line in (Path(data_root) / f"{split}_hr" / "manifest.jsonl").open():
        r = json.loads(line)
        manifest[r["id"]] = r
    truth = {i: from_csv((Path(data_root) / r["table"]).read_text()) for i, r in manifest.items()}
    return manifest, truth


def find_runs(results_dir, split, with_refs, readings_dir):
    """Return {run_name: (path, n_readings_to_use)}. n=None means 'use all readings in the file'."""
    runs = {}
    for p in sorted(Path(results_dir).glob(f"*/*__{split}.jsonl")):
        runs[f"{p.parent.name}/{p.name.split('__')[0]}"] = (p, None)
    if with_refs:                                           # stored readings that the repo already has
        refs = {"ref/ours_stored(9)": (f"qwen4b_lora_ours_{split}.jsonl", 9),
                "ref/claude_stored(1)": (f"claude-opus-5-5_{split}.jsonl", 1),
                "ref/base4b_stored(9)": (f"qwen4b_base_{split}.jsonl", 9),
                "ref/base8b_stored(9)": (f"qwen8b_base_fp8_{split}.jsonl", 9)}
        for name, (fn, n) in refs.items():
            if (Path(readings_dir) / fn).exists():
                runs[name] = (Path(readings_dir) / fn, n)
    return runs


def score_run(path, n_use, manifest, truth):
    """Per chart: outcome counts + structure flags. Returns {chart_id: dict}."""
    per = {}
    for line in path.open():
        rec = json.loads(line)
        cid = rec["id"]
        if cid not in truth:
            continue
        texts = rec["outputs"][:n_use] if n_use else rec["outputs"]
        read, _, _ = combine([parse_model_output(t) for t in texts])   # median over the readings
        t = truth[cid]
        c = score_cells(read, t)
        per[cid] = {
            "c": c, "total": sum(c.values()),
            "rows_right": read is not None and len(read.rows) == len(t.rows),
            "series_right": read is not None and len(read.series) == len(t.series),
            "xwrong": x_labels_wrong(read, t),
        }
    return per


def pct(a, b):
    return 100.0 * a / b if b else float("nan")


def summarize(per, manifest, subset=None):
    ids = [i for i in per if subset is None or subset(manifest[i])]
    tot = sum(per[i]["total"] for i in ids)
    c = Counter()
    for i in ids:
        c.update(per[i]["c"])
    xs = [per[i]["xwrong"] for i in ids if per[i]["xwrong"] is not None]
    return {
        "charts": len(ids),
        "ok": pct(c["ok"], tot), "value_wrong": pct(c["value_wrong"], tot),
        "row_missing": pct(c["row_missing"], tot), "series_missing": pct(c["series_missing"], tot),
        "unparsed": pct(c["unparsed"], tot),
        "rows_right": pct(sum(per[i]["rows_right"] for i in ids), len(ids)),
        "series_right": pct(sum(per[i]["series_right"] for i in ids), len(ids)),
        "x_wrong": pct(sum(xs), len(xs)),
    }


def bootstrap_diff(per_a, per_b, n_boot=2000, seed=0):
    """How sure are we that run A is better than run B?
    We redraw the charts with replacement 2000 times (the 'bootstrap') and look at the spread of
    (A's accuracy - B's accuracy). Returns (difference, low, high) in percentage points, 95% range."""
    ids = sorted(set(per_a) & set(per_b))
    a_ok = np.array([per_a[i]["c"]["ok"] for i in ids], float)
    b_ok = np.array([per_b[i]["c"]["ok"] for i in ids], float)
    tot = np.array([per_a[i]["total"] for i in ids], float)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        diffs.append(100 * (a_ok[pick].sum() - b_ok[pick].sum()) / tot[pick].sum())
    base = 100 * (a_ok.sum() - b_ok.sum()) / tot.sum()
    return base, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--results-dir", default=str(HERE / "results"))
    ap.add_argument("--data-root", default=str(REPO / "frontier_eval" / "data"))
    ap.add_argument("--readings-dir", default=str(REPO / "frontier_eval" / "readings"))
    ap.add_argument("--all-charts", action="store_true", help="do not restrict the comparison to the charts all runs share")
    ap.add_argument("--no-refs", action="store_true", help="do not add the stored readings of ours / Claude / base Qwen")
    args = ap.parse_args()

    manifest, truth = load_truth(args.split, args.data_root)
    runs = find_runs(args.results_dir, args.split, not args.no_refs, args.readings_dir)
    if not runs:
        raise SystemExit("no results found. Run run_prompts.py first.")

    scored = {name: score_run(p, n, manifest, truth) for name, (p, n) in runs.items()}

    # If you ran only a few charts (--limit 20), compare on THOSE charts only. Otherwise the stored
    # reference rows (200 charts) would be scored on different charts and the numbers could not be compared.
    if not args.all_charts:
        mine = [set(per) for name, per in scored.items() if not name.startswith("ref/")]
        if mine:
            common = set.intersection(*mine)
            scored = {name: {i: v for i, v in per.items() if i in common} for name, per in scored.items()}
            print(f"(comparing on the {len(common)} charts that all your runs have; use --all-charts to turn this off)\n")

    rows = []                                                # for the csv
    md = [f"# Prompt results ({args.split} split)\n",
          "All numbers are % of true cells. `ok` = reading within 5% (fair scorer: names ignored). "
          "`+/-` columns compare with the `baseline` prompt of the SAME model: difference in points and a 95% range "
          "(if the range includes 0, we cannot say the prompt really helps).\n"]

    # ---- table 1: overall ---------------------------------------------------
    md += ["## Overall\n", "| run | charts | ok % | vs baseline | value wrong | row missing | series missing | unparsed | rows right | series right | x labels wrong |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(scored, key=lambda n: (n.startswith("ref/"), n.split("/")[0], -summarize(scored[n], manifest)["ok"]))
    for name in order:
        s = summarize(scored[name], manifest)
        base_name = name.split("/")[0] + "/baseline"
        delta = ""
        if name != base_name and base_name in scored and not name.startswith("ref/"):
            d, lo, hi = bootstrap_diff(scored[name], scored[base_name])
            delta = f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        md.append(f"| {name} | {s['charts']} | {s['ok']:.1f} | {delta} | {s['value_wrong']:.1f} | {s['row_missing']:.1f} | "
                  f"{s['series_missing']:.1f} | {s['unparsed']:.1f} | {s['rows_right']:.0f} | {s['series_right']:.0f} | {s['x_wrong']:.0f} |")
        rows.append({"run": name, "group": "ALL", **s})

    # ---- table 2: by chart group -------------------------------------------
    md += ["\n## `ok %` by chart group\n", "| run | " + " | ".join(g for g, _ in GROUPS) + " |",
           "|---|" + "---|" * len(GROUPS)]
    for name in order:
        cells = []
        for g, f in GROUPS:
            s = summarize(scored[name], manifest, f)
            cells.append(f"{s['ok']:.1f}")
            rows.append({"run": name, "group": g, **s})
        md.append(f"| {name} | " + " | ".join(cells) + " |")

    text = "\n".join(md)
    print(text)
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"summary_{args.split}.md").write_text(text + "\n")
    with (out_dir / f"summary_{args.split}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved: {out_dir / ('summary_' + args.split + '.md')} and .csv")


if __name__ == "__main__":
    main()
