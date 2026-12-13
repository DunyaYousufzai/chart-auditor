"""STEP 4: measure a model on the 200 real test charts (frontier_eval), with the fair scorer.

It reads every test chart N times with vLLM (like the repo's final pipeline: 9 readings at
temperature 0.7, median of the readings), then prints the share of cells within 5% of the truth.
The same scoring code is applied to stored readings of other models, so the table is fair:

    python rl/eval_model.py --model rl/out/merged --label rl_final

Run it ALSO on the starting model, to get a "before" number measured the same way:

    python rl/eval_model.py --model ./chart-auditor-model --label before

Numbers to compare (from the repo's stored readings): ours 74.7%, Claude 95.3% (200 charts, 9-reading median for ours).
"""
import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from ensemble import combine  # noqa: E402  (median of several readings; the same code as the repo's pipeline)
from reward import score_table  # noqa: E402  (strict 5% scoring, names ignored)
from tables import from_csv, parse_model_output  # noqa: E402

# chart groups we report separately (they are the weak spots)
GROUPS = [
    ("all", lambda r: True),
    ("bars", lambda r: r["chart_type"] in ("v_bar", "h_bar")),
    ("lines", lambda r: r["chart_type"] == "line"),
    ("numbers printed", lambda r: bool(r["value_labels"])),
    ("no numbers printed", lambda r: not r["value_labels"]),
    ("11+ points", lambda r: r["n_points"] >= 11),
    ("lines, no numbers, 11+ points", lambda r: r["chart_type"] == "line" and not r["value_labels"] and r["n_points"] >= 11),
]


def load_split(split):
    """Test or validation charts: [(manifest record, image path, true Table)]."""
    manifest = ROOT / "frontier_eval/data" / f"{split}_hr" / "manifest.jsonl"
    root = manifest.parent.parent
    out = []
    for line in manifest.open():
        r = json.loads(line)
        out.append((r, str(root / r["image"]), from_csv((root / r["table"]).read_text())))
    return out


def score_texts(charts, texts_by_id):
    """For every chart: score of the 9-reading median, and the average score of the single readings."""
    rows = []
    for rec, _, true in charts:
        texts = texts_by_id.get(rec["id"])
        if not texts:
            continue
        tables = [parse_model_output(t) for t in texts]
        median, _, _ = combine(tables)
        med = score_table(median, true, soft=False)
        singles = [score_table(t, true, soft=False) for t in tables]
        n = sum(med["counts"].values())
        rows.append({"rec": rec, "cells": n, "median_counts": med["counts"],
                     "single_ok": statistics.fmean(s["ok"] for s in singles) * n})
    return rows


def summarize(name, rows):
    """Print one line per chart group: cell-weighted share of 'ok' cells."""
    print(f"\n### {name}")
    print(f"{'group':32s} {'charts':>6s} {'median ok%':>11s} {'1 reading ok%':>14s} {'value wrong':>12s} {'row missing':>12s} {'series missing':>15s}")
    for gname, f in GROUPS:
        sel = [r for r in rows if f(r["rec"])]
        if not sel:
            continue
        cells = sum(r["cells"] for r in sel)
        c = Counter()
        for r in sel:
            c.update(r["median_counts"])
        single = sum(r["single_ok"] for r in sel)
        p = lambda x: f"{100 * x / cells:.1f}"  # noqa: E731
        print(f"{gname:32s} {len(sel):6d} {p(c['ok']):>11s} {p(single):>14s} {p(c['value_wrong']):>12s} "
              f"{p(c['row_missing']):>12s} {p(c['series_missing'] + c['unparsed']):>15s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="model folder to test (merged). Omit to only print the stored reference models")
    ap.add_argument("--label", default="model", help="name used in the output file")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--n", type=int, default=9, help="readings per chart")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--no-refs", action="store_true", help="do not print the stored reference models")
    args = ap.parse_args()

    charts = load_split(args.split)
    out_dir = HERE / "out"
    out_dir.mkdir(exist_ok=True)

    if args.model:
        out_file = out_dir / f"readings_{args.label}_{args.split}.jsonl"
        if out_file.exists():
            # already read earlier: reuse (delete the file to read again)
            texts = {json.loads(l)["id"]: json.loads(l)["outputs"] for l in out_file.open()}
            print(f"using the readings already in {out_file}")
        else:
            from readers.qwen_vl import QwenVLLMReader
            reader = QwenVLLMReader(model=args.model, max_new_tokens=args.max_new_tokens)
            outs = reader.read([p for _, p, _ in charts], n=args.n, temperature=args.temperature)
            texts = {rec["id"]: o for (rec, _, _), o in zip(charts, outs)}
            with out_file.open("w") as f:
                for cid, o in texts.items():
                    f.write(json.dumps({"id": cid, "outputs": o}) + "\n")
            print(f"readings saved to {out_file}")
        summarize(f"{args.label} ({args.n} readings, median)", score_texts(charts, texts))

    if not args.no_refs:
        # stored readings of earlier models, scored with exactly the same code
        for name, fname in [("our model before RL (stored, 9 readings)", f"qwen4b_lora_ours_{args.split}.jsonl"),
                            ("Claude Opus 5.5 (stored, 1 reading)", f"claude-opus-5-5_{args.split}.jsonl")]:
            path = ROOT / "frontier_eval/readings" / fname
            if path.exists():
                stored = {json.loads(l)["id"]: json.loads(l)["outputs"] for l in path.open()}
                summarize(name, score_texts(charts, stored))


if __name__ == "__main__":
    main()
