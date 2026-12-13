"""Why does chart reading fail? Classify every cell of every chart by what went wrong.

The oracle (oracle.py) showed that 96 % of the checker's mistakes come from the reading. This script
looks inside the reading: for each true cell of the chart, what did the reader do with it?

  ok              read within tol (5 %) of the true value
  imprecise       off by tol..15 %: the right point, read too coarsely (typical of unlabelled lines)
  far_off         off by more than 15 % and none of the patterns below
  magnitude       off by a power of ten (x10, /1000, ...): a missed axis multiplier or decimal slip
  series_mixup    equals the value of another series at the same x: legend / colours mixed up
  row_shift       equals the value of the same series at another x: points shifted along the axis
  cell_missing    row and series were found but this cell was left empty
  row_missing     the reader did not write this x at all
  series_missing  the reader did not write this series at all
  unparsed        the reader's output could not be parsed as a table

Gaps use the checker's rule: |read - true| / max(|true|, 5 % of the largest value). A global unit
factor (the checker's find_scale) is applied first, as the checker does.

It also asks which of these causes the false alarms: for every chart whose paper table is the
chart's own data, the checker (tau = 5 %) should say "match"; when it says "mismatch", the flagged
cells are classified and the chart is charged to their most common cause.

    python src/reading_errors.py --manifest data/datikz_pgf/test_hr/manifest.jsonl \
        --readings outputs/readings/X_datikz_hr_test_n9.jsonl --out outputs/results_v4/errors_X.json
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from checker import X_TOL, align, compare, find_scale, orient
from ensemble import combine
from tables import from_csv, parse_model_output

CATS = ["ok", "imprecise", "far_off", "magnitude", "series_mixup", "row_shift",
        "cell_missing", "row_missing", "series_missing", "unparsed"]
POW10 = [10.0 ** k for k in (-3, -2, -1, 1, 2, 3)]


def classify(read, true, tol=0.05, coarse=0.15):
    """{(row, series): category} for every true cell."""
    tc = true.cells()
    if read is None or not read.rows or not read.series:
        return {k: "unparsed" for k in tc}
    read = orient(read, true, X_TOL)
    pairs, row_map, col_map = align(read, true, x_tol=X_TOL, by_value=True)  # evaluator v2
    rc = read.cells()
    got = {b: rc[a] for a, b in pairs if a in rc}
    biggest = max((abs(v) for v in tc.values()), default=1.0) or 1.0
    common = [k for k in got if k in tc]
    scale = find_scale([got[k] for k in common], [tc[k] for k in common]) if common else 1
    rows_found, series_found = set(row_map.values()), set(col_map.values())

    def gap(c, t):
        return abs(c - scale * t) / max(abs(scale * t), 0.05 * scale * biggest, 1e-12)

    out = {}
    for (r, s), t in tc.items():
        if (r, s) not in got:
            out[(r, s)] = ("series_missing" if s not in series_found else
                           "row_missing" if r not in rows_found else "cell_missing")
            continue
        c = got[(r, s)]
        g = gap(c, t)
        if g <= tol:
            out[(r, s)] = "ok"
        elif t != 0 and any(abs(c / (scale * t) - f) <= tol * f for f in POW10):
            out[(r, s)] = "magnitude"
        elif any(gap(c, v) <= tol and gap(v, t) > tol for (r2, s2), v in tc.items() if r2 == r and s2 != s):
            out[(r, s)] = "series_mixup"
        elif any(gap(c, v) <= tol and gap(v, t) > tol for (r2, s2), v in tc.items() if s2 == s and r2 != r):
            out[(r, s)] = "row_shift"
        elif g <= coarse:
            out[(r, s)] = "imprecise"
        else:
            out[(r, s)] = "far_off"
    return out


def shares(counter):
    n = sum(counter.values()) or 1
    return {c: round(counter.get(c, 0) / n, 4) for c in CATS if counter.get(c, 0)}


def bucket_points(n):
    return "1-5" if n <= 5 else "6-10" if n <= 10 else "11-20" if n <= 20 else ">20"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--readings", required=True)
    ap.add_argument("--n-use", type=int, default=None)
    ap.add_argument("--tau", type=float, default=0.05, help="checker tolerance for the false-alarm part")
    ap.add_argument("--out")
    args = ap.parse_args()

    manifest = Path(args.manifest)
    root = manifest.parent.parent
    recs = {json.loads(l)["id"]: json.loads(l) for l in manifest.open()}
    reads = {json.loads(l)["id"]: json.loads(l) for l in open(args.readings)}

    overall = Counter()
    by = defaultdict(Counter)
    chart_worst = Counter()
    fa_cause, fa_any, n_match, n_fa = Counter(), Counter(), 0, 0
    examples = defaultdict(list)
    model = None
    for cid, rd in reads.items():
        rec = recs.get(cid)
        if rec is None:
            continue
        model = rd["model"]
        true = from_csv((root / rec["table"]).read_text())
        med, spread, _ = combine([parse_model_output(t) for t in rd["outputs"][:args.n_use]])
        cats = classify(med, true)
        cc = Counter(cats.values())
        overall.update(cc)
        n_pts = rec.get("n_points") or len(true.rows)
        for key in (f"chart_type={rec.get('chart_type')}", f"value_labels={bool(rec.get('value_labels'))}",
                    f"n_series={'1' if (rec.get('n_series') or 1) == 1 else '2+'}", f"n_points={bucket_points(n_pts)}"):
            by[key].update(cc)
        bad = [c for c in cc if c != "ok"]
        chart_worst[max(bad, key=lambda c: cc[c]) if bad else "ok"] += 1
        for c in bad:
            if len(examples[c]) < 8:
                examples[c].append(cid)

        # false alarms: the paper table is the chart's own data
        if med is not None:
            n_match += 1
            res = compare(med, true, spread, tau=args.tau)
            if res["verdict"] == "mismatch":
                n_fa += 1
                flagged = Counter()
                for cell in res["cells"]:
                    if cell["flag"]:
                        flagged[cats.get((cell["row"], cell["series"]), "far_off")] += 1
                fa_cause[flagged.most_common(1)[0][0]] += 1
                fa_any.update(set(flagged))

    res = {"model": model, "readings": args.readings, "n_use": args.n_use, "n_charts": len(reads),
           "n_cells": sum(overall.values()), "cells": shares(overall),
           "charts_main_problem": shares(chart_worst),
           "cells_by": {k: shares(v) for k, v in sorted(by.items())},
           "cells_by_n": {k: sum(v.values()) for k, v in sorted(by.items())},
           "false_alarms": {"tau": args.tau, "n_charts": n_match, "n_false_alarm": n_fa,
                            "rate": round(n_fa / max(1, n_match), 4),
                            "main_cause": shares(fa_cause), "any_flagged_cell": {
                                c: round(fa_any[c] / max(1, n_fa), 4) for c in CATS if fa_any[c]}},
           "examples": dict(examples)}
    print(f"{model}  charts={len(reads)} cells={res['n_cells']}")
    print("  cells:", res["cells"])
    print(f"  false alarms {n_fa}/{n_match} = {res['false_alarms']['rate']:.3f}; main cause:",
          res["false_alarms"]["main_cause"])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
