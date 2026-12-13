"""Can the system tell when it cannot read a chart? Abstain on the most doubtful checks.

We read every chart N times (N = 9, temperature 0.7). When the readings disagree, the model is unsure,
and that is where its mistakes are. Instead of giving a verdict anyway, the system can answer
"not sure, check by hand" for the most doubtful checks. This script measures how much that helps.

Doubt signals, per check of benchmark v2 (bench_v2.py):
  votes   1 - share of the N single readings whose own verdict equals the verdict of the median reading
  spread  largest relative spread (std over the N readings / value) among the cells the check uses
  random  abstain at random: the baseline any signal must beat

For each signal, checks are sorted from most to least doubtful and the top a % are set aside
(a = 0, 5, ..., 50). On the checks still answered we report the false alarm rate (no-error checks
flagged) and the catch rate (mean over error kinds of the share flagged), as in evaluate_v2.py.

    python src/abstain.py --manifest data/datikz_pgf/test_v2/manifest.jsonl \
        --readings outputs/readings/X_datikz_hr_test_n9.jsonl \
        --val-manifest data/datikz_pgf/val_v2/manifest.jsonl \
        --val-readings outputs/readings/X_datikz_hr_val_n9.jsonl --out outputs/results_v4/abstain_X.json
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from checker import compare
from claims import check, map_reading
from evaluate_v2 import load, tune
from tables import parse_model_output

LEVELS = [i / 100 for i in range(0, 55, 5)]


def single_readings(readings_path, chart_ids):
    out = {}
    for line in open(readings_path):
        rd = json.loads(line)
        if rd["id"] in chart_ids:
            out[rd["id"]] = [parse_model_output(t) for t in rd["outputs"]]
    return out


def table_doubt(res):
    """Doubt of one table check from checker.compare's result: the largest relative spread of the
    flagged cells (or of all cells when none is flagged). The web app uses the same rule."""
    cells = res.get("cells", [])
    flagged = [c["spread"] for c in cells if c["flag"]]
    return max(flagged) if flagged else max((c["spread"] for c in cells), default=0.0)


def doubt(recs, charts, tables, singles, tau_t, tau_c):
    """[(verdict, votes_doubt, spread_doubt)] per check."""
    mapped_med, mapped_single = {}, {}
    out = []
    for r in recs:
        cid = r["chart_id"]
        med, spread = charts[cid]
        true = tables[cid]
        if med is None:
            out.append(("not_sure", 1.0, 1.0))
            continue
        if r["check"] == "table":
            res = compare(med, r["_paper"], spread, tau=tau_t)
            v = res["verdict"]
            s = table_doubt(res)
            votes = [compare(x, r["_paper"], None, tau=tau_t)["verdict"] for x in singles[cid] if x is not None]
        else:
            if cid not in mapped_med:
                mapped_med[cid] = map_reading(med, true)
                mapped_single[cid] = [map_reading(x, true) for x in singles[cid] if x is not None]
            v = check(r["claim"], mapped_med[cid], true, tau=tau_c)
            votes = [check(r["claim"], m, true, tau=tau_c) for m in mapped_single[cid]]
            # spread of the cells the claim talks about
            c = r["claim"]
            if c["type"] == "value":
                keys = [(c["x"], c["series"])]
            elif c["type"] in ("max", "trend"):
                keys = [(row, c["series"]) for row in true.rows]
            else:
                rows = [c["x"]] if c["type"] == "above_at" else true.rows
                keys = [(row, c[k]) for row in rows for k in ("a", "b")]
            s = _rel_spread(mapped_single[cid], keys)
        agree = sum(x == v for x in votes) / len(votes) if votes else 0.0
        out.append((v, 1.0 - agree, s))
    return out


def _rel_spread(maps, keys):
    import statistics
    worst = 0.0
    big = max((abs(x) for m in maps for x in m.values()), default=1.0) or 1.0
    for k in keys:
        xs = [m[k] for m in maps if k in m]
        if len(xs) > 1:
            worst = max(worst, statistics.pstdev(xs) / max(abs(statistics.median(xs)), 0.05 * big))
    return worst


def rates(recs, verdicts):
    """Per check type: false_alarm = no-error checks flagged; not_passed = no-error checks flagged or "not sure"
    (what evaluate_v2.py calls false_alarm); caught = mean over error kinds of the share flagged."""
    out = {}
    for ct in ("table", "claim"):
        neg = [v for r, v in zip(recs, verdicts) if r["check"] == ct and r["label"] == "match"]
        kinds = defaultdict(list)
        for r, v in zip(recs, verdicts):
            if r["check"] == ct and r["label"] == "mismatch":
                kinds[r["kind"]].append(v == "mismatch")
        if not neg or not kinds:
            continue
        fa = sum(v == "mismatch" for v in neg) / len(neg)
        passed = sum(v == "match" for v in neg) / len(neg)
        catch = sum(sum(x) / len(x) for x in kinds.values()) / len(kinds)
        out[ct] = {"false_alarm": round(fa, 4), "not_passed": round(1 - passed, 4), "caught": round(catch, 4),
                   "balanced": round((passed + catch) / 2, 4), "n": len(neg) + sum(len(x) for x in kinds.values())}
    return out


def curves(recs, scored, seed=0):
    res = {}
    rng = random.Random(seed)
    rand = [rng.random() for _ in recs]
    for name, idx in (("votes", 1), ("spread", 2), ("random", None)):
        res[name] = []
        for ct in ("table", "claim"):
            items = [(i, rand[i] if idx is None else scored[i][idx]) for i, r in enumerate(recs) if r["check"] == ct]
            items.sort(key=lambda t: -t[1])
            for a in LEVELS:
                drop = set(i for i, _ in items[:int(round(a * len(items)))])
                keep = [i for i, _ in items if i not in drop]
                rr = rates([recs[i] for i in keep], [scored[i][0] for i in keep]).get(ct)
                if rr:
                    res[name].append({"check": ct, "abstain": a, **rr})
    return res


def val_thresholds(vrecs, vcharts, tau_t, levels=(0.1, 0.2, 0.3)):
    """Doubt threshold that sets aside a share a of the VALIDATION table checks. A fixed threshold is
    what a deployed system (the web app) can use: it does not see the test set."""
    ds = []
    for r in vrecs:
        med, spread = vcharts[r["chart_id"]]
        if r["check"] == "table" and med is not None:
            ds.append(table_doubt(compare(med, r["_paper"], spread, tau=tau_t)))
    ds.sort()
    return {str(a): round(ds[min(len(ds) - 1, int((1 - a) * len(ds)))], 4) for a in levels}


def fixed_threshold(recs, scored, thr):
    """Test scores when table checks with doubt above a validation threshold answer "not sure"."""
    out = {}
    for a, t in thr.items():
        keep = [i for i, r in enumerate(recs) if r["check"] == "table" and scored[i][2] <= t]
        n = sum(r["check"] == "table" for r in recs)
        rr = rates([recs[i] for i in keep], [scored[i][0] for i in keep]).get("table", {})
        out[a] = {"threshold": t, "set_aside": round(1 - len(keep) / max(1, n), 4), **rr}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--readings", required=True)
    ap.add_argument("--val-manifest", required=True)
    ap.add_argument("--val-readings", required=True)
    ap.add_argument("--subset")
    ap.add_argument("--out")
    args = ap.parse_args()

    recs, charts, tables, info = load(args.manifest, args.readings, args.subset)
    vrecs, vcharts, vtables, _ = load(args.val_manifest, args.val_readings)
    tau_t, tau_c = tune(vrecs, vcharts, vtables, "table"), tune(vrecs, vcharts, vtables, "claim")
    singles = single_readings(args.readings, set(charts))
    scored = doubt(recs, charts, tables, singles, tau_t, tau_c)
    thr = val_thresholds(vrecs, vcharts, tau_t)
    res = {"model": info["model"], "readings": args.readings, "n_checks": len(recs), "n_charts": len(charts),
           "tau_table": tau_t, "tau_claim": tau_c, "curves": curves(recs, scored),
           "val_table_thresholds": thr, "fixed_threshold_test": fixed_threshold(recs, scored, thr)}
    print(f"{info['model']}  checks={len(recs)}  tau table={tau_t} claim={tau_c}")
    for name, rows in res["curves"].items():
        for row in rows:
            if row["abstain"] in (0.0, 0.1, 0.2, 0.3):
                print(f"  {name:6s} {row['check']:5s} abstain={row['abstain']:.2f}  false_alarm={row['false_alarm']:.3f}"
                      f"  caught={row['caught']:.3f}  balanced={row['balanced']:.3f}")
    for a, row in res["fixed_threshold_test"].items():
        print(f"  val threshold for {a}: {row}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=2))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
