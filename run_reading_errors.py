import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from checker import compare
from ensemble import combine
from reading_errors import CATS, bucket_points, classify, shares
from tables import from_csv, parse_model_output


def resolve_rel(manifest_path: Path, rel_str: str) -> Path:
    norm = str(rel_str).replace("\\", "/").lstrip("/")
    for base in (manifest_path.parent, manifest_path.parent.parent):
        p = base / norm
        if p.exists():
            return p
    return manifest_path.parent / norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--readings", required=True)
    ap.add_argument("--n-use", type=int, default=None)
    ap.add_argument("--tau", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifest = Path(args.manifest)
    recs = {}
    for line in manifest.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            recs[r["id"]] = r

    reads = {}
    for line in Path(args.readings).open(encoding="utf-8"):
        if line.strip():
            rd = json.loads(line)
            reads[rd["id"]] = rd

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
        model = rd.get("model")
        tbl_path = resolve_rel(manifest, rec["table"])
        true = from_csv(tbl_path.read_text(encoding="utf-8"))
        med, spread, _ = combine([parse_model_output(t) for t in rd["outputs"][: args.n_use]])
        cats = classify(med, true)
        cc = Counter(cats.values())
        overall.update(cc)
        n_pts = rec.get("n_points") or len(true.rows)
        for key in (
            f"chart_type={rec.get('chart_type')}",
            f"value_labels={bool(rec.get('value_labels'))}",
            f"n_series={'1' if (rec.get('n_series') or 1) == 1 else '2+'}",
            f"n_points={bucket_points(n_pts)}",
        ):
            by[key].update(cc)
        bad = [c for c in cc if c != "ok"]
        chart_worst[max(bad, key=lambda c: cc[c]) if bad else "ok"] += 1
        for c in bad:
            if len(examples[c]) < 8:
                examples[c].append(cid)

        if med is not None:
            n_match += 1
            res = compare(med, true, spread, tau=args.tau)
            if res["verdict"] == "mismatch":
                n_fa += 1
                flagged = Counter()
                for cell in res["cells"]:
                    if cell["flag"]:
                        flagged[cats.get((cell["row"], cell["series"]), "far_off")] += 1
                if flagged:
                    fa_cause[flagged.most_common(1)[0][0]] += 1
                fa_any.update(set(flagged))

    res = {
        "model": model,
        "readings": args.readings,
        "n_use": args.n_use,
        "n_charts": len(reads),
        "n_cells": sum(overall.values()),
        "cells": shares(overall),
        "charts_main_problem": shares(chart_worst),
        "cells_by": {k: shares(v) for k, v in sorted(by.items())},
        "cells_by_n": {k: sum(v.values()) for k, v in sorted(by.items())},
        "false_alarms": {
            "tau": args.tau,
            "n_charts": n_match,
            "n_false_alarm": n_fa,
            "rate": round(n_fa / max(1, n_match), 4),
            "main_cause": shares(fa_cause),
            "any_flagged_cell": {c: round(fa_any[c] / max(1, n_fa), 4) for c in CATS if fa_any[c]},
        },
        "examples": dict(examples),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{model}  charts={len(reads)} cells={res['n_cells']}")
    print("  cells:", res["cells"])
    print(f"  false alarms {n_fa}/{n_match} = {res['false_alarms']['rate']:.3f}; main cause:", res["false_alarms"]["main_cause"])
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
