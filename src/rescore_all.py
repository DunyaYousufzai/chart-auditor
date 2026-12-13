"""Score every saved result again with the current evaluator (used for evaluator v2, December 2026).

No model runs: each result JSON records which manifest and readings it scored, so we run the same
script (evaluate.py, evaluate_v2.py, reading_errors.py, abstain.py or oracle.py) on the same readings
and overwrite the JSON. The validation files (for tuning tau) follow the test files' names
(test_hr -> val_hr, _test_ -> _val_). git diff then shows exactly which numbers moved.

    python src/rescore_all.py docs/results/gains_json/*.json frontier_eval/results/*.json
    python src/rescore_all.py --dry-run docs/results/v2_json/*.json     # only print the commands
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def local(path):
    """Paths recorded on the cluster or in a scratch folder -> paths in this checkout."""
    p = str(path)
    if "frontier_eval/" in p:
        p = "frontier_eval/" + p.split("frontier_eval/", 1)[1]
        if p.startswith("frontier_eval/") and "/readings/" not in p and "/data/" not in p:
            p = "frontier_eval/readings/" + Path(p).name
    elif "claude_check/" in p:
        p = "frontier_eval/readings/" + Path(p).name
    p = re.sub(r"^.*?(outputs/readings/)", r"\1", p)
    return p


def to_val(path):
    p = re.sub(r"/test(_[a-z0-9_]+)?/", r"/val\1/", path)
    return p.replace("_test_", "_val_").replace("_test.jsonl", "_val.jsonl")


def command(f, d):
    py = [sys.executable]
    if "detection_fixed" in d or "detection_B0" in d:           # evaluate.py (benchmark v1)
        m, r = local(d["manifest"]), local(d["readings"])
        cmd = py + ["src/evaluate.py", "--manifest", m, "--readings", r,
                    "--val-manifest", to_val(m), "--val-readings", to_val(r)]
        if d.get("n_use"):                                      # same as recorded: harmless when all are used
            cmd += ["--n-use", str(d["n_use"])]
        return cmd
    if "tau_claim" in d and "summary" in d:                     # evaluate_v2.py (benchmark v2)
        m, r = local(d["manifest"]), local(d["readings"])
        cmd = py + ["src/evaluate_v2.py", "--manifest", m, "--readings", r,
                    "--val-manifest", to_val(m), "--val-readings", to_val(r)]
        if d.get("subset"):
            cmd += ["--subset", d["subset"]]
        if d.get("oracle"):
            cmd += ["--oracle"]
        if d.get("n_use"):
            cmd += ["--n-use", str(d["n_use"])]
        return cmd
    if "curves" in d:                                           # abstain.py
        r = local(d["readings"])
        m = "data/datikz_pgf/test_v2/manifest.jsonl"
        return py + ["src/abstain.py", "--manifest", m, "--readings", r,
                     "--val-manifest", to_val(m), "--val-readings", to_val(r)]
    if "cells" in d and "false_alarms" in d:                    # reading_errors.py
        r = local(d["readings"])
        m = ("frontier_eval/data/test_hr/manifest.jsonl" if r.startswith("frontier_eval")
             else "data/datikz_pgf/test_hr/manifest.jsonl")
        cmd = py + ["src/reading_errors.py", "--manifest", m, "--readings", r]
        if d.get("n_use"):
            cmd += ["--n-use", str(d["n_use"])]
        return cmd
    if "sweep" in d:                                            # oracle.py
        m, r = local(d["manifest"]), local(d["model"]["readings"])
        return py + ["src/oracle.py", "--manifest", m, "--val-manifest", to_val(m),
                     "--readings", r, "--val-readings", to_val(r)]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    bad = []
    for name in args.files:
        f = Path(name)
        d = json.loads(f.read_text())
        cmd = command(f, d)
        if cmd is None:
            print(f"skip {f} (not a result file)")
            continue
        cmd += ["--out", str(f)]
        print(" ".join(cmd), flush=True)
        if args.dry_run:
            continue
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode:
            bad.append(str(f))
            print(out.stderr[-1500:], flush=True)
    if bad:
        print("FAILED:", *bad, sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
