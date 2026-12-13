"""Checks that reward.py is correct. Needs no GPU and no model. Run from the repo root:

    python rl/test_reward.py

Test 1: simple hand-made cases (a perfect reading must give 1.0, a wrong one less, ...).
Test 2: our fast scorer must give EXACTLY the same "ok" count as the slow, already-verified
        fair scorer (prompt_engineering/fair_scorer.py) on the stored readings of the 200 test charts.
        (Test 2 is skipped if the stored readings or the fair scorer are not in the repo.)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "prompt_engineering"))

from reward import reward_from_text, score_table  # noqa: E402
from tables import from_csv, parse_model_output  # noqa: E402

TRUE = from_csv("x,a,b\n1000,10,100\n5000,20,200\n10000,30,300\n")


def check(name, cond):
    """Print PASS/FAIL for one check and remember failures."""
    print(("PASS  " if cond else "FAIL  ") + name)
    if not cond:
        check.failed = True


check.failed = False


def hand_made():
    perfect = "x | a | b\n1000 | 10 | 100\n5000 | 20 | 200\n10000 | 30 | 300"
    r = reward_from_text(perfect, TRUE)["reward"]
    check(f"perfect reading gives 1.0 (got {r:.3f})", abs(r - 1.0) < 1e-9)

    # same numbers, but series names differ and columns are swapped -> still perfect (names are ignored)
    swapped = "x | Foo | Bar\n1000 | 100 | 10\n5000 | 200 | 20\n10000 | 300 | 30"
    check("swapped series with other names is still 1.0", abs(reward_from_text(swapped, TRUE)["reward"] - 1.0) < 1e-9)

    # bars listed in reverse order -> still perfect
    rev = "x | a | b\n10000 | 30 | 300\n5000 | 20 | 200\n1000 | 10 | 100"
    check("reversed row order is still 1.0", abs(reward_from_text(rev, TRUE)["reward"] - 1.0) < 1e-9)

    # wrong x labels (100/500/1000): values are fine, so the reward is only a bit lower
    wrong_x = "x | a | b\n100 | 10 | 100\n500 | 20 | 200\n1000 | 30 | 300"
    r = reward_from_text(wrong_x, TRUE)
    check(f"wrong x labels: 0.84 < reward < 0.86 (got {r['reward']:.3f})", 0.84 < r["reward"] < 0.86)

    # one row missing: 4 of 6 cells survive
    missing = "x | a | b\n1000 | 10 | 100\n5000 | 20 | 200"
    r = reward_from_text(missing, TRUE)
    check(f"missing row: ok = 4/6 (got {r['ok']:.3f}) and reward < 0.67", abs(r["ok"] - 4 / 6) < 1e-9 and r["reward"] < 0.67)

    # missing series
    one_series = "x | a\n1000 | 10\n5000 | 20\n10000 | 30"
    r = reward_from_text(one_series, TRUE)
    check(f"missing series: counted as series_missing (got {dict(r['counts'])})", r["counts"]["series_missing"] == 3)

    # nonsense and empty text give 0
    check("empty text gives 0", reward_from_text("", TRUE)["reward"] == 0.0)
    check("nonsense gives 0", reward_from_text("I cannot read this chart", TRUE)["reward"] == 0.0)

    # partial credit: 10% off is worse than 6% off is worse than exact
    # (we change the biggest value of the chart, 300, because the 5% tolerance is measured against it)
    def one(v):
        t = f"x | a | b\n1000 | 10 | 100\n5000 | 20 | 200\n10000 | 30 | {v}"
        return reward_from_text(t, TRUE)["reward"]
    check(f"closer is better: exact {one(300):.4f} > 6% off {one(318):.4f} > 10% off {one(330):.4f} > 40% off {one(420):.4f}",
          one(300) > one(318) > one(330) > one(420))


def against_fair_scorer():
    try:
        import fair_scorer
    except ImportError:
        print("SKIP  test 2 (prompt_engineering/fair_scorer.py not found)")
        return
    manifest = ROOT / "frontier_eval/data/test_hr/manifest.jsonl"
    readings = ROOT / "frontier_eval/readings/qwen4b_lora_ours_test.jsonl"
    if not manifest.exists() or not readings.exists():
        print("SKIP  test 2 (frontier_eval data not found)")
        return
    truth = {}
    for line in manifest.open():
        r = json.loads(line)
        truth[r["id"]] = from_csv((ROOT / "frontier_eval/data" / r["table"]).read_text())
    diffs, n, skipped = 0, 0, 0
    for line in readings.open():
        rec = json.loads(line)
        true = truth[rec["id"]]
        if len(set(true.rows)) != len(true.rows):        # repeated x labels (11, 11, 12): the old scorer mixes the rows up, ours does not
            skipped += 1
            continue
        for text in rec["outputs"][:3]:                  # 3 readings per chart is enough (and fast)
            read = parse_model_output(text)
            if read is not None and len(set(read.rows)) != len(read.rows):   # same problem on the model's side
                skipped += 1
                continue
            slow = fair_scorer.score_cells(read, true)
            fast = score_table(read, true, soft=False)["counts"]
            n += 1
            if slow["ok"] != fast["ok"]:
                diffs += 1
    check(f"fast scorer = fair scorer on {n} stored readings ({diffs} differences; {skipped} charts or readings with repeated x labels skipped)", diffs == 0)


if __name__ == "__main__":
    hand_made()
    against_fair_scorer()
    print("\nALL GOOD" if not check.failed else "\nSOMETHING FAILED")
    sys.exit(1 if check.failed else 0)
