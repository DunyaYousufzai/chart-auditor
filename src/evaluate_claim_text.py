"""How well does the web page check sentences? Benchmark v2 claims, but given as TEXT.

The benchmark checks claims that are already structured ({"type": "max", "series": ..., "x": ...}) and maps the
reading to the true table. The web page only has a sentence and the reading, so it must find the names in the
sentence (claim_text.parse) using the names the model read. This script measures what that costs:

  structured  benchmark way: claims.check(structured claim, reading mapped to the true table)
  text        web way: claim_text.check_text(sentence, reading)  (the benchmark's own sentence)
  paraphrase  web way, the same claim written in other words (3 phrasings per kind, see PHRASES)

Also "parse_oracle": the share of sentences turned back into exactly the original claim when the names are the
true ones (no reading errors), i.e. the parser alone.

    python src/evaluate_claim_text.py --manifest frontier_eval/data/test_v2/manifest.jsonl \
        --readings rl/results/grpo_run1/qwen4b_grpo_step100_colab_test.jsonl --tau 0.03 --out X.json
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from claim_text import check_text, parse
from claims import check, map_reading
from ensemble import combine
from tables import fmt_number, from_csv, parse_model_output

PHRASES = {
    "value": ["{s} reaches {v} at {xn} {x}.", "For {x}, {s} is about {v}.", "{s} equals {v} when {xn} is {x}."],
    "max": ["The highest {s} is at {xn} {x}.", "{s} peaks at {xn} {x}.", "{x} gives the best {s}."],
    "trend_up": ["{s} goes up as {xn} increases.", "{s} rises with {xn}.", "{s} grows when {xn} grows."],
    "trend_down": ["{s} drops as {xn} increases.", "{s} falls with {xn}.", "{s} declines when {xn} grows."],
    "above": ["{a} is higher than {b} for all {xn}.", "{b} is always lower than {a}.", "{a} outperforms {b} across all {xn}."],
    "above_at": ["{a} beats {b} at {xn} {x}.", "At {xn} {x}, {b} is lower than {a}.", "{a} is better than {b} for {x}."],
}


def paraphrase(c, table, rng):
    xn = table.x_name if table.x_name and table.x_name.lower() not in ("x", "") else "x"
    kind = c["type"] if c["type"] != "trend" else f"trend_{c['dir']}"
    tpl = rng.choice(PHRASES[kind])
    return tpl.format(s=c.get("series"), v=fmt_number(round(c.get("v", 0), 6)), x=c.get("x"), xn=xn,
                      a=c.get("a"), b=c.get("b"))


def clean(c):
    """False when the true table has no real names for this claim: placeholder series ("series_1", the chart has
    no legend) or LaTeX code. No reader can write those names, so the sentence cannot be matched; a real user
    writes the names shown on the chart."""
    names = [str(c.get(k)) for k in ("series", "x", "a", "b") if c.get(k) is not None]
    return not any(re.fullmatch(r"series_\d+", n) or "\\" in n for n in names)


def same(c, d):
    keys = ("type", "series", "x", "a", "b", "dir")
    if any(c.get(k) != d.get(k) for k in keys) or d.get("sideways") or d.get("lowest"):
        return False
    return c["type"] != "value" or abs(c["v"] - d["v"]) <= 1e-5 * max(1, abs(c["v"]))  # the sentence rounds to 6 digits


def balanced(rows):
    """rows: [(kind, label, verdict)] -> benchmark balanced accuracy (not_sure / not understood = wrong)."""
    neg = [v for k, l, v in rows if l == "match"]
    caught = defaultdict(list)
    for k, l, v in rows:
        if l == "mismatch":
            caught[k].append(v == "mismatch")
    p = sum(v == "match" for v in neg) / len(neg)
    m = sum(sum(x) / len(x) for x in caught.values()) / len(caught)
    return {"balanced": round((p + m) / 2, 3), "no_error_passed": round(p, 3), "caught_macro": round(m, 3),
            "caught_by_kind": {k: round(sum(x) / len(x), 3) for k, x in sorted(caught.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--readings", required=True)
    ap.add_argument("--tau", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    root = Path(a.manifest).parent.parent
    recs = [json.loads(l) for l in open(a.manifest)]
    recs = [r for r in recs if r["check"] == "claim"]
    reads = {json.loads(l)["id"]: json.loads(l) for l in open(a.readings)}
    tables, meds = {}, {}
    for r in recs:
        cid = r["chart_id"]
        if cid not in tables:
            tables[cid] = from_csv((root / r["table"]).read_text())
            if cid in reads:
                meds[cid] = combine([parse_model_output(t) for t in reads[cid]["outputs"]])[0]
    recs = [r for r in recs if r["chart_id"] in meds]

    out = defaultdict(list)
    parse_ok, n_understood = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    mapped = {}
    for r in recs:
        c, true, med = r["claim"], tables[r["chart_id"]], meds[r["chart_id"]]
        key = (r["kind"], r["label"])
        is_clean = clean(c)
        # parser alone, true names
        p = parse(c["text"], true)
        parse_ok["template"][0] += "claim" in p and same(c, p["claim"])
        parse_ok["template"][1] += 1
        para = paraphrase(c, true, rng)
        pp = parse(para, true)
        parse_ok["paraphrase"][0] += "claim" in pp and same(c, pp["claim"])
        parse_ok["paraphrase"][1] += 1
        if med is None:
            for k in ("structured", "text", "paraphrase"):
                out[k].append((*key, "not_sure"))
            continue
        if r["chart_id"] not in mapped:
            mapped[r["chart_id"]] = map_reading(med, true)
        vs = check(c, mapped[r["chart_id"]], true, tau=a.tau)
        out["structured"].append((*key, vs))
        if is_clean:
            out["structured_clean"].append((*key, vs))
        for k, sent in (("text", c["text"]), ("paraphrase", para)):
            v = check_text(sent, med, tau=a.tau)
            out[k].append((*key, v["verdict"]))
            n_understood[k][0] += v["verdict"] != "not_understood"
            n_understood[k][1] += 1
            if is_clean:
                out[k + "_clean"].append((*key, v["verdict"]))
                n_understood[k + "_clean"][0] += v["verdict"] != "not_understood"
                n_understood[k + "_clean"][1] += 1

    res = {"readings": a.readings, "model": next(iter(reads.values()))["model"], "tau": a.tau,
           "n_claims": len(recs), "n_claims_clean": sum(clean(r["claim"]) for r in recs), "n_charts": len(meds),
           "parse_oracle": {k: round(x / n, 3) for k, (x, n) in parse_ok.items()},
           "understood_on_reading": {k: round(x / n, 3) for k, (x, n) in n_understood.items()},
           **{k: balanced(v) for k, v in out.items()}}
    print(json.dumps({k: v for k, v in res.items() if k != "readings"}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
