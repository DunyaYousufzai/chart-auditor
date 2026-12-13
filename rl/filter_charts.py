"""STEP 1 of the RL run: find the charts the model can LEARN from.

Why do we need this?
  In GRPO the model reads each chart several times (a "group"). It learns from the DIFFERENCE between
  its good and its bad readings of the SAME chart. If all readings of a chart are perfect, or all are
  bad, there is no difference, so nothing is learned and the time is wasted.
  So we first let the starting model read every chart K times and keep only the charts where the
  readings differ (some better, some worse).

This uses vLLM (very fast: thousands of readings in a few minutes). Run from the repo root:

    python rl/filter_charts.py --model ./chart-auditor-model --train data/hard/hard_train/manifest.jsonl

It writes:
    rl/out/filter_stats.jsonl   one line per chart: the K rewards, their mean and spread (resumable)
    rl/out/keep_ids.json        the ids of the charts to train on  (train_grpo.py reads this)
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from reward import reward_from_text  # noqa: E402
from tables import from_csv  # noqa: E402


def load_charts(manifests):
    """[(chart id, image path, true Table)] from one or more manifest files (same layout as the repo)."""
    charts = []
    for m in manifests:
        m = Path(m)
        root = m.parent.parent                           # image paths in the manifest are relative to this folder
        for line in m.open():
            r = json.loads(line)
            charts.append((r["id"], str(root / r["image"]), from_csv((root / r["table"]).read_text())))
    return charts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder of the model we start from (the merged final model)")
    ap.add_argument("--train", nargs="+", required=True, help="one or more manifest.jsonl files")
    ap.add_argument("--k", type=int, default=8, help="readings per chart (same as the group size in training)")
    ap.add_argument("--temperature", type=float, default=0.8, help="sampling temperature (use the same as in training)")
    ap.add_argument("--min-std", type=float, default=0.05, help="keep a chart only if its rewards spread at least this much")
    ap.add_argument("--max-mean", type=float, default=0.97, help="skip charts that are already almost perfect on average")
    ap.add_argument("--limit", type=int, default=None, help="only look at the first N charts (quick test)")
    ap.add_argument("--chunk", type=int, default=100, help="charts per vLLM call (progress is saved after each call)")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out-dir", default=str(HERE / "out"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "filter_stats.jsonl"

    charts = load_charts(args.train)[: args.limit]
    # resume: skip the charts we already did in an earlier run
    done = {}
    if stats_path.exists():
        for line in stats_path.open():
            r = json.loads(line)
            done[r["id"]] = r
    todo = [c for c in charts if c[0] not in done]
    print(f"{len(charts)} charts, {len(done)} already done, {len(todo)} to do", flush=True)

    if todo:
        # load the model once (vLLM). The reader class comes from the repo (src/readers/qwen_vl.py)
        from readers.qwen_vl import QwenVLLMReader
        reader = QwenVLLMReader(model=args.model, max_new_tokens=args.max_new_tokens)
        t0 = time.time()
        with stats_path.open("a") as f:
            for i in range(0, len(todo), args.chunk):
                part = todo[i:i + args.chunk]
                # outputs[c][k] = k-th reading of chart c
                outputs = reader.read([p for _, p, _ in part], n=args.k, temperature=args.temperature, seed=i)
                for (cid, _, true), texts in zip(part, outputs):
                    rewards = [reward_from_text(t, true)["reward"] for t in texts]
                    rec = {"id": cid, "rewards": [round(r, 4) for r in rewards],
                           "mean": statistics.fmean(rewards), "std": statistics.pstdev(rewards)}
                    done[cid] = rec
                    f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"  {min(i + args.chunk, len(todo))}/{len(todo)} charts   {(time.time() - t0) / 60:.1f} min", flush=True)

    # decide which charts to keep
    ids = [c[0] for c in charts]
    recs = [done[i] for i in ids if i in done]
    keep = [r["id"] for r in recs if r["std"] >= args.min_std and r["mean"] <= args.max_mean]
    (out_dir / "keep_ids.json").write_text(json.dumps(keep))

    # a short summary the user can read
    n = len(recs)
    flat = sum(1 for r in recs if r["std"] < args.min_std)
    print("\n=== summary ===")
    print(f"charts looked at:                      {n}")
    print(f"average reward of the starting model:  {statistics.fmean(r['mean'] for r in recs):.3f}")
    print(f"all readings (almost) the same:        {flat}  ({100 * flat / n:.0f}%)  -> nothing to learn, skipped")
    print(f"KEPT (readings differ):                {len(keep)}  ({100 * len(keep) / n:.0f}%)")
    print(f"ids saved to {out_dir / 'keep_ids.json'}")
    if len(keep) < 300:
        print("WARNING: fewer than 300 charts kept. Make more charts (e.g. --n 6000) or lower --min-std.")


if __name__ == "__main__":
    main()
