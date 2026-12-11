"""Run a chart reader on every chart of a manifest and save the raw texts.

    python src/run_reader.py --reader qwen --manifest data/synthetic_v2/val/manifest.jsonl \
        --n 5 --temperature 0.7 --out outputs/readings/qwen4b_val_n5.jsonl

We only save what the model wrote. Parsing, combining and checking happen in
evaluate.py, so we can try many checker settings without running the model again.
The output file can be resumed: ids already in it are skipped.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

from readers import get_reader


def gpu_memory_used_gb():
    """GPU memory in use right now, from nvidia-smi (works for vLLM, whose model lives in another process).
    Note: vLLM reserves gpu_memory_utilization of the card up front, so this shows the reservation."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
        return max(float(x) for x in out.split()) / 1024
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True, choices=["deplot", "unichart", "chartgemma", "qwen", "qwen-hf", "claude", "openai", "gemini", "simulated"])
    ap.add_argument("--model", default=None, help="Hugging Face id or local path")
    ap.add_argument("--manifest", required=True, nargs="+", help="one or more manifests (model is loaded once)")
    ap.add_argument("--root", default=None, help="folder the image paths are relative to (default: manifest/../..)")
    ap.add_argument("--out", required=True, nargs="+", help="one output file per manifest")
    ap.add_argument("--n", type=int, default=1, help="readings per chart")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--task", default="read", choices=["read", "judge"])
    ap.add_argument("--batch", type=int, default=64, help="charts sent to the model at once")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=None, help="shrink images to this many pixels (speed test)")
    ap.add_argument("--quantization", default=None, help="vLLM quantization, e.g. fp8")
    ap.add_argument("--effort", default=None, help="claude only: low / medium / high / xhigh / max")
    ap.add_argument("--detail", default=None, help="openai only: low / high / original / auto")
    ap.add_argument("--workers", type=int, default=None, help="API readers: requests sent in parallel")
    args = ap.parse_args()

    if len(args.manifest) != len(args.out):
        ap.error("give one --out per --manifest")

    jobs = []
    for m, o in zip(args.manifest, args.out):
        manifest = Path(m)
        root = Path(args.root) if args.root else manifest.parent.parent
        records = [json.loads(l) for l in manifest.open()]
        if args.limit:
            records = records[:args.limit]
        out = Path(o)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()
        todo = [r for r in records if r["id"] not in done]
        print(f"{m}: {len(records)} charts, {len(done)} already done, {len(todo)} to read")
        if todo:
            jobs.append((root, out, todo))
    if not jobs:
        return

    kw = {}
    if args.model:
        kw["model"] = args.model
    if args.max_side:
        kw["max_side"] = args.max_side
    if args.quantization:
        kw["quantization"] = args.quantization
    for k in ("effort", "detail", "workers"):
        if getattr(args, k) is not None:
            kw[k] = getattr(args, k)
    t0 = time.time()
    reader = get_reader(args.reader, **kw)
    print(f"model loaded in {time.time() - t0:.0f}s: {reader.name}")

    peak_gb = gpu_memory_used_gb()
    api = args.reader in ("claude", "openai", "gemini")
    extra = {"task": args.task} if args.reader.startswith("qwen") or api else {}
    for root, out, todo in jobs:
        print(f"== {out}")
        with out.open("a") as f:
            for start in range(0, len(todo), args.batch):
                batch = todo[start:start + args.batch]
                paths = [str(root / r["image"].replace("\\", "/")) for r in batch]
                if args.task == "judge":
                    extra["tables"] = [(root / r["paper_table"].replace("\\", "/")).read_text() for r in batch]
                t = time.time()
                texts = reader.read(paths, n=args.n, temperature=args.temperature, seed=args.seed, **extra)
                per_chart = (time.time() - t) / len(batch)
                mem = gpu_memory_used_gb()
                if mem is not None:
                    peak_gb = max(peak_gb or 0, mem)
                for r, p, outs in zip(batch, paths, texts):
                    if outs is None:  # API call failed after retries: leave it out, a rerun tries again
                        continue
                    usage = getattr(reader, "usage", {}).get(p)
                    f.write(json.dumps({"id": r["id"], "reader": args.reader, "model": reader.name,
                                        "task": args.task, "n": args.n, "temperature": args.temperature,
                                        "max_side": args.max_side, "quantization": args.quantization,
                                        "seconds_per_chart": round(per_chart, 3),
                                        "gpu_gb": None if peak_gb is None else round(peak_gb, 2),
                                        **({"usage": usage} if usage else {}),
                                        "outputs": outs}) + "\n")
                f.flush()
                print(f"{start + len(batch)}/{len(todo)}  {per_chart:.2f}s per chart", flush=True)

    if peak_gb is not None:
        print(f"peak GPU memory (nvidia-smi): {peak_gb:.2f} GB")


if __name__ == "__main__":
    main()
