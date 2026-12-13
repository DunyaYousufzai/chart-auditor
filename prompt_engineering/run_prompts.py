"""Run one or more prompt variants with ONE model on the charts, and save what the model wrote.

Example (base model, all prompts, test charts, 1 reading each):
    python prompt_engineering/run_prompts.py --model Qwen/Qwen3-VL-4B-Instruct --label base4b \
           --prompts all --split test --backend vllm

Example (our trained model, folder pulled from Docker):
    python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours \
           --prompts baseline notes_labels --split test --backend vllm

Results go to prompt_engineering/results/<label>/<prompt>__<split>.jsonl  (one line per chart:
{"id", "outputs": [final tables], "notes": [answers of the earlier steps], ...}).
If we stop the run and start it again, charts that are already in the file are skipped.
Scoring is a separate script (score_prompts.py), so we never need to rerun a model to change the scoring.
"""
import argparse
import json
import time
from pathlib import Path

from backends import get_backend
from prompts import get_variants

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def load_charts(split, data_root, limit):
    """Read the list of charts (id + image path) of the frontier_eval split."""
    manifest = Path(data_root) / f"{split}_hr" / "manifest.jsonl"
    recs = [json.loads(l) for l in manifest.open()]
    if limit:
        recs = recs[:limit]
    return [{"id": r["id"], "image": str(Path(data_root) / r["image"])} for r in recs]


def run_variant(engine, variant, charts, out_path, n, temperature, max_new_tokens, batch, seed):
    """Run ONE prompt variant on all charts; append results to out_path as we go."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():                                   # resume: remember which charts are finished
        done = {json.loads(l)["id"] for l in out_path.open()}
    todo = [c for c in charts if c["id"] not in done]
    print(f"[{variant.name}] {len(done)} already done, {len(todo)} to do", flush=True)
    t0 = time.time()

    with out_path.open("a") as f:
        for b in range(0, len(todo), batch):                # work in small batches so a crash loses little
            chunk = todo[b:b + batch]
            # one "conversation" per chart; we add one step (user message) at a time
            jobs = [{"image": c["image"], "system": variant.system, "turns": []} for c in chunk]
            notes = [[] for _ in chunk]                     # answers of the earlier (thinking) steps
            finals = None
            for k, step_text in enumerate(variant.steps):
                for j in jobs:
                    j["turns"].append(("user", step_text))
                last = k == len(variant.steps) - 1
                if not last:
                    # thinking step: no randomness, one answer, and we keep it in the chat history
                    answers = engine.generate(jobs, n=1, temperature=0.0, max_new_tokens=max_new_tokens, seed=seed)
                    for j, a, nt in zip(jobs, answers, notes):
                        j["turns"].append(("assistant", a[0]))
                        nt.append(a[0])
                else:
                    # final step: n answers (n>1 needs temperature>0)
                    finals = engine.generate(jobs, n=n, temperature=temperature,
                                             max_new_tokens=max_new_tokens, seed=seed)
            for c, fin, nt in zip(chunk, finals, notes):
                f.write(json.dumps({"id": c["id"], "prompt": variant.name, "outputs": fin, "notes": nt}) + "\n")
            f.flush()
            print(f"[{variant.name}] {min(b + batch, len(todo))}/{len(todo)} charts, {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face id (Qwen/Qwen3-VL-4B-Instruct) or a local folder")
    ap.add_argument("--label", required=True, help="short name for this model, used as the results folder (e.g. base4b, ours)")
    ap.add_argument("--prompts", nargs="+", default=["baseline"], help="variant names or 'all' (see: python prompts.py)")
    ap.add_argument("--split", default="test", choices=["test", "val"], help="test = 200 charts, val = 100 charts")
    ap.add_argument("--data-root", default=str(REPO / "frontier_eval" / "data"))
    ap.add_argument("--backend", default="vllm", choices=["vllm", "hf", "fake"])
    ap.add_argument("--quantization", default=None, help="vllm: fp8 | hf: bnb4 or bnb8")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="hf backend only. mps = Apple GPU (Mac)")
    ap.add_argument("--n", type=int, default=1, help="readings per chart (the repo uses 9 with temperature 0.7)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32, help="charts per batch")
    ap.add_argument("--limit", type=int, default=None, help="only the first N charts (quick tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    args = ap.parse_args()

    if args.n > 1 and args.temperature == 0:
        ap.error("--n greater than 1 needs --temperature above 0 (otherwise all readings are identical). The repo uses 0.7.")

    variants = get_variants(args.prompts)
    charts = load_charts(args.split, args.data_root, args.limit)
    print(f"{len(charts)} charts, {len(variants)} prompt variant(s), model={args.model}", flush=True)

    # Load the model ONCE, then run every variant with it (loading is the slow part).
    engine = get_backend(args.backend, model=args.model, quantization=args.quantization, device=args.device)
    for v in variants:
        out = Path(args.out_dir) / args.label / f"{v.name}__{args.split}.jsonl"
        run_variant(engine, v, charts, out, args.n, args.temperature, args.max_new_tokens, args.batch, args.seed)
    print("done. Now run: python prompt_engineering/score_prompts.py", flush=True)


if __name__ == "__main__":
    main()
