"""STEP 2 of the RL run: train the chart reader with GRPO.

What GRPO does, in simple words (one "step"):
  1. Pick a few charts.
  2. Let the model read every chart G times (G = 8). It writes a slightly different table each time,
     because we sample with some randomness. These G readings are called a "group".
  3. Score every reading with the reward (reward.py). We know the true table, so this is exact.
  4. Compare the readings inside the group. Better than the group average -> "advantage" > 0.
     Worse than the group average -> "advantage" < 0.
  5. Change the model a little so that readings with positive advantage become MORE likely and
     readings with negative advantage become LESS likely.
We only train a small LoRA add-on (like in the repo's SFT). The big model itself is not changed.

Run from the repo root (after filter_charts.py):

    python rl/train_grpo.py --model ./chart-auditor-model \
        --train data/hard/hard_train/manifest.jsonl --keep rl/out/keep_ids.json

Quick test first (3 steps, about 5 minutes):   add   --max-steps 3 --charts-per-step 1 --group 4
"""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from filter_charts import load_charts  # noqa: E402  (reads manifests -> (id, image path, true table))
from readers.prompts import READ_PROMPT  # noqa: E402  (the exact prompt the model was trained with)
from reward import reward_from_text  # noqa: E402
from train_lora import LORA_TARGETS, open_image  # noqa: E402  (same LoRA layers + image loader as the SFT)


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def build_prompt(processor, image, device):
    """Turn (chart image + READ_PROMPT) into the tensors the model wants. Batch size is 1."""
    # the chat message: one user turn with the image and the instruction text
    msgs = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": READ_PROMPT}]}]
    # the processor writes the chat format, cuts the image into patches and tokenizes everything
    enc = processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                        return_dict=True, return_tensors="pt")
    # move every tensor to the GPU
    return {k: v.to(device) for k, v in enc.items()}


def repeat_prompt(prompt, n):
    """Copy one prompt n times (the same chart read n times). Returns a dict of tensors for model(...)."""
    out = {}
    for k, v in prompt.items():
        if k == "pixel_values":              # image patches of ALL images, stacked on dim 0 -> repeat the whole block
            out[k] = torch.cat([v] * n, dim=0)
        elif k == "image_grid_thw":          # (frames, height, width) of every image -> one row per image
            out[k] = v.repeat(n, 1)
        else:                                # input_ids, attention_mask, ...: batch dimension is dim 0
            out[k] = v.repeat(n, *([1] * (v.dim() - 1)))
    return out


@torch.no_grad()
def sample_group(model, prompt, group, temperature, max_new_tokens, pad_id, eos_ids):
    """Let the model read the chart `group` times. Returns (completion token ids, mask, ended).
    mask is 1 for the tokens the model really wrote (up to and including the first end-of-text token).
    ended is True for the readings that finished by themselves (False = cut off at max_new_tokens)."""
    # generation does not need the "training mode" tricks (gradient checkpointing), so switch to eval mode
    model.eval()
    # sample with randomness. top_k=0 and top_p=1 mean "do not cut the distribution", so the samples come
    # exactly from the model's own distribution (that is what the learning rule assumes)
    out = model.generate(**repeat_prompt(prompt, group), max_new_tokens=max_new_tokens, do_sample=True,
                         temperature=temperature, top_p=1.0, top_k=0, repetition_penalty=1.0,
                         use_cache=True, pad_token_id=pad_id)
    # the output holds prompt + new tokens; keep only the new tokens
    comp = out[:, prompt["input_ids"].shape[1]:]
    # is this token an end-of-text token?
    is_eos = torch.isin(comp, torch.tensor(sorted(eos_ids), device=comp.device))
    # a token counts if no end-of-text token came BEFORE it (the first end-of-text token itself counts)
    mask = ((is_eos.long().cumsum(1) - is_eos.long()) == 0).long()
    return comp, mask, is_eos.any(dim=1)


def completion_logprobs(model, prompt, comp, mask, temperature):
    """log-probability the CURRENT model gives to each token of the completions. Shape: (n, completion length).
    This part has gradients, so we can learn from it."""
    n, C = comp.shape
    P = prompt["input_ids"].shape[1]
    # full sequence = prompt + completion
    kw = repeat_prompt(prompt, n)
    kw["input_ids"] = torch.cat([kw["input_ids"], comp], dim=1)
    # the model must not look at the padding that follows the end-of-text token
    kw["attention_mask"] = torch.cat([kw["attention_mask"], mask], dim=1)
    # any other per-token input of the prompt (some library versions add one) gets zeros for the new tokens
    for k, v in list(kw.items()):
        if k not in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw") and v.dim() == 2 and v.shape[1] == P:
            kw[k] = torch.cat([v, torch.zeros(n, C, dtype=v.dtype, device=v.device)], dim=1)
    try:
        # logits_to_keep = only compute the scores of the last C+1 positions (saves a lot of memory)
        logits = model(**kw, use_cache=False, logits_to_keep=C + 1).logits
    except TypeError:
        # an older library version does not know logits_to_keep: compute all positions
        logits = model(**kw, use_cache=False).logits
    # the score at position t predicts token t+1, so drop the last position and keep the C before it
    logits = logits[:, -(C + 1):-1, :].float() / temperature
    # log-probability of the token that was really written = its score minus the log of the sum of all scores
    return logits.gather(-1, comp.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def load_model(args):
    """Load the model (16-bit numbers), switch on memory saving, and add a fresh LoRA."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    # the processor holds the tokenizer and the image settings; it is saved next to the model
    processor = AutoProcessor.from_pretrained(args.model)
    # 16-bit "bfloat16" numbers: an RTX 4090 supports them (the free Colab T4 does not)
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to(args.device)
    # gradient checkpointing: recompute some numbers in the backward pass instead of storing them (saves memory)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # needed so that gradients can flow into the LoRA layers while checkpointing is on
    model.enable_input_require_grads()
    # no cache while training
    model.config.use_cache = False
    if args.init_adapter:
        # continue an earlier RL run
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        # a fresh LoRA on the same layers as the SFT. dropout is 0 so that the model is the same when sampling and learning
        cfg = LoraConfig(r=args.r, lora_alpha=2 * args.r, lora_dropout=0.0, target_modules=LORA_TARGETS, task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    return model, processor


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="folder of the model we start from (the merged final model)")
    ap.add_argument("--train", nargs="+", required=True, help="one or more manifest.jsonl files")
    ap.add_argument("--keep", default=None, help="keep_ids.json from filter_charts.py (strongly recommended)")
    ap.add_argument("--out", default=str(HERE / "out"), help="where adapters and the log are saved")
    ap.add_argument("--init-adapter", default=None, help="continue from an adapter folder of an earlier RL run")
    ap.add_argument("--steps", type=int, default=250, help="number of GRPO steps")
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many steps (quick test)")
    ap.add_argument("--charts-per-step", type=int, default=4, help="how many charts in one step")
    ap.add_argument("--group", type=int, default=8, help="G: readings per chart")
    ap.add_argument("--micro-batch", type=int, default=2, help="readings processed at once while learning (lower it if the GPU runs out of memory)")
    ap.add_argument("--lr", type=float, default=2e-5, help="learning rate of the LoRA")
    ap.add_argument("--r", type=int, default=16, help="LoRA rank (size of the add-on)")
    ap.add_argument("--temperature", type=float, default=0.8, help="randomness when sampling the readings")
    ap.add_argument("--max-new-tokens", type=int, default=1024, help="longest table the model may write")
    ap.add_argument("--save-every", type=int, default=25, help="save the adapter every N steps")
    ap.add_argument("--device", default="cuda", help="cuda (RTX 4090). 'cpu' is only for tests")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # same random numbers every time we start (so a run can be repeated)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # remember all settings of this run
    (out / "grpo_config.json").write_text(json.dumps(vars(args), indent=2))
    log = (out / "grpo_log.jsonl").open("a")

    # ---- data ----
    charts = load_charts(args.train)
    if args.keep:
        keep = set(json.loads(Path(args.keep).read_text()))
        charts = [c for c in charts if c[0] in keep]
    print(f"{len(charts)} charts to learn from", flush=True)
    if not charts:
        sys.exit("no charts: check --train and --keep")

    # ---- model ----
    model, processor = load_model(args)
    tok = processor.tokenizer
    # ids of the "end of text" tokens: the model stops writing when it produces one of them
    eos = model.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    eos_ids.add(tok.eos_token_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    # only the LoRA numbers are trained. AdamW is the usual optimizer for this
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    total_steps = args.max_steps or args.steps
    order, pos = list(range(len(charts))), 0          # we walk through the charts in random order
    random.shuffle(order)
    history = []                                      # mean reward of every step (to print a moving average)
    t0 = time.time()

    for step in range(1, total_steps + 1):
        # ---------- 1. read the charts and score the readings ----------
        groups, all_rewards, all_ok, n_tokens_written, n_truncated, n_reads = [], [], [], 0, 0, 0
        for _ in range(args.charts_per_step):
            if pos >= len(order):                     # all charts used once -> shuffle and start again
                random.shuffle(order)
                pos = 0
            cid, path, true = charts[order[pos]]
            pos += 1
            # the model's view of this chart
            prompt = build_prompt(processor, open_image(path, None), args.device)
            # G readings of the chart (token ids) and which tokens count
            comp, mask, ended = sample_group(model, prompt, args.group, args.temperature, args.max_new_tokens, pad_id, eos_ids)
            # token ids -> text
            texts = processor.batch_decode(comp, skip_special_tokens=True)
            # the reward of each reading
            res = [reward_from_text(t, true) for t in texts]
            rewards = torch.tensor([r["reward"] for r in res], dtype=torch.float32, device=args.device)
            all_rewards += rewards.tolist()
            all_ok += [r["ok"] for r in res]
            n_tokens_written += int(mask.sum())
            n_reads += args.group
            # a reading is "cut off" if it never wrote an end-of-text token
            n_truncated += int((~ended).sum())
            std = rewards.std(unbiased=False)
            # all readings equally good or bad -> nothing to learn from this chart
            if std < 1e-3:
                continue
            # advantage = how much better than the group average, in units of the group's spread.
            # the 0.02 stops tiny differences from being blown up
            adv = (rewards - rewards.mean()) / (std + 0.02)
            groups.append((prompt, comp, mask, adv))

        # ---------- 2. learn from the readings ----------
        loss_value = 0.0
        if groups:
            model.train()
            opt.zero_grad(set_to_none=True)
            # we divide by the total number of written tokens, so every token counts the same
            total_tokens = sum(int(m.sum()) for _, _, m, _ in groups)
            for prompt, comp, mask, adv in groups:
                for i in range(0, args.group, args.micro_batch):
                    sl = slice(i, i + args.micro_batch)
                    # how likely the current model finds the tokens it wrote
                    logp = completion_logprobs(model, prompt, comp[sl], mask[sl], args.temperature)
                    # policy gradient: raise the probability of good readings (adv > 0), lower it for bad ones (adv < 0)
                    loss = -(adv[sl].unsqueeze(1) * logp * mask[sl]).sum() / total_tokens
                    # add this piece to the gradients (memory is freed after every piece)
                    loss.backward()
                    loss_value += loss.item()
            # stop one strange step from changing the model too much
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            # move the LoRA numbers a small step in the learning direction
            opt.step()
            opt.zero_grad(set_to_none=True)

        # ---------- 3. log ----------
        mean_r = statistics.fmean(all_rewards)
        history.append(mean_r)
        rec = {"step": step, "reward": mean_r, "ok": statistics.fmean(all_ok), "groups_used": len(groups),
               "of": args.charts_per_step, "avg_tokens": n_tokens_written / max(1, n_reads), "cut_off": n_truncated,
               "loss": loss_value, "minutes": (time.time() - t0) / 60,
               "gpu_gb": torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else 0.0}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        recent = statistics.fmean(history[-10:])
        eta = (time.time() - t0) / step * (total_steps - step) / 60
        print(f"step {step}/{total_steps}  reward {mean_r:.3f} (last 10: {recent:.3f})  ok-cells {rec['ok']:.3f}  "
              f"groups used {len(groups)}/{args.charts_per_step}  tokens {rec['avg_tokens']:.0f}  "
              f"mem {rec['gpu_gb']:.1f} GB  eta {eta:.0f} min", flush=True)

        # ---------- 4. save ----------
        if step % args.save_every == 0 or step == total_steps:
            model.save_pretrained(out / f"adapter_step{step}")
            model.save_pretrained(out / "adapter_last")
            print(f"  saved adapter at step {step}", flush=True)

    print(f"done in {(time.time() - t0) / 60:.1f} min. Last adapter: {out / 'adapter_last'}")


if __name__ == "__main__":
    main()
