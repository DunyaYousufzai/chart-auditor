import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCHAO_DISABLE", "1")
os.environ.setdefault("DISABLE_TORCHAO", "1")

import torch
import peft.import_utils as _peft_imports
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor


def _disable_torchao():
    _peft_imports.is_torchao_available = lambda: False
    for mod_name in (
        "peft.tuners.lora.model",
        "peft.tuners.lora.torchao",
        "peft.utils.other",
        "peft.peft_model",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "is_torchao_available"):
            setattr(mod, "is_torchao_available", lambda: False)


_disable_torchao()

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from readers.prompts import READ_PROMPT
from rl_reward import compute_reading_reward
from tables import from_csv

LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"


def load_manifest_examples(manifest_path: str, limit: int = None, seed: int = 0):
    m = Path(manifest_path)
    root = m.parent.parent
    recs = []
    with m.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            img_rel = str(r["image"]).replace("\\", "/")
            tbl_rel = str(r["table"]).replace("\\", "/")
            img_path = root / img_rel
            tbl_path = root / tbl_rel
            if not img_path.exists() or not tbl_path.exists():
                continue
            recs.append({
                "id": r.get("id", ""),
                "image": str(img_path),
                "true_table": from_csv(tbl_path.read_text(encoding="utf-8")),
                "value_labels": bool(r.get("value_labels", False)),
                "chart_type": r.get("chart_type", "unknown"),
            })
    rng = random.Random(seed)
    rng.shuffle(recs)
    if limit:
        recs = recs[:limit]
    return recs


def sample_batch(no_label_pool, label_pool, batch_size: int, no_label_ratio: float, rng: random.Random):
    n_no = min(len(no_label_pool), int(round(batch_size * no_label_ratio)))
    n_yes = min(len(label_pool), batch_size - n_no)
    n_no = min(len(no_label_pool), batch_size - n_yes)
    batch = []
    if n_no > 0:
        batch.extend(rng.sample(no_label_pool, n_no))
    if n_yes > 0:
        batch.extend(rng.sample(label_pool, n_yes))
    rng.shuffle(batch)
    return batch


def open_image(path: str, max_side: int):
    img = Image.open(path).convert("RGB")
    if max_side and max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    return img


def build_prompt_inputs(processor, img: Image.Image, device):
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": READ_PROMPT}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = processor(text=[text], images=[img], return_tensors="pt", padding=True)
    return {k: v.to(device) for k, v in enc.items()}


def sequence_logprobs_and_entropy(model, prompt_enc, gen_ids: torch.Tensor, pad_token_id=None):
    """Calcula log-probabilidades y entropía media por token de la secuencia generada."""
    prompt_len = prompt_enc["input_ids"].shape[1]
    gen_len = gen_ids.shape[1]
    full_ids = torch.cat([prompt_enc["input_ids"], gen_ids], dim=1)
    attention_mask = torch.ones_like(full_ids, dtype=prompt_enc["attention_mask"].dtype)

    fwd_kwargs = {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
    }
    for k, v in prompt_enc.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if k == "mm_token_type_ids" and isinstance(v, torch.Tensor) and v.ndim == 2 and v.shape[1] == prompt_len:
            pad_tt = torch.zeros((v.shape[0], gen_len), dtype=v.dtype, device=v.device)
            fwd_kwargs[k] = torch.cat([v, pad_tt], dim=1)
        else:
            fwd_kwargs[k] = v

    outputs = model(**fwd_kwargs)
    logits = outputs.logits[:, prompt_len - 1 : -1, :].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    probs = torch.softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)

    token_lp = log_probs.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
    if pad_token_id is not None:
        mask = (gen_ids != pad_token_id).float()
    else:
        mask = torch.ones_like(gen_ids, dtype=torch.float32)

    valid_tokens = mask.sum().clamp(min=1.0)
    mean_lp = (token_lp * mask).sum() / valid_tokens
    mean_ent = (entropy * mask).sum() / valid_tokens
    return mean_lp, mean_ent


@torch.no_grad()
def evaluate_subset(model, processor, examples, max_side: int, max_new_tokens: int, device):
    model.eval()
    rewards, rel_errs, parsed_list, nolabel_rewards = [], [], [], []
    for ex in examples:
        img = open_image(ex["image"], max_side)
        p_enc = build_prompt_inputs(processor, img, device)
        prompt_len = p_enc["input_ids"].shape[1]
        out_ids = model.generate(
            **p_enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
        gen_ids = out_ids[:, prompt_len:]
        txt = processor.tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        info = compute_reading_reward(txt, ex["true_table"])
        rewards.append(info["reward"])
        rel_errs.append(info["mean_rel_err"])
        parsed_list.append(info["parsed"])
        if not ex["value_labels"]:
            nolabel_rewards.append(info["reward"])
    model.train()
    return {
        "val_reward": sum(rewards) / max(1, len(rewards)),
        "val_nolabel_reward": sum(nolabel_rewards) / max(1, len(nolabel_rewards)),
        "val_mean_rel_err": sum(rel_errs) / max(1, len(rel_errs)),
        "val_parsed": sum(parsed_list) / max(1, len(parsed_list)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    ap.add_argument("--train-manifest", required=True)
    ap.add_argument("--val-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--no-label-ratio", type=float, default=0.75)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-side", type=int, default=768)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--entropy-coef", type=float, default=0.01)
    ap.add_argument("--beta-kl", type=float, default=0.02)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--val-limit", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    log_f = (out_dir / "log.jsonl").open("a", encoding="utf-8")

    train_all = load_manifest_examples(args.train_manifest, seed=args.seed)
    val_all = load_manifest_examples(args.val_manifest, limit=args.val_limit, seed=args.seed)
    no_label_pool = [e for e in train_all if not e["value_labels"]]
    label_pool = [e for e in train_all if e["value_labels"]]
    print(f"Loaded train={len(train_all)} (no_label={len(no_label_pool)}, label={len(label_pool)}), val={len(val_all)}", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(args.model)
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
        processor.tokenizer.pad_token_id = pad_token_id

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        dtype=dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False

    model = get_peft_model(
        model,
        LoraConfig(
            r=args.r,
            lora_alpha=args.alpha,
            lora_dropout=args.dropout,
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    _disable_torchao()
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    v0 = evaluate_subset(model, processor, val_all, args.max_side, args.max_new_tokens, device)
    print(f"step 0 | val_reward={v0['val_reward']:.4f} | val_nolabel={v0['val_nolabel_reward']:.4f} | val_rel_err={v0['val_mean_rel_err']:.4f}", flush=True)
    log_f.write(json.dumps({"step": 0, **v0}) + "\n")
    log_f.flush()
    best_val = v0["val_nolabel_reward"]

    model.train()
    step = 0
    t0 = time.time()
    optimizer.zero_grad(set_to_none=True)

    while step < args.max_steps:
        step_rewards = []
        step_rel_errs = []
        step_parsed = []
        step_ents = []
        step_kls = []

        for _ in range(args.grad_accum):
            batch = sample_batch(no_label_pool, label_pool, args.batch_size, args.no_label_ratio, rng)
            for ex in batch:
                img = open_image(ex["image"], args.max_side)
                p_enc = build_prompt_inputs(processor, img, device)
                prompt_len = p_enc["input_ids"].shape[1]

                model.eval()
                with torch.no_grad():
                    gen_out = model.generate(
                        **p_enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=True,
                        temperature=args.temperature,
                        top_p=0.95,
                        num_return_sequences=args.num_generations,
                        pad_token_id=pad_token_id,
                    )
                model.train()

                cand_ids_list = [gen_out[g : g + 1, prompt_len:] for g in range(args.num_generations)]
                cand_texts = [processor.tokenizer.decode(c[0], skip_special_tokens=True) for c in cand_ids_list]
                cand_infos = [compute_reading_reward(txt, ex["true_table"]) for txt in cand_texts]
                raw_r = [inf["reward"] for inf in cand_infos]
                mean_r = sum(raw_r) / max(1, len(raw_r))
                std_r = math.sqrt(sum((x - mean_r) ** 2 for x in raw_r) / max(1, len(raw_r)))
                advs = [(x - mean_r) / (std_r + 1e-5) for x in raw_r]

                weight_factor = 1.25 if not ex["value_labels"] else 0.75
                denom = args.grad_accum * len(batch) * args.num_generations

                for g_idx, c_ids in enumerate(cand_ids_list):
                    mean_lp, mean_ent = sequence_logprobs_and_entropy(model, p_enc, c_ids, pad_token_id=pad_token_id)

                    if args.beta_kl > 0.0:
                        was_training = model.training
                        model.eval()
                        with model.disable_adapter(), torch.no_grad():
                            ref_lp, _ = sequence_logprobs_and_entropy(model, p_enc, c_ids, pad_token_id=pad_token_id)
                        if was_training:
                            model.train()
                        kl_excess = torch.clamp(mean_lp - ref_lp.detach(), min=0.0)
                        kl_pen = args.beta_kl * kl_excess
                        kl_val = kl_excess.item()
                    else:
                        kl_pen = 0.0
                        kl_val = 0.0

                    pg_loss = -(advs[g_idx] * weight_factor) * mean_lp - args.entropy_coef * mean_ent + kl_pen
                    (pg_loss / denom).backward()

                    step_rewards.append(raw_r[g_idx])
                    step_rel_errs.append(cand_infos[g_idx]["mean_rel_err"])
                    step_parsed.append(cand_infos[g_idx]["parsed"])
                    step_ents.append(mean_ent.item())
                    step_kls.append(kl_val)

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        mem_gb = torch.cuda.max_memory_allocated() / (2**30) if torch.cuda.is_available() else 0.0
        elapsed = time.time() - t0
        rec = {
            "step": step,
            "train_reward": sum(step_rewards) / max(1, len(step_rewards)),
            "train_rel_err": sum(step_rel_errs) / max(1, len(step_rel_errs)),
            "train_parsed": sum(step_parsed) / max(1, len(step_parsed)),
            "entropy": sum(step_ents) / max(1, len(step_ents)),
            "kl": sum(step_kls) / max(1, len(step_kls)),
            "gpu_gb": round(mem_gb, 2),
            "elapsed_min": round(elapsed / 60.0, 2),
        }
        print(
            f"step {step}/{args.max_steps} | r={rec['train_reward']:.4f} | rel_err={rec['train_rel_err']:.4f} | "
            f"kl={rec['kl']:.4f} | parsed={rec['train_parsed']:.2f} | mem={rec['gpu_gb']:.1f}GB | {rec['elapsed_min']:.1f}m",
            flush=True,
        )
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

        if step % args.eval_every == 0 or step == args.max_steps:
            ev = evaluate_subset(model, processor, val_all, args.max_side, args.max_new_tokens, device)
            print(
                f"  [val step {step}] reward={ev['val_reward']:.4f} | nolabel={ev['val_nolabel_reward']:.4f} | "
                f"rel_err={ev['val_mean_rel_err']:.4f}",
                flush=True,
            )
            log_f.write(json.dumps({"step": step, **ev}) + "\n")
            log_f.flush()
            if ev["val_nolabel_reward"] >= best_val:
                best_val = ev["val_nolabel_reward"]
                model.save_pretrained(out_dir / "adapter_best")

    model.save_pretrained(out_dir / "adapter_last")
    processor.save_pretrained(out_dir / "adapter_last")
    log_f.close()
    print(f"Terminado en {(time.time() - t0)/60:.1f} min. Mejor val_nolabel_reward: {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
