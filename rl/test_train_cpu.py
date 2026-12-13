"""Checks that train_grpo.py runs from start to end, WITHOUT a GPU and WITHOUT downloading a model.

It builds a tiny, random Qwen3-VL (a few thousand numbers) and a fake "processor", then runs 2 GRPO
steps on 2 charts. The tiny model writes nonsense, so the real reward would be 0; we replace it by a
random reward just to see that every part (sampling, learning, saving) works.

    python rl/test_train_cpu.py          # takes about 1 minute
"""
import json
import random
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import train_grpo  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration  # noqa: E402

VOCAB = 300
IMG_TOKEN, VSTART, VEND, EOS, PAD = 290, 291, 292, 293, 294


def tiny_model():
    """A random Qwen3-VL with tiny layers."""
    cfg = Qwen3VLConfig(
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                           patch_size=16, spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=64,
                           deepstack_visual_indexes=[0, 1]),
        text_config=dict(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=2048,
                         rope_parameters=dict(rope_type="default", rope_theta=10000.0, mrope_section=[4, 2, 2])),
        image_token_id=IMG_TOKEN, video_token_id=289, vision_start_token_id=VSTART, vision_end_token_id=VEND)
    model = Qwen3VLForConditionalGeneration(cfg)
    model.generation_config.eos_token_id = [EOS]
    model.generation_config.pad_token_id = PAD
    return model


class FakeTok:
    """Just enough of a tokenizer."""
    eos_token_id, pad_token_id = EOS, PAD


class FakeProcessor:
    """Pretends to be the Qwen processor: makes a prompt with 16 image tokens and random image patches."""
    tokenizer = FakeTok()

    def apply_chat_template(self, msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"):
        # a 8x8 patch image -> after 2x2 merging: 16 image tokens
        grid = torch.tensor([[1, 8, 8]])
        ids = [1, 2, VSTART] + [IMG_TOKEN] * 16 + [VEND, 3, 4, 5]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                "pixel_values": torch.randn(64, 3 * 2 * 16 * 16), "image_grid_thw": grid,
                # newer library versions also want a 0/1 mark per token: 1 = image token (the real processor returns it)
                "mm_token_type_ids": torch.tensor([[1 if t == IMG_TOKEN else 0 for t in ids]])}

    def batch_decode(self, ids, skip_special_tokens=True):
        return [" ".join(str(int(t)) for t in row if int(t) < 289) for row in ids]


def main():
    tmp = Path(tempfile.mkdtemp())
    # two fake charts + tables in the repo's manifest layout
    (tmp / "d/images").mkdir(parents=True)
    (tmp / "d/tables").mkdir(parents=True)
    recs = []
    for i in range(2):
        Image.new("RGB", (64, 64), "white").save(tmp / f"d/images/c{i}.png")
        (tmp / f"d/tables/c{i}.csv").write_text("x,a\n1,10\n2,20\n3,30\n")
        recs.append({"id": f"c{i}", "image": f"d/images/c{i}.png", "table": f"d/tables/c{i}.csv"})
    (tmp / "d/manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))

    # replace the model loader and the reward by the tiny/random versions
    model = tiny_model()
    from peft import LoraConfig, get_peft_model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=train_grpo.LORA_TARGETS))
    train_grpo.load_model = lambda args: (model, FakeProcessor())
    train_grpo.reward_from_text = lambda text, true: {"reward": random.random(), "ok": random.random()}

    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    sys.argv = ["train_grpo.py", "--model", "fake", "--train", str(tmp / "d/manifest.jsonl"), "--out", str(tmp / "out"),
                "--device", "cpu", "--max-steps", "2", "--charts-per-step", "2", "--group", "4", "--micro-batch", "2",
                "--max-new-tokens", "12", "--save-every", "1", "--lr", "1e-2"]
    train_grpo.main()

    # did the LoRA numbers change? were the adapters saved? does the log have 2 lines?
    changed = sum(not torch.equal(before[n], p) for n, p in model.named_parameters() if p.requires_grad)
    log = (tmp / "out/grpo_log.jsonl").read_text().strip().splitlines()
    print(f"\nLoRA tensors changed: {changed} of {len(before)}")
    assert changed > 0, "the learning step did not change any LoRA number"
    assert (tmp / "out/adapter_last/adapter_config.json").exists(), "adapter was not saved"
    assert len(log) == 2, "log should have 2 lines"
    print("TRAINING LOOP OK")


if __name__ == "__main__":
    main()
