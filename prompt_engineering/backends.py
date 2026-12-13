"""The "engines" that run a model on a chart.

All engines have the same method:
    generate(jobs, n, temperature, max_new_tokens, seed) -> list of lists of strings

A "job" is a dict:
    {"image": path_to_png, "system": text or None, "turns": [("user", text), ("assistant", text), ("user", text), ...]}
The first user turn is shown together with the image. The function returns, for every job,
n answers to the LAST user turn.

Engines:
  vllm  fast, needs an NVIDIA GPU (Colab L4/A100, UBELIX). Best choice.
  hf    plain transformers. Slow but simple, and works with 4-bit weights.
"""
import base64
import io
import json
from pathlib import Path

from PIL import Image


def _data_url(path):
    """vLLM wants the image as a text string inside the message (a 'data URL')."""
    img = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------------------
class VLLMBackend:
    def __init__(self, model, quantization=None, max_model_len=8192, gpu_memory_utilization=0.85, **_):
        from vllm import LLM  # imported here so the other engines do not need vllm installed
        self.llm = LLM(model=model, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization,
                       limit_mm_per_prompt={"image": 1},   # one image per chat
                       quantization=quantization, seed=0)

    def generate(self, jobs, n=1, temperature=0.0, max_new_tokens=1024, seed=0):
        from vllm import SamplingParams
        sampling = n > 1 or temperature > 0
        sp = SamplingParams(n=n, temperature=temperature if sampling else 0.0,
                            top_p=0.95 if sampling else 1.0, max_tokens=max_new_tokens, seed=seed)
        convs = []
        for j in jobs:
            msgs = []
            if j["system"]:
                msgs.append({"role": "system", "content": j["system"]})
            for k, (role, text) in enumerate(j["turns"]):
                if role == "user" and k == 0:     # the first user turn carries the image
                    msgs.append({"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": _data_url(j["image"])}},
                        {"type": "text", "text": text}]})
                else:
                    msgs.append({"role": role, "content": text})
            convs.append(msgs)
        outs = self.llm.chat(convs, sp, use_tqdm=False)
        return [[o.text for o in out.outputs] for out in outs]


# ---------------------------------------------------------------------------
class HFBackend:
    """Plain transformers. Picks the best chip it finds:
         NVIDIA GPU  -> "cuda", bfloat16 (2 bytes per weight, 4B model = about 8.5 GB)
         Apple chip  -> "mps",  bfloat16 (the Mac GPU; the memory is shared with the rest of the Mac)
         nothing     -> "cpu",  float32  (4 bytes per weight = about 17 GB, very slow)"""
    def __init__(self, model, quantization=None, **_):
        import os
        # If the Mac GPU lacks an operation, let PyTorch do just that operation on the CPU instead of crashing.
        # (Must be set BEFORE torch is imported.)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(model)    # resizing + tokenizer settings stored with the model
        if torch.cuda.is_available():
            self.device, dtype = "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.bfloat16
        else:
            self.device, dtype = "cpu", torch.float32
        kw = {}
        if quantization in ("bnb4", "bnb8"):          # optional smaller weights; NVIDIA only (needs bitsandbytes)
            if self.device != "cuda":
                raise SystemExit("--quantization bnb4/bnb8 only works on an NVIDIA GPU. On a Mac leave it out.")
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
                if quantization == "bnb4" else BitsAndBytesConfig(load_in_8bit=True))
        # device_map={"": device} means "put the WHOLE model on this chip, loading it piece by piece".
        # That avoids holding two copies of the weights in memory while loading (important with 16 GB).
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, dtype=dtype, device_map={"": self.device}, **kw)
        self.model.eval()                              # eval = "we only read, we do not train"
        print(f"device={self.device}  weights={self.model.get_memory_footprint() / 2**30:.1f} GiB", flush=True)

    def generate(self, jobs, n=1, temperature=0.0, max_new_tokens=1024, seed=0):
        self.torch.manual_seed(seed)
        sampling = n > 1 or temperature > 0
        results = []
        for j in jobs:                                   # one chart at a time (simple, slow)
            img = Image.open(j["image"]).convert("RGB")
            msgs = []
            if j["system"]:
                msgs.append({"role": "system", "content": [{"type": "text", "text": j["system"]}]})
            for k, (role, text) in enumerate(j["turns"]):
                content = [{"type": "text", "text": text}]
                if role == "user" and k == 0:
                    content = [{"type": "image", "image": img}] + content
                msgs.append({"role": role, "content": content})
            inputs = self.processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt").to(self.model.device)
            with self.torch.inference_mode():
                out = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                          do_sample=sampling,
                                          temperature=temperature if sampling else None,
                                          top_p=0.95 if sampling else None,
                                          num_return_sequences=n)
            new = out[:, inputs["input_ids"].shape[1]:]  # keep only the newly written tokens
            results.append(self.processor.batch_decode(new, skip_special_tokens=True))
            if self.device == "mps":
                self.torch.mps.empty_cache()           # give unused Mac GPU memory back after every chart
        return results





def get_backend(name, **kw):                          # kw may contain model, quantization, device
    if name == "vllm":
        return VLLMBackend(**kw)
    if name == "hf":
        return HFBackend(**kw)
    raise SystemExit(f"unknown backend {name}")
