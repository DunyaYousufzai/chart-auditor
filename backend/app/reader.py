"""Chart reader used by the API. It turns a chart picture into a table and works on any computer.

Four modes (chosen by the environment variable READER; "auto" picks the first one that is set up):

  local  Our model runs INSIDE this program with plain transformers. Works on a Mac (Apple GPU, "mps"),
         an NVIDIA GPU ("cuda") and, slowly, on a CPU. Needs MODEL_PATH = folder of the merged model
         and `pip install -r backend/requirements-local.txt`.
  vllm   Our model runs in a separate vLLM server (docker compose, NVIDIA GPU). Needs READER_URL.
  fake   No model. For testing the page. It copies the exact numbers and changes one value.

In every mode the chart is read N times (temperature 0.7) and the readings are combined cell by cell into a
median value and a spread, exactly as in the experiments (src/ensemble.py).
"""
import base64
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request

from PIL import Image

from ensemble import combine
from readers.prompts import READ_PROMPT
from tables import parse_model_output

READER_URL = os.environ.get("READER_URL", "").rstrip("/")
READER_MODEL = os.environ.get("READER_MODEL", "chart-auditor")
MODEL_PATH = os.environ.get("MODEL_PATH", "")
READER = os.environ.get("READER", "auto").lower()
TEMPERATURE = float(os.environ.get("READER_TEMPERATURE", "0.7"))
MAX_SIDE = int(os.environ.get("READER_MAX_SIDE", "1280"))   # the model was trained on images up to 1280 px
TIMEOUT = float(os.environ.get("READER_TIMEOUT", "180"))
MAX_NEW_TOKENS = int(os.environ.get("READER_MAX_TOKENS", "1024"))


class ReaderError(Exception):
    """The model could not be reached or wrote nothing usable."""


def mode():
    """'local', 'vllm' or 'fake'."""
    if READER in ("local", "vllm", "fake"):
        return READER
    if MODEL_PATH:
        return "local"
    if READER_URL:
        return "vllm"
    return "fake"


def using_model():
    return mode() != "fake"


# ------------------------------------------------------------------ pictures
def _prepare(image_bytes):
    """Open the picture, make it RGB, shrink it if it is huge."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def _data_url(image_bytes):
    buf = io.BytesIO()
    _prepare(image_bytes).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ mode "local": the model in this program
class LocalReader:
    """Loads the model once and reads charts. Device: NVIDIA GPU, Apple GPU, or CPU (found automatically)."""

    def __init__(self, path):
        # if the Mac GPU lacks an operation, let PyTorch do just that operation on the CPU (must be set before importing torch)
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
        except ImportError as e:
            raise ReaderError("The local reader needs: pip install -r backend/requirements-local.txt") from e
        self.torch = torch
        if torch.cuda.is_available():
            self.device, dtype = "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            self.device, dtype = "mps", torch.bfloat16
        else:
            self.device, dtype = "cpu", torch.float32          # 4 bytes per number: needs about 17 GB of memory
        if self.device == "cuda" and not torch.cuda.is_bf16_supported():
            dtype = torch.float16                               # old GPUs (Colab T4) have no bfloat16
        self.processor = AutoProcessor.from_pretrained(path)
        # device_map={"": device}: put the whole model on this device while loading (no second copy in memory)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, device_map={"": self.device})
        self.model.eval()
        self.lock = threading.Lock()                            # one reading job at a time
        # how many readings are generated at once (more = faster but needs more memory)
        self.chunk = int(os.environ.get("READER_CHUNK", {"cuda": 9, "mps": 3, "cpu": 1}[self.device]))

    def read(self, image_bytes, n, temperature):
        """n readings (texts) of one chart."""
        img = _prepare(image_bytes)
        msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": READ_PROMPT}]}]
        with self.lock:
            inputs = self.processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                        return_dict=True, return_tensors="pt").to(self.model.device)
            texts, left = [], n
            while left > 0:
                k = min(self.chunk, left)
                with self.torch.inference_mode():
                    out = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=True,
                                              temperature=temperature, top_p=0.95, num_return_sequences=k)
                new = out[:, inputs["input_ids"].shape[1]:]          # keep only the newly written tokens
                texts += self.processor.batch_decode(new, skip_special_tokens=True)
                left -= k
                if self.device == "mps":
                    self.torch.mps.empty_cache()                      # give unused Mac GPU memory back
        return texts


_local = None
_local_lock = threading.Lock()


def get_local():
    """The one LocalReader of this program (loaded the first time it is needed)."""
    global _local
    with _local_lock:
        if _local is None:
            if not MODEL_PATH:
                raise ReaderError("Set MODEL_PATH to the folder of the merged model (see docs/web_app.md).")
            _local = LocalReader(MODEL_PATH)
    return _local


def info():
    """What the page shows about the reader."""
    m = mode()
    dev = None
    if m == "local":
        dev = _local.device if _local else "loading"
    return {"mode": m, "device": dev, "loaded": (_local is not None) if m == "local" else True,
            "default_readings": default_readings()}


def default_readings():
    """How many times we read a chart. 9 like in the experiments; only 3 on a laptop (each reading costs time).
    Override with the environment variable N_READINGS."""
    if "N_READINGS" in os.environ:
        return int(os.environ["N_READINGS"])
    if mode() == "local" and _local is not None and _local.device != "cuda":
        return 3
    return 9


# ------------------------------------------------------------------ mode "vllm": a model server
def _ask_server(image_bytes, n, temperature):
    body = {
        "model": READER_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_url(image_bytes)}},
            {"type": "text", "text": READ_PROMPT}]}],
        "n": n, "temperature": temperature, "top_p": 0.95, "max_tokens": MAX_NEW_TOKENS,
    }
    req = urllib.request.Request(READER_URL + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            out = json.load(resp)
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise ReaderError(f"The chart reader at {READER_URL} did not answer ({e}).") from e
    return [c["message"]["content"] for c in out.get("choices", [])]


# ------------------------------------------------------------------ mode "fake"
def _fake(filename, table):
    """Copy the numbers of `table` (the exact ones) and change one value if the file name says 'mismatch'."""
    chart = table.copy()
    if "mismatch" in (filename or "").lower() and len(chart.rows) > 1:
        chart.values[1][0] = round(chart.values[1][0] * 5 / 6, 1)
    return chart, {}


# ------------------------------------------------------------------ the one function the API calls
def read_chart(filename, image_bytes, table, n_readings=None, truth=None):
    """Read a chart picture.
    table  : the paper table (only used by the fake reader, as the numbers to copy)
    truth  : the exact numbers of the chart if we know them (LaTeX option); the fake reader copies these instead
    Returns (chart_table, spread, meta). Raises ValueError if the file is not an image, ReaderError if the model fails."""
    t0 = time.time()
    m = mode()
    if m == "fake":
        chart, spread = _fake(filename, truth if truth is not None else table)
        return chart, spread, {"reader": "fake", "device": None, "readings": 0, "seconds": round(time.time() - t0, 2)}
    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception as e:
        raise ValueError("The chart file is not an image we can open (use PNG or JPG).") from e
    n = n_readings or default_readings()
    if m == "local":
        reader = get_local()
        try:
            texts = reader.read(image_bytes, n, TEMPERATURE)
        except ReaderError:
            raise
        except Exception as e:                      # out of memory and similar
            raise ReaderError(f"The model failed on this computer ({type(e).__name__}: {e}). "
                              f"Try fewer readings or a smaller chart.") from e
        device = reader.device
    else:
        texts = _ask_server(image_bytes, n, TEMPERATURE)
        device = "vllm server"
    chart, spread, _ = combine([parse_model_output(t) for t in texts])
    if chart is None:
        raise ReaderError("The model could not write this chart as a table.")
    return chart, spread, {"reader": "model", "device": device, "readings": len(texts), "seconds": round(time.time() - t0, 1)}
