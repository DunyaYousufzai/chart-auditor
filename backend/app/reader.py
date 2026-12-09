"""Chart reader used by the API.

With READER_URL set (for example http://model:8000/v1), the chart is sent to our fine-tuned model,
served by vLLM with an OpenAI-compatible API (see docker/model.Dockerfile). The model reads the chart
N_READINGS times (temperature 0.7) and the readings are combined cell by cell: median value and spread,
exactly as in the experiments (src/ensemble.py).

Without READER_URL a FAKE reader is used, so the page can be tested without a GPU: it copies the table
and changes one value when the chart's file name contains "mismatch".
"""
import base64
import io
import json
import os
import urllib.error
import urllib.request

from PIL import Image

from ensemble import combine
from readers.prompts import READ_PROMPT
from tables import parse_model_output

READER_URL = os.environ.get("READER_URL", "").rstrip("/")
READER_MODEL = os.environ.get("READER_MODEL", "chart-auditor")
N_READINGS = int(os.environ.get("N_READINGS", "9"))
TEMPERATURE = float(os.environ.get("READER_TEMPERATURE", "0.7"))
MAX_SIDE = int(os.environ.get("READER_MAX_SIDE", "1280"))  # the model was trained on images up to 1280 px
TIMEOUT = float(os.environ.get("READER_TIMEOUT", "180"))


class ReaderError(Exception):
    """The model could not be reached or wrote nothing usable."""


def using_model():
    return bool(READER_URL)


def _data_url(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ask_model(image_bytes):
    """Return the N texts the model wrote for this chart."""
    body = {
        "model": READER_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": _data_url(image_bytes)}},
            {"type": "text", "text": READ_PROMPT}]}],
        "n": N_READINGS,
        "temperature": TEMPERATURE,
        "top_p": 0.95,
        "max_tokens": 1024,
    }
    req = urllib.request.Request(READER_URL + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            out = json.load(resp)
    except (urllib.error.URLError, TimeoutError, ValueError) as e:
        raise ReaderError(f"The chart reader at {READER_URL} did not answer ({e}).") from e
    return [c["message"]["content"] for c in out.get("choices", [])]


def read_chart(filename, image_bytes, table):
    """Returns (chart_table, spread): the median of the readings and the spread of each cell.
    Raises ValueError if the file is not an image, ReaderError if the model fails."""
    if not READER_URL:
        return _fake(filename, table)
    try:
        Image.open(io.BytesIO(image_bytes)).verify()
    except Exception as e:
        raise ValueError("The chart file is not an image we can open (use PNG or JPG).") from e
    texts = _ask_model(image_bytes)
    chart, spread, _ = combine([parse_model_output(t) for t in texts])
    if chart is None:
        raise ReaderError("The model could not write this chart as a table.")
    return chart, spread


def _fake(filename, table):
    chart = table.copy()
    if "mismatch" in (filename or "").lower() and len(chart.rows) > 1:
        chart.values[1][0] = round(chart.values[1][0] * 5 / 6, 1)
    return chart, {}
