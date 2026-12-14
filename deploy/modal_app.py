"""Put the Chart Auditor online with Modal (https://modal.com): the model on a GPU that switches itself off when
nobody uses it, and the API next to it. The web page goes on Vercel (see deploy/README.md).

    pip install modal
    modal setup                                   # once: log in to your Modal account
    ALLOWED_ORIGINS=https://<your-page>.vercel.app modal deploy deploy/modal_app.py

Run from the repository root. Modal prints two URLs: ...-model.modal.run (the model, vLLM) and ...-api.modal.run
(the API: give this one to the web page as VITE_API_URL).

Costs: the GPU is paid by the second only while it is on. It starts on the first chart (one to three minutes, the
first time longer: the 16 GB image is pulled) and stops MODEL_IDLE seconds after the last one.
"""
import os

import modal

MODEL_IMAGE = os.environ.get("MODEL_IMAGE", "bill1bch/chart-auditor-model:grpo-step100")
GPU = os.environ.get("GPU", "L4")                   # 24 GB, has FP8; "A10G" also works
MODEL_IDLE = int(os.environ.get("MODEL_IDLE", "300"))  # seconds without requests before the GPU stops

app = modal.App("chart-auditor")

# The same image as docker compose: vLLM with our weights in /model. Its own start command is replaced by ours.
model_image = modal.Image.from_registry(MODEL_IMAGE).entrypoint([])

# The API image: backend/Dockerfile (Python, LaTeX for the "LaTeX file" option, src/ and backend/app).
api_image = modal.Image.from_dockerfile("backend/Dockerfile", context_dir=".").env({
    "ALLOWED_ORIGINS": os.environ.get("ALLOWED_ORIGINS", "*"),
    "N_READINGS": os.environ.get("N_READINGS", "9"),
    "READER_TIMEOUT": "600",  # the first chart waits for the GPU to start
})

VLLM = ("vllm serve /model --served-model-name chart-auditor --host 0.0.0.0 --port 8000 --quantization fp8 "
        "--max-model-len 8192 --limit-mm-per-prompt '{\"image\": 1}' --gpu-memory-utilization 0.85 --seed 0")


@app.function(image=model_image, gpu=GPU, scaledown_window=MODEL_IDLE, timeout=3600, max_containers=1)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=900)
def model():
    import subprocess
    subprocess.Popen(VLLM, shell=True)


# One API container: the LaTeX option keeps the unpacked paper in memory between its two steps.
@app.function(image=api_image, scaledown_window=600, timeout=900, max_containers=1)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def api():
    import sys
    os.environ["READER_URL"] = model.get_web_url().rstrip("/") + "/v1"   # read by app.reader at import
    sys.path[:0] = ["/app/src", "/app"]
    from app.main import app as fastapi_app
    return fastapi_app
