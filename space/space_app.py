"""(Not called app.py: the API package is already called app.)
Chart Auditor on a free Hugging Face Space (ZeroGPU). One program serves everything:

  /          the React page (frontend, built with VITE_API_URL="" so it calls this same server)
  /check ... the API (backend/app/main.py), the model reads the chart on a ZeroGPU GPU
  /gradio    a plain Gradio page with the same check (chart + table and/or sentences), as a fallback

The folder of the Space is made by space/build.sh (it copies src/, backend/app and the built page here).
Settings (Space variables): MODEL_REPO (model on the Hub), N_READINGS (9), GPU_SECONDS (60), READER=fake (no model).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "src"), str(HERE)]

os.environ.setdefault("ALLOWED_ORIGINS", "*")
os.environ.setdefault("PRELOAD", "0")
os.environ.setdefault("N_READINGS", "9")
if os.environ.get("READER", "local") != "fake":
    from huggingface_hub import snapshot_download
    os.environ["READER"] = "local"
    os.environ.setdefault("MODEL_PATH", snapshot_download(os.environ.get("MODEL_REPO", "bill1bch/chart-auditor-grpo")))

try:
    import spaces                                    # ZeroGPU: a GPU is lent only while a @spaces.GPU function runs
except ImportError:                                  # on a normal computer: no-op
    class spaces:
        @staticmethod
        def GPU(duration=60):
            return lambda f: f

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app import reader  # noqa: E402
from app.main import app as api, build_result, check_claims, split_claims  # noqa: E402
from tables import from_csv  # noqa: E402

if reader.mode() == "local":
    local = reader.get_local()                       # loaded "on cuda" at start: ZeroGPU emulates CUDA here
    _read = local.read

    @spaces.GPU(duration=int(os.environ.get("GPU_SECONDS", "60")))
    def gpu_read(image_bytes, n, temperature):
        return _read(image_bytes, n, temperature)

    local.read = gpu_read


# ------------------------------------------------------------------ the plain Gradio page (/gradio)
def gradio_check(image_path, table_path, sentences):
    if not image_path:
        return "Upload a chart picture.", None
    paper = from_csv(Path(table_path).read_text(encoding="utf-8-sig")) if table_path else None
    claims = split_claims(sentences)
    if paper is None and not claims:
        return "Add a table (CSV) or at least one sentence.", None
    if paper is None and not reader.using_model():
        return "The demo reader needs a table.", None
    chart, spread, meta = reader.read_chart(Path(image_path).name, Path(image_path).read_bytes(), paper)
    lines = []
    if paper is not None:
        r = build_result(chart, spread, paper, meta)
        lines.append(f"**Table: {r['verdict']}**. {r['note']}")
    rows = [[c["sentence"], c["verdict"], c["understood"] or c["error"]] for c in check_claims(claims, chart)]
    lines.append("**What the model read:**\n\n```\n" + (chart.to_csv() if chart is not None else "nothing") + "\n```")
    return "\n\n".join(lines), rows


with gr.Blocks(title="Chart Auditor") as demo:
    gr.Markdown("# Chart Auditor\nUpload a bar or line chart, and its table (CSV) and/or sentences about it, one per line. "
                "The full page is at [/](/).")
    with gr.Row():
        img = gr.Image(type="filepath", label="Chart (PNG or JPG)")
        with gr.Column():
            tab = gr.File(label="Table (CSV, optional)", file_types=[".csv"], type="filepath")
            txt = gr.Textbox(label="Sentences (optional, one per line)", lines=5)
            btn = gr.Button("Check", variant="primary")
    out = gr.Markdown()
    claims_out = gr.Dataframe(headers=["Sentence", "Verdict", "Understood as"], wrap=True)
    btn.click(gradio_check, [img, tab, txt], [out, claims_out])


app = gr.mount_gradio_app(api, demo, path="/gradio")
web = HERE / "web"
if web.is_dir():                                     # the React page, after the API routes so they keep priority
    app.mount("/", StaticFiles(directory=web, html=True), name="web")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
