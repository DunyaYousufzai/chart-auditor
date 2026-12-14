import sys
from pathlib import Path

# The checker and table code live in src/ (shared with the experiments).
# In Docker they are copied to /app/src; when run from the repo they are in ../../src.
for p in (Path(__file__).resolve().parents[1] / "src", Path(__file__).resolve().parents[2] / "src"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import os  # noqa: E402
import threading  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.concurrency import run_in_threadpool  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from abstain import table_doubt  # noqa: E402
from app import latex_tools  # noqa: E402
from app import reader  # noqa: E402
from app.evaluation import evaluation  # noqa: E402
from app.reader import ReaderError, read_chart  # noqa: E402
from checker import compare  # noqa: E402
from claim_text import check_text  # noqa: E402
from tables import from_csv  # noqa: E402

# Tolerance of the checker: 5 %, the value picked on the validation charts for our model (benchmark v2, tables).
TAU = float(os.environ.get("CHECK_TAU", "0.05"))
# Abstention: when the readings disagree too much on the cells that decide the verdict, answer "not sure"
# instead of match/mismatch. The doubt is abstain.table_doubt (largest relative spread of the flagged cells, or of
# all cells). The threshold sets aside the 20 % most doubtful table checks of the VALIDATION charts
# (docs/results/abstain_json/lora_qwen4b_r16_real_hr.json, "val_table_thresholds"). 0 turns it off.
ABSTAIN_DOUBT = float(os.environ.get("ABSTAIN_DOUBT", "0.2157"))
# The threshold was measured with 9 readings. With only 3 readings (fast mode) the spread is too noisy to trust.
ABSTAIN_MIN_READINGS = int(os.environ.get("ABSTAIN_MIN_READINGS", "5"))
# Tolerance for sentences about the chart: 3 %, the value picked on the validation charts for claims (benchmark v2).
CLAIM_TAU = float(os.environ.get("CLAIM_TAU", "0.03"))
MAX_CLAIMS = 20
MAX_CHART_BYTES = 20_000_000
MAX_TABLE_BYTES = 2_000_000


@asynccontextmanager
async def lifespan(app):
    # With the local reader, load the model in the background at start-up, so the first check is not slow.
    if reader.mode() == "local" and os.environ.get("PRELOAD", "1") == "1":
        def load():
            try:
                reader.get_local()
                print(f"model loaded on {reader.info()['device']}", flush=True)
            except Exception as e:  # the error is shown again on the first check
                print(f"model could not be loaded: {e}", flush=True)
        threading.Thread(target=load, daemon=True).start()
    yield


app = FastAPI(title="Chart Auditor API", lifespan=lifespan)

# Allow our frontend page (door 5174) to talk to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "http://localhost:5174,http://127.0.0.1:5174").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


def parse_paper_table(raw):
    """CSV bytes -> tables.Table, or a 400 error that tells the user how to fix it."""
    try:
        paper = from_csv(raw.decode("utf-8-sig"))
        if not paper.cells():
            raise ValueError("no numbers")
        return paper
    except Exception:
        # 400 means “your request has a problem”. The message tells the user how to fix it.
        raise HTTPException(
            status_code=400,
            detail="Could not read the table. Use a CSV with labels in the first column and numbers in the other columns.",
        )


def run_reader(filename, image_bytes, paper, readings, truth=None):
    """Read the chart (blocking, runs in a worker thread). Turns reader problems into HTTP errors."""
    try:
        return read_chart(filename, image_bytes, paper, n_readings=readings, truth=truth)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ReaderError as e:
        # 503 means "the service behind me is not available or could not do it"
        raise HTTPException(status_code=503, detail=str(e))


def build_result(chart_table, spread, paper, meta, chart_type=None):
    """Compare and answer: verdict, note, differences, every compared cell, the table the model read, and our evaluation."""
    result = compare(chart_table, paper, spread, tau=TAU)
    result["doubt"] = round(table_doubt(result), 4)
    if (ABSTAIN_DOUBT and meta["reader"] == "model" and meta["readings"] >= ABSTAIN_MIN_READINGS
            and result["verdict"] != "not_sure" and result["doubt"] > ABSTAIN_DOUBT):
        result["model_verdict"] = result["verdict"]
        result["verdict"] = "not_sure"
        result["note"] = (f"Not sure: the {meta['readings']} readings of the chart disagree too much on the values that "
                          f"decide (spread {result['doubt']:.0%}). Please check by hand. Without this doubt the "
                          f"answer would be: {result['model_verdict']}.")
    result["chart_table"] = chart_table.to_csv()
    result["paper_table"] = paper.to_csv()
    result["reader"] = meta["reader"]
    result["meta"] = {**meta, "tolerance": TAU}
    result["evaluation"] = evaluation(chart_type)
    return result


def split_claims(text):
    """The sentences the user typed, one per line (empty lines dropped)."""
    lines = [ln.strip(" -*\t") for ln in (text or "").splitlines()]
    lines = [ln for ln in lines if ln]
    if len(lines) > MAX_CLAIMS:
        raise HTTPException(status_code=400, detail=f"Please check at most {MAX_CLAIMS} sentences at once.")
    return lines


def check_claims(sentences, chart_table):
    """Each sentence against what the model read from the chart: how it was understood, and the verdict."""
    out = []
    for s in sentences:
        r = check_text(s, chart_table, tau=CLAIM_TAU) if chart_table is not None else \
            {"verdict": "not_sure", "error": "The model could not read the chart."}
        out.append({"sentence": s, "verdict": r["verdict"], "understood": r.get("understood"), "error": r.get("error")})
    return out


# @app.get("/health") means: “when someone asks the door /health, run the function below.”
@app.get("/health")
def health():
    return {"status": "ok", "reader": "model" if reader.using_model() else "fake", **reader.info(),
            "latex": latex_tools.latex_available()}


# @app.post("/check") is the same for /check, but with POST, which means “I am sending you something” (our two files).
@app.post("/check")
async def check(chart: UploadFile = File(...), table: UploadFile | None = File(None), claims: str | None = Form(None),
                readings: int | None = Form(None)):
    # 1. Read the table (labels in the first column, one column per series) and/or the sentences, one per line
    sentences = split_claims(claims)
    paper = None
    if table is not None:
        raw = await table.read()
        if len(raw) > MAX_TABLE_BYTES:
            raise HTTPException(status_code=400, detail="The table file is too large.")
        paper = parse_paper_table(raw)
    if paper is None and not sentences:
        raise HTTPException(status_code=400, detail="Add a table, or at least one sentence about the chart.")
    if paper is None and not reader.using_model():
        raise HTTPException(status_code=400, detail="The demo reader (no model) needs a table to copy. Add a CSV table.")

    # 2. Read the chart: our model (local, or through vLLM), or the fake reader without a model
    image_bytes = await chart.read()
    if len(image_bytes) > MAX_CHART_BYTES:
        raise HTTPException(status_code=400, detail="The chart picture is too large (limit 20 MB).")
    chart_table, spread, meta = await run_in_threadpool(run_reader, chart.filename, image_bytes, paper, readings)

    # 3. Compare and answer: the table (if any), then every sentence against what the model read
    if paper is not None:
        result = build_result(chart_table, spread, paper, meta)
    else:
        result = {"verdict": None, "chart_table": chart_table.to_csv() if chart_table is not None else None,
                  "reader": meta["reader"], "meta": {**meta, "tolerance": CLAIM_TAU}, "evaluation": evaluation()}
    result["claims"] = check_claims(sentences, chart_table)
    result["claim_tolerance"] = CLAIM_TAU
    return result


# ---------------------------------------------------------------- the LaTeX option
@app.post("/latex/analyze")
async def latex_analyze(paper: UploadFile = File(...)):
    """Step 1: unpack the paper, find charts and tables, draw the charts, pair them."""
    data = await paper.read()
    try:
        return await run_in_threadpool(latex_tools.analyze, paper.filename, data)
    except latex_tools.LatexError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/latex/check")
async def latex_check(session: str = Form(...), chart_id: str = Form(...), table_id: str | None = Form(None),
                      table: UploadFile | None = File(None), claims: str | None = Form(None),
                      readings: int | None = Form(None)):
    """Step 2 (once per chart): the model reads the chart picture; compare with the paper table."""
    try:
        s = latex_tools.get_session(session)
    except latex_tools.LatexError as e:
        raise HTTPException(status_code=404, detail=str(e))
    chart = s["charts"].get(chart_id)
    if chart is None or chart["error"]:
        raise HTTPException(status_code=400, detail=(chart or {}).get("error") or "Unknown chart.")

    # which paper table? a CSV the user uploaded for this chart, or one found in the paper
    if table is not None:
        paper = parse_paper_table(await table.read())
        paper_name = table.filename
    elif table_id and table_id in s["tables"]:
        paper = s["tables"][table_id]["_table"]
        paper_name = table_id
    else:
        raise HTTPException(status_code=400, detail="Choose a table for this chart (or upload a CSV).")

    image_bytes = (Path(chart["_work"]) / "chart.png").read_bytes()
    truth = chart["_code_table"]
    chart_table, spread, meta = await run_in_threadpool(run_reader, f"{chart_id}.png", image_bytes, paper, readings, truth)

    result = build_result(chart_table, spread, paper, meta, chart["chart_type"])
    result["table_used"] = paper_name
    result["claims"] = check_claims(split_claims(claims), chart_table)
    result["claim_tolerance"] = CLAIM_TAU
    # extra, only possible with LaTeX: we know the exact numbers of the chart
    result["exact_check"] = latex_tools.exact_check(truth, paper)
    if meta["reader"] == "model":
        result["reading_quality"] = latex_tools.reading_quality(chart_table, truth, TAU)
    return result
