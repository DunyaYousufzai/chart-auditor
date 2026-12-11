import sys
from pathlib import Path

# The checker and table code live in src/ (shared with the experiments).
# In Docker they are copied to /app/src; when run from the repo they are in ../../src.
for p in (Path(__file__).resolve().parents[1] / "src", Path(__file__).resolve().parents[2] / "src"):
    if p.is_dir() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

import os  # noqa: E402

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from app.reader import ReaderError, read_chart, using_model  # noqa: E402
from checker import compare  # noqa: E402
from tables import from_csv  # noqa: E402

app = FastAPI(title="Chart Auditor API")

# Tolerance of the checker: 5 %, the value picked on the validation charts for our model (benchmark v2, tables).
TAU = float(os.environ.get("CHECK_TAU", "0.05"))

# Allow our frontend page (door 5174) to talk to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "http://localhost:5174").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# @app.get("/health") means: “when someone asks the door /health, run the function below.”
@app.get("/health")
def health():
    return {"status": "ok", "reader": "model" if using_model() else "fake"}


# @app.post("/check") is the same for /check, but with POST, which means “I am sending you something” (our two files).
@app.post("/check")
async def check(chart: UploadFile = File(...), table: UploadFile = File(...)):
    # 1. Read the table: labels in the first column, one column per series
    raw = await table.read()
    try:
        paper = from_csv(raw.decode("utf-8-sig"))
        if not paper.cells():
            raise ValueError("no numbers")
    except Exception:
        # 400 means “your request has a problem”. The message tells the user how to fix it.
        raise HTTPException(
            status_code=400,
            detail="Could not read the table. Use a CSV with labels in the first column and numbers in the other columns.",
        )

    # 2. Read the chart: our model through vLLM (READER_URL), or the fake reader without it
    image_bytes = await chart.read()
    try:
        chart_table, spread = read_chart(chart.filename, image_bytes, paper)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ReaderError as e:
        # 503 means "the service behind me is not available or could not do it"
        raise HTTPException(status_code=503, detail=str(e))

    # 3. Compare and answer (verdict, note, differences, plus details and the table read from the chart)
    result = compare(chart_table, paper, spread, tau=TAU)
    result["chart_table"] = chart_table.to_csv()
    result["reader"] = "model" if using_model() else "fake"
    return result
