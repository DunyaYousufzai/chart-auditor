"""Tests the API end to end with the FAKE reader (no model needed). Run from the repo root:

    python backend/test_api.py
"""
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.main import app  # noqa: E402

failed = False


def check(name, cond):
    """Print PASS/FAIL for one check."""
    global failed
    print(("PASS  " if cond else "FAIL  ") + name)
    failed = failed or not cond


c = TestClient(app)
h = c.get("/health").json()
print("health:", h)
check("health works, fake reader", h["status"] == "ok" and h["mode"] == "fake")

# ---- option 1: image + csv
png = io.BytesIO()
Image.new("RGB", (50, 50), "white").save(png, format="PNG")
csv = b"x,a,b\nr1,10,20\nr2,30,40\nr3,50,60\n"
r = c.post("/check", files={"chart": ("chart.png", png.getvalue(), "image/png"), "table": ("t.csv", csv, "text/csv")})
j = r.json()
check("/check answers 200 with a verdict", r.status_code == 200 and j["verdict"] == "match")
check("/check has details, meta and evaluation", "cells" in j and j["meta"]["reader"] == "fake" and j["evaluation"]["gap"] > 0)
r = c.post("/check", files={"chart": ("mismatch.png", png.getvalue(), "image/png"), "table": ("t.csv", csv, "text/csv")})
check("/check finds the changed number (fake)", r.json()["verdict"] == "mismatch")
r = c.post("/check", files={"chart": ("chart.png", png.getvalue(), "image/png"), "table": ("t.csv", b"nonsense", "text/csv")})
check("/check explains a bad table (400)", r.status_code == 400 and "CSV" in r.json()["detail"])

# ---- sentences about the chart (checked against what the reader got; the fake reader copies the table)
claims = "b is above a for every x\nAt x = r2, a is 30\na is highest at r1\na decreases as x grows\nhello"
r = c.post("/check", files={"chart": ("chart.png", png.getvalue(), "image/png"), "table": ("t.csv", csv, "text/csv")},
           data={"claims": claims})
cl = r.json()["claims"]
check("/check returns one answer per sentence", r.status_code == 200 and len(cl) == 5)
check("sentences: match, match, mismatch, mismatch, not understood",
      [x["verdict"] for x in cl] == ["match", "match", "mismatch", "mismatch", "not_understood"])
check("each understood sentence is written back", cl[0]["understood"] and cl[4]["error"])
r = c.post("/check", files={"chart": ("chart.png", png.getvalue(), "image/png")}, data={"claims": "a is 10 at r1"})
check("sentences without a table: the fake reader asks for a table (400)", r.status_code == 400)
r = c.post("/check", files={"chart": ("chart.png", png.getvalue(), "image/png")})
check("no table and no sentence: clear 400", r.status_code == 400)
r = c.post("/check", files={"chart": ("chart.png", png.getvalue(), "image/png"), "table": ("t.csv", csv, "text/csv")},
           data={"claims": "\n".join(["a is 10 at r1"] * 21)})
check("too many sentences: clear 400", r.status_code == 400)

# ---- option 2: LaTeX
tex = (ROOT / "backend/app/samples/sample_paper.tex").read_bytes()
r = c.post("/latex/analyze", files={"paper": ("sample_paper.tex", tex, "text/plain")})
a = r.json()
check("/latex/analyze finds 2 charts and 3 tables", r.status_code == 200 and len(a["charts"]) == 2 and len(a["tables"]) == 3)
sid, c1, c2 = a["session"], a["charts"][0], a["charts"][1]
r = c.post("/latex/check", data={"session": sid, "chart_id": c1["id"], "table_id": c1["table_id"]})
j = r.json()
check("chart 1 vs its table: match", r.status_code == 200 and j["verdict"] == "match")
check("chart 1: exact check match, evaluation for bars", j["exact_check"]["verdict"] == "match" and j["evaluation"]["group"] == "bar charts")
r = c.post("/latex/check", data={"session": sid, "chart_id": c2["id"], "table_id": c2["table_id"]})
j = r.json()
check("chart 2 vs its (changed) table: the exact check finds it", j["exact_check"]["verdict"] == "mismatch")
check("chart 2: evaluation for line charts", j["evaluation"]["group"] == "line charts")
r = c.post("/latex/check", data={"session": sid, "chart_id": c2["id"], "table_id": c2["table_id"],
                                 "claims": "Loss decreases as epoch grows"})
j = r.json()
check("LaTeX option checks sentences too", r.status_code == 200 and len(j["claims"]) == 1 and j["claims"][0]["verdict"] != "not_understood")
# user picks another table / uploads a CSV
r = c.post("/latex/check", data={"session": sid, "chart_id": c2["id"]}, files={"table": ("mine.csv", b"Epoch,Loss\n5,8.2\n10,6.1\n15,4.4\n", "text/csv")})
check("chart 2 with an uploaded CSV works", r.status_code == 200)
r = c.post("/latex/check", data={"session": "nope", "chart_id": "c1", "table_id": "t1"})
check("unknown session gives a clear 404", r.status_code == 404)
r = c.post("/latex/analyze", files={"paper": ("bad.zip", b"hello", "application/zip")})
check("bad zip gives a clear 400", r.status_code == 400)
print("\nSOMETHING FAILED" if failed else "\nALL GOOD")
sys.exit(1 if failed else 0)
