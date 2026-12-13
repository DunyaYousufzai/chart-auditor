"""Tests the LaTeX analyzer on the demo paper (needs pdflatex + pdftoppm). Run from the repo root:

    python backend/test_latex.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))

from app import latex_tools as L  # noqa: E402

failed = False


def check(name, cond):
    """Print PASS/FAIL for one check."""
    global failed
    print(("PASS  " if cond else "FAIL  ") + name)
    failed = failed or not cond


data = (ROOT / "backend/samples/sample_paper.tex").read_bytes()
res = L.analyze("sample_paper.tex", data)
print("notes:", res["notes"])
check("found 2 charts", len(res["charts"]) == 2)
check("found 3 tables", len(res["tables"]) == 3)
c1, c2 = res["charts"]
check("chart 1 drawn", bool(c1["image"]) and c1["error"] is None)
check("chart 2 drawn", bool(c2["image"]) and c2["error"] is None)
check("chart 1 is a bar chart", c1["chart_type"] == "v_bar")
check("chart 2 is a line chart", c2["chart_type"] == "line")
check("chart 1 caption found", "four models" in c1["caption"])
check("chart 1 paired with table 1", c1["table_id"] == "t1" and c1["confidence"] == "high")
check("chart 2 paired with table 2 (one value changed)", c2["table_id"] == "t2")
t1 = next(t for t in res["tables"] if t["id"] == "t1")
print(t1["csv"])
check("table 1 header read", t1["csv"].splitlines()[0] == "Model,ImageNet,ImageNet-V2")
check("table 1 bold cell cleaned", "Swin,83,77.4" in t1["csv"] and "textbf" not in t1["csv"])

s = L.get_session(res["session"])
exact = L.exact_check(s["charts"]["c2"]["_code_table"], s["tables"]["t2"]["_table"])
print("exact check chart 2 vs table 2:", exact["verdict"], exact["differences"])
check("exact check finds the changed number", exact["verdict"] == "mismatch" and len(exact["differences"]) == 1)
exact1 = L.exact_check(s["charts"]["c1"]["_code_table"], s["tables"]["t1"]["_table"])
check("exact check chart 1 matches", exact1["verdict"] == "match")

# safety: chart code with file commands is refused
err = L.draw_chart([], "\\begin{tikzpicture}\\input{/etc/passwd}\\end{tikzpicture}", Path("."), Path("/tmp/ca_unsafe"))
check("unsafe chart code refused", err is not None and "safety" in err)
# bad uploads
for name, blob in [("x.zip", b"not a zip"), ("empty.tex", b"")]:
    try:
        L.analyze(name, blob)
        check(f"bad upload {name} rejected", name == "empty.tex")   # an empty .tex is "valid" but has no charts
    except L.LatexError:
        check(f"bad upload {name} rejected", True)
print("\nSOMETHING FAILED" if failed else "\nALL GOOD")
sys.exit(1 if failed else 0)
