"""Read a paper's LaTeX source: find its charts and its tables, draw the charts, pair chart and table.

What the user uploads: a .tex file, or a .zip / .tar.gz with the .tex file(s) and the data files.

What we do (analyze):
  1. Unpack safely (only text files, safe names, size limits).
  2. Find the charts: pgfplots bar and line charts whose numbers are written in the LaTeX code.
     We draw each one with pdflatex (no shell access) into a PNG picture, exactly as in the paper.
     The numbers inside the code are the EXACT truth of the chart ("code table").
  3. Find the tables of the paper (\\begin{tabular} ... \\end{tabular}) and turn them into small tables.
  4. Pair every chart with the paper table that holds the same numbers (the user can change the pair).



Safety: an uploaded paper is untrusted. We never run shell commands from it (-no-shell-escape), LaTeX may only
read files inside its own scratch folder (openin_any=p), and we refuse chart code with file/IO commands.
"""
import base64
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from arxiv_pgf import balanced, clean_label, extract_figures, preamble_lines, safe_unpack, strip_comments
from checker import compare
from tables import Table, from_csv, parse_number

KEEP_EXT = {".tex", ".dat", ".csv", ".tsv", ".txt", ".sty"}      # only these files are ever unpacked
DATA_EXT = {".dat", ".csv", ".tsv", ".txt"}                      # data files a chart may read
MAX_UPLOAD = 60_000_000                                          # bytes of the upload
MAX_FILES, MAX_FILE_SIZE, MAX_TOTAL = 400, 8_000_000, 80_000_000   # limits when unpacking
SESSION_TTL = 2 * 3600                                           # seconds we keep an analysed paper
MAX_SESSIONS = 20
IMAGE_SIDE = 1260                                                # longest side of the chart picture (the model's training size)

# chart code that touches files or changes how TeX reads text is refused
FORBIDDEN = re.compile(r"\\(?:immediate|write|openout|openin|read|input|include|catcode|usepackage|documentclass|"
                       r"directlua|special|csname|expandafter\s*\\csname)\b")

SESSIONS = {}   # session id -> {"dir": Path, "time": float, "charts": {...}, "tables": {...}}


class LatexError(Exception):
    """The upload cannot be used. The message is shown to the user."""


def latex_available():
    """True if we can draw charts (pdflatex and pdftoppm are installed)."""
    return bool(shutil.which("pdflatex") and shutil.which("pdftoppm"))


# ------------------------------------------------------------------ 1. unpack
def unpack_upload(filename, data, dest):
    """Save the upload as text files inside dest. Returns the number of files."""
    if len(data) > MAX_UPLOAD:
        raise LatexError("The file is too large (limit 60 MB).")
    dest.mkdir(parents=True, exist_ok=True)
    name = (filename or "").lower()
    if name.endswith(".zip"):
        try:
            zf = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile as e:
            raise LatexError("This is not a valid zip file.") from e
        n, total = 0, 0
        for info in zf.infolist():
            p = Path(info.filename)
            if info.is_dir() or p.is_absolute() or ".." in p.parts or p.suffix.lower() not in KEEP_EXT:
                continue
            if (info.external_attr >> 16) & 0o170000 == 0o120000:      # a symbolic link: skip
                continue
            if info.file_size > MAX_FILE_SIZE or n >= MAX_FILES or total + info.file_size > MAX_TOTAL:
                continue
            target = dest / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
            n += 1
            total += info.file_size
        return n
    if name.endswith((".tar.gz", ".tgz", ".tar", ".gz")):
        return safe_unpack(data, dest)
    # a single .tex file
    (dest / "main.tex").write_bytes(data)
    return 1


# ------------------------------------------------------------------ 2. tables of the paper
def _brace_arg(text, i):
    """text[i] == '{': return (content, index after the closing brace)."""
    end = balanced(text, i, "{", "}")
    if end < 0:
        return "", len(text)
    return text[i + 1:end - 1], end


def _clean_cell(cell):
    """One table cell of LaTeX -> plain text ("\\textbf{82.4} $\\pm$ 0.3" -> "82.4")."""
    c = cell.strip()
    c = re.split(r"\\pm|\\scriptsize|\\tiny", c)[0] if re.search(r"\d", c) else c      # "82.4 \pm 0.3" -> "82.4"
    for _ in range(3):                                      # unwrap \textbf{..}, \multicolumn{..}{..}{..}, ...
        c = re.sub(r"\\(?:multicolumn|multirow)\s*\{[^{}]*\}\s*\{[^{}]*\}\s*\{([^{}]*)\}", r"\1", c)
        c = re.sub(r"\\(?:textbf|textit|emph|underline|text|mathrm|mathbf|textsc|texttt|bfseries|cellcolor\{[^{}]*\})\s*\{([^{}]*)\}", r"\1", c)
    c = re.sub(r"\\(?:bfseries|itshape|centering|rowcolor\{[^{}]*\}|small|footnotesize)\b", "", c)
    c = re.sub(r"\\(?:cite|ref|label)\{[^{}]*\}", "", c)
    c = c.replace("\\%", "%").replace("\\_", "_").replace("\\&", "&").replace("$", "").replace("~", " ").replace("\\,", "")
    c = c.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", c).strip()


def _numeric_share(cells):
    vals = [c for c in cells if c.strip()]
    return sum(parse_number(c) is not None and bool(re.fullmatch(r"[$€£]?\s*[-+−]?[\d.,\s]+(?:[eE][-+]?\d+)?\s*%?", c.strip()))
              for c in vals) / max(1, len(vals))


def parse_tabular(body):
    """The text between \\begin{tabular}{spec} and \\end{tabular} -> tables.Table or None."""
    body = re.sub(r"\\(?:hline|toprule|midrule|bottomrule|endhead|endfirsthead|endlastfoot|endfoot)\b", "", body)
    body = re.sub(r"\\(?:cline|cmidrule)\s*(?:\([^)]*\))?\s*\{[^{}]*\}", "", body)
    body = re.sub(r"\\(?:noalign|vspace\*?|addlinespace)\s*(?:\[[^\]]*\])?\s*\{[^{}]*\}", "", body)
    body = re.sub(r"\\addlinespace(?:\[[^\]]*\])?", "", body)
    grid = []
    for line in re.split(r"\\\\(?:\s*\[[^\]]*\])?", body):
        if not line.strip():
            continue
        cells = []
        for raw in re.split(r"(?<!\\)&", line):
            m = re.search(r"\\multicolumn\s*\{(\d+)\}", raw)
            cells.append(_clean_cell(raw))
            if m:                                           # a cell spanning k columns: pad so columns stay aligned
                cells += [""] * (int(m.group(1)) - 1)
        grid.append(cells)
    grid = [r for r in grid if any(c for c in r)]
    if len(grid) < 3 or max(len(r) for r in grid) < 2:
        return None
    width = max(len(r) for r in grid)
    grid = [r + [""] * (width - len(r)) for r in grid]

    # header = the last row before the first mostly-numeric row
    first_data = next((i for i, r in enumerate(grid) if _numeric_share(r[1:]) >= 0.5), None)
    if first_data is None:
        return None
    header = grid[first_data - 1] if first_data > 0 else None
    data = [r for r in grid[first_data:] if _numeric_share(r[1:]) >= 0.5]
    if len(data) < 2:
        return None
    names = [(header[j] if header and header[j] else f"series_{j}") for j in range(1, width)]
    seen = {}
    for j, n in enumerate(names):                                       # series names must be unique
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[j] = f"{n} ({seen[n]})"
    x_name = (header[0] if header and header[0] else "x")
    return Table(x_name, names, [r[0] for r in data], [[parse_number(c) for c in r[1:]] for r in data])


def _env_spans(tex, env):
    """[(start, end)] of every \\begin{env}...\\end{env} (env may end with *)."""
    return [(m.start(), m.end()) for m in re.finditer(r"\\begin\{%s\*?\}.*?\\end\{%s\*?\}" % (env, env), tex, re.S)]


def _caption(tex_part):
    """Text of the first \\caption{...} in a piece of LaTeX, or ''."""
    m = re.search(r"\\caption\s*(?:\[[^\]]*\])?\s*\{", tex_part)
    if not m:
        return ""
    content, _ = _brace_arg(tex_part, m.end() - 1)
    return clean_label(re.sub(r"\\(?:label|cite|ref)\{[^{}]*\}", "", content))[:300]


def find_tables(tex, source):
    """All numeric tables of one tex file: [{"table": Table, "caption", "source"}]."""
    tex = strip_comments(tex)
    out = []
    table_spans = _env_spans(tex, "table")
    for m in re.finditer(r"\\begin\{(tabular\*?|tabularx|longtable)\}", tex):
        env = m.group(1)
        end = tex.find("\\end{%s}" % env, m.end())
        if end < 0:
            continue
        i = m.end()
        # skip the optional [pos], the width and the column specification: {..}{..} or [t]{..}
        n_args = 2 if env in ("tabular*", "tabularx") else 1
        for _ in range(n_args):
            while i < end and tex[i] in " \n\t":
                i += 1
            if i < end and tex[i] == "[":
                i = tex.find("]", i) + 1
            while i < end and tex[i] in " \n\t":
                i += 1
            if i < end and tex[i] == "{":
                _, i = _brace_arg(tex, i)
        table = parse_tabular(tex[i:end])
        if table is None:
            continue
        cap = ""
        for a, b in table_spans:                           # the table environment around it (for the caption)
            if a <= m.start() < b:
                cap = _caption(tex[a:b])
        out.append({"table": table, "caption": cap, "source": source})
    return out


# ------------------------------------------------------------------ 3. charts of the paper
def _scratch_tex(preamble, tikz):
    """The small LaTeX file that draws one chart (same wrapper as src/arxiv_pgf.py)."""
    return ("\\documentclass[border=4pt]{standalone}\n\\usepackage[T1]{fontenc}\n"
            "\\usepackage{amsmath,amssymb,xcolor}\n\\usepackage{pgfplots}\n\\pgfplotsset{compat=1.18}\n"
            "\\usetikzlibrary{patterns,arrows.meta,calc,positioning}\n"
            + "\n".join(preamble) + "\n\\begin{document}\n" + tikz + "\n\\end{document}\n")


def draw_chart(preamble, tikz, data_dir, work):
    """Draw one pgfplots chart into work/chart.png. Returns None if it worked, or an error text."""
    if FORBIDDEN.search(tikz):
        return "The chart code uses commands we do not run for safety."
    if not latex_available():
        return "LaTeX (pdflatex and pdftoppm) is not installed on the server, so the chart cannot be drawn."
    work.mkdir(parents=True, exist_ok=True)
    (work / "fig.tex").write_text(_scratch_tex(preamble, tikz))
    for f in data_dir.rglob("*"):                           # data files the chart may read (\addplot table {data.dat})
        if f.suffix.lower() in DATA_EXT and f.is_file() and f.stat().st_size < MAX_FILE_SIZE:
            shutil.copy(f, work / f.name)
    # TeX may only read files in the scratch folder (openin_any=p) and write there; no shell commands
    env = dict(os.environ, openin_any="p", openout_any="p", shell_escape="f")
    try:
        r = subprocess.run(["pdflatex", "-no-shell-escape", "-interaction=nonstopmode", "-halt-on-error", "fig.tex"],
                           cwd=work, capture_output=True, timeout=90, env=env)
        if r.returncode != 0 or not (work / "fig.pdf").exists():
            return "LaTeX could not draw this chart (it may need packages or macros that are defined elsewhere in the paper)."
        subprocess.run(["pdftoppm", "-png", "-scale-to", str(IMAGE_SIDE), "-singlefile", "fig.pdf", "chart"],
                       cwd=work, capture_output=True, timeout=60, env=env)
    except subprocess.TimeoutExpired:
        return "Drawing this chart took too long."
    return None if (work / "chart.png").exists() else "The chart could not be turned into a picture."


def find_charts(tex, src_dir):
    """All pgfplots bar/line charts of one tex file (numbers in the code): [{"fig": dict, "caption": str}]."""
    tex = strip_comments(tex)
    if "\\addplot" not in tex:
        return [], 0
    figure_spans = _env_spans(tex, "figure")
    n_tikz = len(re.findall(r"\\begin\{tikzpicture\}", tex))
    out = []
    for fig in extract_figures(tex, src_dir):
        pos = tex.find(fig["tikz"])
        cap = ""
        for a, b in figure_spans:
            if a <= pos < b:
                cap = _caption(tex[a:b])
        out.append({"fig": fig, "caption": cap})
    return out, n_tikz


# ------------------------------------------------------------------ 4. pairing
def pair_score(code_table, paper_table):
    """How well does a paper table hold the numbers of the chart? Returns (score, aligned cells, close cells)."""
    r = compare(code_table, paper_table, tau=0.05)
    aligned = r["checked"]
    close = aligned - len(r["differences"])
    n = len(code_table.cells()) or 1
    # a pair needs most chart cells found in the table AND most of them equal (a few altered cells are allowed)
    if aligned < 2 or aligned / n < 0.5 or close / n < 0.5:
        return 0.0, aligned, close
    return close + 0.25 * (aligned - close), aligned, close


# ------------------------------------------------------------------ 5. the whole analysis
def _cleanup_sessions():
    now = time.time()
    for sid in [s for s, v in SESSIONS.items() if now - v["time"] > SESSION_TTL]:
        shutil.rmtree(SESSIONS[sid]["dir"], ignore_errors=True)
        del SESSIONS[sid]
    while len(SESSIONS) > MAX_SESSIONS:                     # too many: drop the oldest
        sid = min(SESSIONS, key=lambda s: SESSIONS[s]["time"])
        shutil.rmtree(SESSIONS[sid]["dir"], ignore_errors=True)
        del SESSIONS[sid]


def analyze(filename, data):
    """Unpack, find charts and tables, draw, pair. Returns a dict for the web page."""
    _cleanup_sessions()
    sid = uuid.uuid4().hex[:12]
    base = Path(tempfile.mkdtemp(prefix="chartauditor_"))
    try:
        src = base / "src"
        if unpack_upload(filename, data, src) == 0:
            raise LatexError("No LaTeX file found. Upload a .tex file, or a .zip / .tar.gz that contains one.")
        texs = sorted(src.rglob("*.tex"))
        if not texs:
            raise LatexError("No .tex file found in the upload.")
        texts = {p: p.read_text(errors="ignore") for p in texs}

        # preamble lines (\usetikzlibrary, \pgfplotsset, colours) from the main file(s)
        pre = []
        for t in texts.values():
            if "\\begin{document}" in t:
                pre += preamble_lines(t)
        pre = list(dict.fromkeys(pre))

        tables, charts, n_tikz, seen = [], [], 0, set()
        for p, t in texts.items():
            rel = str(p.relative_to(src))
            for tb in find_tables(t, rel):
                tables.append(tb)
            found, n = find_charts(t, p.parent)
            n_tikz += n
            for c in found:
                if c["fig"]["tikz"] in seen:
                    continue
                seen.add(c["fig"]["tikz"])
                c["source"] = rel
                charts.append(c)
        n_pictures = sum(len(re.findall(r"\\includegraphics", strip_comments(t))) for t in texts.values())

        # the tables, with ids
        table_items = {}
        for k, tb in enumerate(tables, 1):
            table_items[f"t{k}"] = {"id": f"t{k}", "caption": tb["caption"], "source": tb["source"],
                                    "csv": tb["table"].to_csv(), "n_rows": len(tb["table"].rows),
                                    "n_cols": len(tb["table"].series), "_table": tb["table"]}

        # the charts: draw, pair
        chart_items = {}
        for k, c in enumerate(charts, 1):
            cid = f"c{k}"
            fig = c["fig"]
            code_table = from_csv(fig["table"])         # the exact numbers written in the chart's code
            work = base / "charts" / cid
            err = draw_chart(pre, fig["tikz"], Path(src), work)
            image = None
            if err is None:
                image = "data:image/png;base64," + base64.b64encode((work / "chart.png").read_bytes()).decode()
            # which paper table holds these numbers?
            cands = []
            for tid, tb in table_items.items():
                score, aligned, close = pair_score(code_table, tb["_table"])
                if score > 0:
                    cands.append({"table_id": tid, "score": round(score, 2), "aligned": aligned, "close": close})
            cands.sort(key=lambda d: -d["score"])
            n_cells = len(code_table.cells()) or 1
            best = cands[0] if cands else None
            chart_items[cid] = {
                "id": cid, "caption": c["caption"], "source": c["source"], "chart_type": fig["chart_type"],
                "value_labels": fig["value_labels"], "code_table": fig["table"], "image": image, "error": err,
                "table_id": best["table_id"] if best else None,
                "confidence": (None if not best else "high" if best["close"] / n_cells >= 0.9 else "medium"),
                "candidates": cands[:5], "_work": str(work), "_code_table": code_table}

        SESSIONS[sid] = {"dir": base, "time": time.time(), "charts": chart_items, "tables": table_items}
    except Exception:
        shutil.rmtree(base, ignore_errors=True)
        raise

    notes = []
    if not latex_available():
        notes.append("LaTeX is not installed on the server, so charts cannot be drawn. See docs/web_app.md.")
    skipped = n_tikz - len(charts)
    if skipped > 0:
        notes.append(f"{skipped} other pgfplots/tikz picture(s) were skipped (for example log axes, more than 4 series, "
                     f"or numbers read from files we do not have).")
    if n_pictures:
        notes.append(f"{n_pictures} figure(s) in this paper are picture files. For those, use the 'Image + CSV' option.")
    if not charts:
        notes.append("No chart with its numbers written in the LaTeX code was found.")
    if charts and not tables:
        notes.append("No table was found in the LaTeX code. You can still check a chart against a CSV you upload.")
    return public_view(sid, notes)


def public_view(sid, notes=None):
    """The session without private fields (what the web page receives)."""
    s = SESSIONS[sid]
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}   # noqa: E731
    return {"session": sid, "latex_available": latex_available(), "notes": notes or [],
            "charts": [strip(c) for c in s["charts"].values()],
            "tables": [strip(t) for t in s["tables"].values()]}


def get_session(sid):
    s = SESSIONS.get(sid)
    if s is None:
        raise LatexError("This paper is no longer on the server (sessions last 2 hours). Please upload it again.")
    s["time"] = time.time()
    return s


def exact_check(code_table, paper_table):
    """Numbers written in the chart's code against the paper table. No model: pure arithmetic."""
    r = compare(code_table, paper_table, tau=0.01)
    return {"verdict": r["verdict"], "note": r["note"], "differences": r["differences"], "checked": r["checked"]}


def reading_quality(chart_table, code_table, tau=0.05):
    """How close was the model's reading to the exact numbers of the chart? (share of cells within tau)"""
    r = compare(chart_table, code_table, tau=tau, use_scale=False)
    n = r["checked"]
    ok = n - len(r["differences"])
    return {"cells": n, "within_tolerance": ok, "share": round(ok / n, 3) if n else None, "tolerance": tau}
