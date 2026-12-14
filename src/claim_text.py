"""Turn a sentence about a chart into a claim that claims.check() understands. Plain rules, no model.

The web page lets the user type what the paper says about a chart ("Swin is highest on ImageNet",
"loss decreases as epochs grow"). We read the chart first, so we know its row and series names; the
sentence is matched against those names and turned into one of the claim kinds of claims.py:

  value     "At x = 10, Accuracy is 82.4."        a number for one series at one x
  max       "Accuracy is highest at x = 10."      which x has the largest value of a series
  trend     "Accuracy increases as x grows."      the series goes up (or down) from the first to the last x
  above     "A is above B for every x."           series A is higher than series B everywhere
  above_at  "At x = 10, A is higher than B."      A is higher than B at one x

Papers often compare two rows instead ("Swin beats ViT on ImageNet", rows = models, series = datasets).
That is the same check on the table turned sideways, so the claim gets "sideways": True and is
checked on the transposed reading.

parse(sentence, table) -> {"claim": {...}, "understood": "<the claim written back>"}
                        or {"error": "<why it was not understood>"}
check_text(...) does parse + claims.check in one call.
"""
import difflib
import re

from checker import X_TOL, norm, num_label
from claims import check, text as claim_text
from tables import Table

UP = r"(increase[sd]?|rises?|rose|grows?|grew|goes up|went up|climbs?|improves?|improved)"
DOWN = r"(decrease[sd]?|drops?|dropped|falls?|fell|declines?|declined|goes down|went down|shrinks?|reduces?|degrades?)"
MAX = r"(highest|largest|greatest|maximum|max|peaks?|peaked|best|top)"
MIN = r"(lowest|smallest|minimum|min|worst)"
HIGHER = r"(higher|above|more|greater|larger|bigger|better|outperforms?|exceeds?|beats?|surpass(es)?)"
LOWER = r"(lower|below|less|smaller|worse|underperforms?|trails?)"
EVERY = r"(every|all|always|everywhere|each|across|throughout|consistently)"
NUM = r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?%?"


def _words(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%.\-+ ]", " ", s.lower())).strip()


def _num(tok):
    t = tok.replace(",", "").rstrip("%")
    try:
        return float(t)
    except ValueError:
        return None


def _find(sentence, names):
    """[(start, end, name)] where a name appears in the sentence (exact words first, then fuzzy)."""
    low = sentence.lower()
    hits = []
    for n in sorted(names, key=lambda n: -len(str(n))):
        n_s = str(n).strip()
        if not n_s or num_label(n_s) is not None:
            continue
        # longest names first; a shorter name ("Texts") may not reuse the place of a longer one ("Texts and QA")
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(n_s.lower()) + r"(?![a-z0-9])", low):
            if not any(a < m.end() and m.start() < b for a, b, _ in hits):
                hits.append((m.start(), m.end(), n))
                break
    # fuzzy: windows of words compared on the normalised form ("ResNet50" ~ "ResNet-50")
    taken = [(a, b) for a, b, _ in hits]
    toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", sentence)]
    for n in names:
        n_s = str(n).strip()
        if any(h[2] == n for h in hits) or not norm(n_s) or num_label(n_s) is not None:
            continue
        k = max(1, len(n_s.split()))
        best = None
        for size in {k - 1, k, k + 1} - {0}:
            for i in range(len(toks) - size + 1):
                a, b = toks[i][0], toks[i + size - 1][1]
                if any(a < tb and ta < b for ta, tb in taken):
                    continue
                r = difflib.SequenceMatcher(None, norm(sentence[a:b]), norm(n_s)).ratio()
                if r >= 0.85 and (best is None or r > best[0]):
                    best = (r, a, b)
        if best:
            hits.append((best[1], best[2], n))
            taken.append((best[1], best[2]))
    # drop a hit inside a longer one
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    out = []
    for h in hits:
        if not any(o[0] <= h[0] and h[1] <= o[1] and o != h for o in out):
            out.append(h)
    return out


def _numbers(sentence, used):
    return [(m.start(), m.end(), _num(m.group())) for m in re.finditer(NUM, sentence)
            if _num(m.group()) is not None and not any(a <= m.start() < b for a, b in used)]


def _numeric_rows(rows):
    return {r: num_label(r) for r in rows if num_label(r) is not None}


def _row_from_number(v, rows, exact=False):
    """The numeric row label equal to v, or (not exact) the nearest one when it is within X_TOL of the x range
    and closer than half the gap to its neighbour, as the checker pairs x values (a chart read as 0.015 for 0.0138)."""
    nums = _numeric_rows(rows)
    if not nums:
        return None
    vals = sorted(nums.values())
    span = (vals[-1] - vals[0]) or abs(v) or 1.0
    r, d = min(((r, abs(x - v)) for r, x in nums.items()), key=lambda t: t[1])
    if d <= 1e-9 * max(1.0, abs(v)):
        return r
    gaps = [abs(nums[r] - x) for x in vals if x != nums[r]]
    if not exact and d <= X_TOL * span and d < 0.5 * min(gaps or [float("inf")]):
        return r
    return None


def parse(sentence, table: Table):
    """Sentence + the chart's table (what the model read) -> claim, or an error message."""
    s = " ".join(str(sentence).split())
    if not s:
        return {"error": "Empty sentence."}
    low = s.lower()
    series = list(table.series)
    rows = list(table.rows)

    # names in the sentence: series and non-numeric rows
    s_hits = _find(s, series)
    used = [(a, b) for a, b, _ in s_hits]
    r_hits = [h for h in _find(s, rows) if not any(a < h[1] and h[0] < b for a, b in used)]
    used += [(a, b) for a, b, _ in r_hits]
    # an x name ("epoch", "x") is not a value
    xname_spans = [(m.start(), m.end()) for xn in {table.x_name or "", "x"} if xn.strip()
                   for m in re.finditer(r"(?<![a-z0-9])" + re.escape(xn.lower().strip()) + r"(?![a-z0-9])", low)]
    numbers = _numbers(s, used + xname_spans)

    # numeric x labels: a number right after "x =", "at", "for", "when", the x name, ...
    x_rows = [(a, b, r) for a, b, r in r_hits]
    values = []
    for a, b, v in numbers:
        before = low[max(0, a - 25):a]
        r = _row_from_number(v, rows)
        x_like = re.search(r"(=|\bat|\bfor|\bwhen|\bwith|\bof|\bafter|\bin)\s*$", before) is not None
        x_named = any(xa < a and a - xb <= 4 for xa, xb in xname_spans)
        if r is not None and (x_like or x_named) and not any(xr == r for _, _, xr in x_rows):
            x_rows.append((a, b, r))
        else:
            values.append((a, b, v))

    s_names = list(dict.fromkeys(n for _, _, n in sorted(s_hits)))
    r_names = list(dict.fromkeys(n for _, _, n in sorted(x_rows)))
    # keywords are searched with the names blanked out ("More data" is a name, not a comparison)
    masked = list(low)
    for a, b in used:
        masked[a:b] = " " * (b - a)
    low = "".join(masked)
    neg = re.search(r"\b(not|never|no longer)\b|n't\b", low) is not None
    if neg:
        return {"error": "Sentences with 'not' are not supported yet: please write the positive form."}

    def one_series():
        if len(s_names) == 1:
            return s_names[0]
        if not s_names and len(series) == 1:
            return series[0]
        return None

    def done(c):
        c["text"] = describe(c, table)
        return {"claim": c, "understood": c["text"]}

    higher = re.search(r"\b" + HIGHER + r"\b", low)
    lower = re.search(r"\b" + LOWER + r"\b", low)
    every = re.search(r"\b" + EVERY + r"\b", low) is not None

    # 1. comparisons between two names
    if (higher or lower) and (len(s_names) >= 2 or len(r_names) >= 2):
        sideways = len(s_names) < 2
        names = r_names if sideways else s_names
        a, b = names[0], names[1]
        # "A is lower than B" -> B above A. Use the first comparison word of the sentence.
        first_lower = lower and (not higher or lower.start() < higher.start())
        if first_lower:
            a, b = b, a
        at = (s_names[0] if s_names else (series[0] if len(series) == 1 else None)) if sideways else \
            (r_names[0] if r_names else None)
        if sideways and every:
            at = None
        elif sideways and at is None:
            return {"error": f"Which series? The chart has: {', '.join(map(str, series))}."}
        c = {"type": "above_at" if at is not None and not every else "above", "a": a, "b": b}
        if c["type"] == "above_at":
            c["x"] = at
        if sideways:
            c["sideways"] = True
        return done(c)

    # 2. maximum (or minimum: the maximum of the negated values)
    lowest = re.search(r"\b" + MIN + r"\b", low) is not None
    if lowest or re.search(r"\b" + MAX + r"\b", low):
        ser = one_series()
        if not r_names:  # "2017 gives the best accuracy": an x value anywhere in the sentence
            r_names = [r for r in (_row_from_number(v, rows, exact=True) for _, _, v in values) if r is not None][:1]
        if ser is not None and len(r_names) == 1:
            c = {"type": "max", "series": ser, "x": r_names[0]}
            if lowest:
                c["lowest"] = True
            return done(c)
        if not s_names and len(r_names) == 1 and len(series) > 1:
            return {"error": f"Which series? The chart has: {', '.join(map(str, series))}."}
        if ser is None:
            return {"error": f"Which series? The chart has: {', '.join(map(str, series))}."}
        return {"error": f"Where is it highest? The x values are: {', '.join(map(str, rows))}."}

    # 3. a number at one x
    ser = one_series()
    if values and r_names:
        if ser is None:
            return {"error": f"Which series? The chart has: {', '.join(map(str, series))}."}
        v = values[-1][2]
        if re.search(NUM, s[values[-1][0]:values[-1][1]]) and s[values[-1][0]:values[-1][1]].endswith("%"):
            # 82.4% may be written 0.824 in the chart: keep the scale of the chart's numbers
            col = [x for (r, sr), x in table.cells().items() if sr == ser]
            if col and max(abs(x) for x in col) <= 1.0 and v > 1.0:
                v = v / 100
        return done({"type": "value", "series": ser, "x": r_names[0], "v": v})

    # 4. trend: drop the "as x grows" part, then look for the verb
    core = re.split(r"\b(as|when|while|with|over|across)\b", low)[0]
    up, down = re.search(r"\b" + UP + r"\b", core), re.search(r"\b" + DOWN + r"\b", core)
    if up or down:
        if ser is None:
            return {"error": f"Which series? The chart has: {', '.join(map(str, series))}."}
        d = "up" if up and (not down or up.start() < down.start()) else "down"
        return done({"type": "trend", "series": ser, "dir": d})

    if values and not r_names:
        return {"error": f"At which x? The x values are: {', '.join(map(str, rows))}."}
    return {"error": "Not understood. Examples: 'At x = 10, Accuracy is 82.4', 'Accuracy is highest at x = 10', "
                     "'Accuracy increases as x grows', 'A is above B for every x', 'At x = 10, A is higher than B'."}


def describe(c, table):
    """The claim written back in plain words, so the user can see how the sentence was understood."""
    if c.get("sideways"):
        verb = "is higher than" if c["type"] == "above_at" else "is above"
        where = f"On {c['x']}" if c["type"] == "above_at" else "On every series"
        return f"{where}, {c['a']} {verb} {c['b']}."
    if c.get("lowest"):
        return claim_text(c, table).replace(" is highest ", " is lowest ")
    return claim_text(c, table)


def view(c, table):
    """The table the claim is checked on: turned sideways and/or negated (lowest = highest of -values)."""
    t = table.transpose() if c.get("sideways") else table
    if c.get("lowest"):
        t = t.copy()
        t.values = [[None if v is None else -v for v in row] for row in t.values]
    return t


def check_text(sentence, table, tau=0.05):
    """Parse the sentence against the reading and check it. Returns the parse result plus "verdict"."""
    p = parse(sentence, table)
    if "error" in p:
        return {**p, "verdict": "not_understood"}
    t = view(p["claim"], table)
    return {**p, "verdict": check(p["claim"], t.cells(), t, tau=tau)}
