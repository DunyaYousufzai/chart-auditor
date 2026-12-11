import math
import re
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tables import Table, from_csv, parse_model_output, parse_number


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _to_float(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return v if math.isfinite(v) else None
    parsed = parse_number(str(val).strip())
    if parsed is not None and math.isfinite(float(parsed)):
        return float(parsed)
    s = str(val).strip().replace(",", "")
    s = re.sub(r"[^0-9.\-+eE]", "", s)
    if not s or s in {"+", "-", ".", "-.", "+."}:
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _table_to_cell_map(tbl: Table) -> Dict[Tuple[str, str], Tuple[str, float]]:
    """Convierte Table(x_name, series, rows, values) en {(row_key, series_key): (raw_str, float_or_none)}."""
    out: Dict[Tuple[str, str], Tuple[str, float]] = {}
    if tbl is None or not getattr(tbl, "rows", None) or not getattr(tbl, "values", None):
        return out
    row_labels = tbl.rows or []
    col_labels = tbl.series or []
    vals = tbl.values or []

    for i, r_label in enumerate(row_labels):
        if i >= len(vals) or not isinstance(vals[i], (list, tuple)):
            continue
        r_key = _norm_key(str(r_label))
        for j, c_label in enumerate(col_labels):
            if j >= len(vals[i]):
                continue
            c_key = _norm_key(str(c_label))
            raw_cell = vals[i][j]
            raw_str = "" if raw_cell is None else str(raw_cell).strip()
            out[(r_key, c_key)] = (raw_str, _to_float(raw_cell))
    return out


def _best_pred_map(pred_tbl: Table, true_map: Dict[Tuple[str, str], Tuple[str, float]]):
    """Soporta tabla estándar o transpuesta eligiendo la que mejor casa con true_map."""
    if pred_tbl is None or not getattr(pred_tbl, "rows", None) or not getattr(pred_tbl, "values", None):
        return {}
    row_labels = pred_tbl.rows or []
    col_labels = pred_tbl.series or []
    vals = pred_tbl.values or []

    std_map: Dict[Tuple[str, str], Tuple[str, float]] = {}
    tr_map: Dict[Tuple[str, str], Tuple[str, float]] = {}

    for i, r_label in enumerate(row_labels):
        if i >= len(vals) or not isinstance(vals[i], (list, tuple)):
            continue
        r_key = _norm_key(str(r_label))
        for j, c_label in enumerate(col_labels):
            if j >= len(vals[i]):
                continue
            c_key = _norm_key(str(c_label))
            raw_cell = vals[i][j]
            raw_str = "" if raw_cell is None else str(raw_cell).strip()
            num_val = _to_float(raw_cell)
            std_map[(r_key, c_key)] = (raw_str, num_val)
            tr_map[(c_key, r_key)] = (raw_str, num_val)

    std_hits = sum(1 for k in true_map if k in std_map)
    tr_hits = sum(1 for k in true_map if k in tr_map)
    return tr_map if tr_hits > std_hits else std_map


def compute_reading_reward(pred_text: str, true_table: Table, max_rel_err: float = 0.15) -> dict:
    """
    Calcula recompensa verificable para lectura de tablas desde gráficas.
    Devuelve un dict con 'reward' y desglose para registrar en logs.
    """
    if not pred_text or not pred_text.strip():
        return {"reward": -1.0, "parsed": 0.0, "cov": 0.0, "num": 0.0, "mean_rel_err": 1.0}

    pred_tbl = parse_model_output(pred_text)
    if pred_tbl is None or not getattr(pred_tbl, "rows", None):
        return {"reward": -0.5, "parsed": 0.0, "cov": 0.0, "num": 0.0, "mean_rel_err": 1.0}

    true_map = _table_to_cell_map(true_table)
    if not true_map:
        return {"reward": 0.2, "parsed": 1.0, "cov": 1.0, "num": 0.5, "mean_rel_err": 0.0}

    pred_map = _best_pred_map(pred_tbl, true_map)
    n_total = len(true_map)
    matched = 0
    cell_scores = []
    rel_errs = []

    for key, (t_raw, t_num) in true_map.items():
        if key not in pred_map:
            cell_scores.append(0.0)
            rel_errs.append(1.0)
            continue
        matched += 1
        p_raw, p_num = pred_map[key]

        if t_num is not None and p_num is not None:
            if abs(t_num) > 1e-12:
                rel_err = abs(p_num - t_num) / abs(t_num)
            else:
                rel_err = 0.0 if abs(p_num) <= 1e-12 else 1.0
            rel_errs.append(rel_err)

            smooth = max(0.0, 1.0 - (rel_err / max_rel_err))
            bonus = 0.0
            if rel_err <= 0.05:
                bonus += 0.10
            if rel_err <= 0.02:
                bonus += 0.10
            cell_scores.append(min(1.2, smooth + bonus))
        else:
            same_txt = _norm_key(p_raw) == _norm_key(t_raw)
            cell_scores.append(1.0 if same_txt else 0.0)
            rel_errs.append(0.0 if same_txt else 0.5)

    cov = matched / n_total
    num = sum(cell_scores) / n_total
    mean_rel = sum(rel_errs) / len(rel_errs) if rel_errs else 0.0

    extra_cells = max(0, len(pred_map) - matched)
    ghost_penalty = min(0.25, 0.05 * extra_cells)

    reward = 0.20 * cov + 0.80 * num - ghost_penalty
    return {
        "reward": float(reward),
        "parsed": 1.0,
        "cov": float(cov),
        "num": float(num),
        "mean_rel_err": float(mean_rel),
    }


if __name__ == "__main__":
    sample_csv = (
        "Year,Revenue (million USD)\n"
        "2014,123\n"
        "2015,221\n"
        "2016,283\n"
        "2017,293\n"
    )
    t = from_csv(sample_csv)
    good_pred = (
        "Year | Revenue (million USD)\n"
        "2014 | 123\n"
        "2015 | 221\n"
        "2016 | 283\n"
        "2017 | 293\n"
    )
    rough_pred = (
        "Year | Revenue (million USD)\n"
        "2014 | 120\n"
        "2015 | 220\n"
        "2016 | 280\n"
        "2017 | 290\n"
    )
    bad_pred = "No pude leer bien el gráfico."

    print("Exacta:", compute_reading_reward(good_pred, t))
    print("Redondeo ~1-2%:", compute_reading_reward(rough_pred, t))
    print("No tabla:", compute_reading_reward(bad_pred, t))
