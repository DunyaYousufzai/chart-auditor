import argparse
import csv
import io
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def parse_number(token: str):
    if token is None:
        return None
    s = token.strip()
    if not s:
        return None
    s = s.replace(",", "")
    s = re.sub(r"[^0-9.\-+eE]", "", s)
    if not s or s in {"+", "-", ".", "-.", "+."}:
        return None
    try:
        val = float(s)
        if math.isfinite(val):
            return val
    except ValueError:
        return None
    return None


def parse_csv_target(target_text: str):
    reader = csv.reader(io.StringIO(target_text.strip()))
    rows = [r for r in reader if any(cell.strip() for cell in r)]
    mapping = {}
    if len(rows) < 2:
        return mapping
    headers = [h.strip() for h in rows[0]]
    for r in rows[1:]:
        if not r:
            continue
        row_label = r[0].strip()
        for idx in range(1, min(len(headers), len(r))):
            val = parse_number(r[idx])
            if val is not None:
                mapping[(row_label.lower(), headers[idx].lower())] = val
    return mapping


def parse_pipe_pred(pred_text: str, target_map: dict):
    lines = [ln.strip() for ln in pred_text.strip().splitlines() if ln.strip() and "|" in ln]
    if len(lines) < 2:
        return {}

    table = [[c.strip() for c in ln.split("|")] for ln in lines]
    headers = table[0]
    body = table[1:]

    std_map = {}
    for r in body:
        if not r:
            continue
        r_lbl = r[0].strip().lower()
        for j in range(1, min(len(headers), len(r))):
            val = parse_number(r[j])
            if val is not None:
                std_map[(r_lbl, headers[j].strip().lower())] = val

    tr_map = {}
    for r in body:
        if not r:
            continue
        s_lbl = r[0].strip().lower()
        for j in range(1, min(len(headers), len(r))):
            val = parse_number(r[j])
            if val is not None:
                tr_map[(headers[j].strip().lower(), s_lbl)] = val

    if not target_map:
        return std_map or tr_map

    std_hits = sum(1 for k in target_map if k in std_map)
    tr_hits = sum(1 for k in target_map if k in tr_map)
    return tr_map if tr_hits > std_hits else std_map


def summarize(records):
    abs_errs = []
    rel_errs = []
    exact_or_zero_true = 0
    matched_cells = 0
    missing_cells = 0
    unparsed_preds = 0

    for rec in records:
        if rec["unparsed"]:
            unparsed_preds += 1
        for true_v, pred_v in rec["pairs"]:
            if pred_v is None:
                missing_cells += 1
                continue
            matched_cells += 1
            ae = abs(pred_v - true_v)
            abs_errs.append(ae)
            if abs(true_v) > 1e-12:
                rel_errs.append(ae / abs(true_v))
            else:
                exact_or_zero_true += 1
                if ae == 0.0:
                    rel_errs.append(0.0)

    mae = sum(abs_errs) / len(abs_errs) if abs_errs else float("nan")
    mape = (sum(rel_errs) / len(rel_errs) * 100.0) if rel_errs else float("nan")
    sorted_rel = sorted(rel_errs)
    med_rel = (
        sorted_rel[len(sorted_rel) // 2] * 100.0 if sorted_rel else float("nan")
    )

    return {
        "charts": len(records),
        "unparsed": unparsed_preds,
        "matched_cells": matched_cells,
        "missing_cells": missing_cells,
        "mae": mae,
        "mape_pct": mape,
        "median_rel_pct": med_rel,
        "zero_true_skipped_rel": exact_or_zero_true,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Mide MAE y error relativo (%) separando value_labels=True/False."
    )
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--preds", required=True, type=Path)
    args = ap.parse_args()

    manifest_by_id = {}
    with args.manifest.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                manifest_by_id[row["id"]] = row

    preds_by_id = {}
    with args.preds.open() as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                outputs = row.get("outputs") or []
                preds_by_id[row["id"]] = outputs[0] if outputs else ""

    grouped = defaultdict(list)
    evaluated = 0

    for cid, pred_text in preds_by_id.items():
        m = manifest_by_id.get(cid)
        if m is None or "target" not in m:
            continue
        evaluated += 1
        target_map = parse_csv_target(m["target"])
        pred_map = parse_pipe_pred(pred_text, target_map)
        pairs = [(t_val, pred_map.get(k)) for k, t_val in target_map.items()]
        rec = {
            "id": cid,
            "pairs": pairs,
            "unparsed": len(pred_map) == 0 and len(target_map) > 0,
        }
        label_key = bool(m.get("value_labels", False))
        grouped[label_key].append(rec)
        grouped["ALL"].append(rec)

    print(f"Gráficas evaluadas: {evaluated} (de {len(preds_by_id)} en predicciones)\n")
    for key in [True, False, "ALL"]:
        if key not in grouped:
            continue
        s = summarize(grouped[key])
        title = (
            "value_labels = True"
            if key is True
            else ("value_labels = False" if key is False else "TOTAL (True + False)")
        )
        print(f"=== {title} ===")
        print(
            f"  Gráficas: {s['charts']} | Sin parsear: {s['unparsed']} | "
            f"Celdas emparejadas: {s['matched_cells']} | Celdas faltantes: {s['missing_cells']}"
        )
        print(
            f"  MAE: {s['mae']:.4f} | Error relativo medio (MAPE): {s['mape_pct']:.2f}% | "
            f"Mediana error relativo: {s['median_rel_pct']:.2f}%"
        )
        if s["zero_true_skipped_rel"] > 0:
            print(f"  Nota: {s['zero_true_skipped_rel']} celdas con target=0 excluidas del % relativo.")
        print()


if __name__ == "__main__":
    main()
