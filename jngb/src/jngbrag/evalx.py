"""Extraction evaluation against printed gold."""
from __future__ import annotations
from rapidfuzz import fuzz
from .data import PrintedInvoice
from .textutil import norm_text

FIELDS = ["invoice_id", "vendor", "recipient", "date", "subtotal", "vat", "discount", "total"]


def field_match(rec, p: PrintedInvoice, f):
    g = {"invoice_id": p.doc_id, "vendor": p.vendor, "recipient": p.recipient, "date": p.date,
         "subtotal": p.subtotal, "vat": p.vat, "discount": p.discount, "total": p.total}[f]
    v = rec.get(f)
    if f in ("vendor", "recipient"):
        ok = v is not None and norm_text(v) == norm_text(g)
        exact = v == g
    else:
        ok = exact = (v == g)
    return {"gold": g, "pred": v, "correct": bool(ok), "exact": bool(exact)}


def match_lines(rec_lines, gold_lines):
    """One-to-one greedy match: amount and quantity equal, description similar."""
    used, tp = set(), 0
    for gl in gold_lines:
        for j, rl in enumerate(rec_lines):
            if j in used:
                continue
            if rl["amount"] == gl.amount and (rl["qty"] == gl.qty) and fuzz.ratio(norm_text(rl["desc"]), norm_text(gl.description)) >= 85 \
                    and (gl.unit is None or rl["unit"] == gl.unit):
                used.add(j); tp += 1; break
    return tp


def eval_records(recs: dict, printed: dict):
    rows, ltp, lpred, lgold = [], 0, 0, 0
    for d, p in printed.items():
        rec = recs[d]
        row = {"doc_id": d}
        for f in FIELDS:
            m = field_match(rec, p, f)
            row[f + "_ok"] = m["correct"]; row[f + "_pred"] = m["pred"]; row[f + "_gold"] = m["gold"]
        tp = match_lines(rec["lines"], p.lines)
        row["line_tp"], row["line_pred"], row["line_gold"] = tp, len(rec["lines"]), len(p.lines)
        ltp += tp; lpred += len(rec["lines"]); lgold += len(p.lines)
        rows.append(row)
    out = {}
    for f in FIELDS:
        tp = sum(r[f + "_ok"] for r in rows)
        npred = sum(r[f + "_pred"] is not None for r in rows)
        ngold = sum(r[f + "_gold"] is not None for r in rows)
        # correct when gold is None and pred is None counts as correct row-wise (exact match)
        out[f] = {"exact_match": tp / len(rows), "precision": (sum(r[f + "_ok"] and r[f + "_pred"] is not None for r in rows) / npred) if npred else 0.0,
                  "recall": (sum(r[f + "_ok"] and r[f + "_gold"] is not None for r in rows) / ngold) if ngold else 0.0}
        p_, r_ = out[f]["precision"], out[f]["recall"]
        out[f]["f1"] = 2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0
    P = ltp / lpred if lpred else 0.0; R = ltp / lgold if lgold else 0.0
    out["line_items"] = {"precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0, "tp": ltp, "pred": lpred, "gold": lgold}
    out["_rows"] = rows
    return out
