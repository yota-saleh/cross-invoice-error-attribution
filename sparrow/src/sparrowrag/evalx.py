"""Extraction evaluation against gold (Sparrow)."""
from __future__ import annotations
from rapidfuzz import fuzz
from .data import Doc
from .textutil import norm_text

FIELDS = ["invoice_no", "date", "seller", "client", "seller_tax_id", "client_tax_id", "iban", "net_total", "vat_total", "gross_total"]
TEXT_FIELDS = {"seller", "client"}


def gold_value(d: Doc, f): return getattr(d, f)


def field_match(rec, d: Doc, f):
    g, v = gold_value(d, f), rec.get(f)
    if g in ("", None):            # gold absent: correct only if nothing was extracted
        ok = v in (None, "")
    elif f in TEXT_FIELDS:
        ok = v is not None and norm_text(v) == norm_text(g)
    elif f in ("invoice_no", "seller_tax_id", "client_tax_id", "iban"):
        ok = v is not None and str(v).replace(" ", "") == str(g).replace(" ", "")
    else:
        ok = v == g
    return {"gold": g, "pred": v, "correct": bool(ok)}


def match_items(rec_items, gold_items):
    used, tp = set(), 0
    for gi in gold_items:
        for j, ri in enumerate(rec_items):
            if j in used: continue
            if ri["net_worth"] == gi.net_worth and ri["gross"] == gi.gross and ri["qty"] == gi.qty and ri["net_price"] == gi.net_price \
                    and fuzz.ratio(norm_text(ri["desc"]), norm_text(gi.desc)) >= 80:
                used.add(j); tp += 1; break
    return tp


def eval_records(recs: dict, docs: dict):
    rows, ltp, lpred, lgold = [], 0, 0, 0
    for k, d in docs.items():
        rec = recs[k]; row = {"doc_id": k, "split": d.split}
        for f in FIELDS:
            m = field_match(rec, d, f); row[f + "_ok"] = m["correct"]; row[f + "_pred"] = m["pred"]; row[f + "_gold"] = m["gold"]
        tp = match_items(rec["items"], d.items); row.update(item_tp=tp, item_pred=len(rec["items"]), item_gold=len(d.items))
        ltp += tp; lpred += len(rec["items"]); lgold += len(d.items); rows.append(row)
    out = {f: {"exact_match": sum(r[f + "_ok"] for r in rows) / len(rows)} for f in FIELDS}
    P = ltp / lpred if lpred else 0.0; R = ltp / lgold if lgold else 0.0
    out["line_items"] = {"precision": P, "recall": R, "f1": 2 * P * R / (P + R) if P + R else 0.0, "tp": ltp, "pred": lpred, "gold": lgold}
    out["_rows"] = rows
    return out
