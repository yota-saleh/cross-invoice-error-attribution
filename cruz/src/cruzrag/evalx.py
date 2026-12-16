"""Extraction evaluation against gold (Cruz & Castelli)."""
from __future__ import annotations
from rapidfuzz import fuzz
from .data import Doc
from .labels import alnum
from .textutil import norm_text

FIELDS = ["company", "address", "date", "total", "iva", "invoice_number", "nif_seller", "nif_buyer"]


def gold_value(d: Doc, f):
    return {"company": d.company, "address": d.address, "date": d.date, "total": d.total, "iva": d.iva, "invoice_number": d.invoice_number,
            "nif_seller": d.nif_seller, "nif_buyer": d.nif_buyer}[f]


def field_match(rec, d: Doc, f):
    g, v = gold_value(d, f), rec.get(f)
    if g in ("", None): return {"gold": g, "pred": v, "correct": v in (None, ""), "fuzzy": v in (None, "")}
    if v in (None, ""): return {"gold": g, "pred": v, "correct": False, "fuzzy": False}
    if f in ("company", "address"):
        ok = norm_text(v) == norm_text(g); fz = fuzz.ratio(norm_text(v), norm_text(g)) >= 88
    elif f == "invoice_number":
        ok = alnum(v) == alnum(g); fz = ok or fuzz.ratio(alnum(v), alnum(g)) >= 88
    else:
        ok = fz = (v == g)
    return {"gold": g, "pred": v, "correct": bool(ok), "fuzzy": bool(fz)}


def eval_records(recs: dict, docs: dict):
    rows = []
    for k, d in docs.items():
        rec = recs[k]; row = {"doc_id": k}
        for f in FIELDS:
            m = field_match(rec, d, f); row[f + "_ok"] = m["correct"]; row[f + "_fuzzy"] = m["fuzzy"]; row[f + "_pred"] = m["pred"]; row[f + "_gold"] = m["gold"]
        rows.append(row)
    out = {}
    for f in FIELDS:
        has = [r for r in rows if r[f + "_gold"] not in ("", None)]
        out[f] = {"exact_match": sum(r[f + "_ok"] for r in rows) / len(rows), "exact_match_when_gold_present": (sum(r[f + "_ok"] for r in has) / len(has)) if has else None,
                  "fuzzy_match": sum(r[f + "_fuzzy"] for r in rows) / len(rows), "n_gold_present": len(has)}
    out["_rows"] = rows
    return out
