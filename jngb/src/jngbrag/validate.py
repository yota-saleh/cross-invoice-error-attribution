"""Stage 3: accounting validation of an extracted record.

Checks (each: pass / fail / unavailable):
  C1  quantity x unit price == line amount            (per line)
  C2  sum of line amounts == printed subtotal
  C3  printed subtotal + VAT - discount == printed total
  C3b sum of line amounts + VAT - discount == printed total   (used to localise errors)
Printed amount, recomputed amount and status are kept separately.
"""
from __future__ import annotations

PASS, FAIL, NA = "pass", "fail", "unavailable"


def validate(rec: dict) -> dict:
    lines = rec.get("lines") or []
    sub, tot, vat, dis = rec.get("subtotal"), rec.get("total"), rec.get("vat"), rec.get("discount")
    out = {"checks": {}}
    # C1
    pairs = [(l["qty"], l["unit"], l["amount"]) for l in lines if l.get("qty") is not None and l.get("unit") is not None and l.get("amount") is not None]
    bad = [i for i, (q, u, a) in enumerate(pairs) if q * u != a]
    out["checks"]["C1_line_arithmetic"] = {"status": NA if not pairs else (FAIL if bad else PASS), "n_bad": len(bad)}
    # C2
    amts = [l["amount"] for l in lines if l.get("amount") is not None]
    if lines and sub is not None and len(amts) == len(lines):
        r = sum(amts)
        out["checks"]["C2_lines_sum_vs_subtotal"] = {"status": PASS if r == sub else FAIL, "printed": sub, "recomputed": r}
    else:
        out["checks"]["C2_lines_sum_vs_subtotal"] = {"status": NA}
    # C3
    if sub is not None and tot is not None:
        r = sub + (vat or 0) - (dis or 0)
        out["checks"]["C3_subtotal_vat_discount_vs_total"] = {"status": PASS if r == tot else FAIL, "printed": tot, "recomputed": r}
    else:
        out["checks"]["C3_subtotal_vat_discount_vs_total"] = {"status": NA}
    # C3b
    if lines and tot is not None and len(amts) == len(lines):
        r = sum(amts) + (vat or 0) - (dis or 0)
        out["checks"]["C3b_lines_vat_discount_vs_total"] = {"status": PASS if r == tot else FAIL, "printed": tot, "recomputed": r}
    else:
        out["checks"]["C3b_lines_vat_discount_vs_total"] = {"status": NA}
    s = {k: v["status"] for k, v in out["checks"].items()}
    c1, c2, c3, c3b = (s["C1_line_arithmetic"], s["C2_lines_sum_vs_subtotal"],
                       s["C3_subtotal_vat_discount_vs_total"], s["C3b_lines_vat_discount_vs_total"])
    n_fail = sum(v == FAIL for v in s.values()); n_na = sum(v == NA for v in s.values())
    # localisation: which printed figure disagrees with the rest
    if n_fail == 0:
        diag = "consistent" if n_na == 0 else "unverifiable"
    elif c2 == FAIL and c3b == PASS and c1 != FAIL:
        diag = "subtotal_disagrees"
    elif c2 == PASS and c3 == FAIL and c1 != FAIL:
        diag = "total_disagrees"
    elif c1 == FAIL and c3 != FAIL:
        diag = "line_amount_disagrees"
    elif c2 == FAIL and c3 != FAIL and c3b == FAIL and c1 != FAIL:
        diag = "line_missing_or_extra"
    else:
        diag = "multiple_disagreements"
    out.update({"n_fail": n_fail, "n_unavailable": n_na, "consistent": n_fail == 0, "diagnosis": diag,
                "status": s})
    return out


def printed_to_record(p) -> dict:
    """Gold printed invoice in the same record format (used by S0)."""
    return {"doc_id": p.doc_id, "invoice_id": p.doc_id, "vendor": p.vendor, "recipient": p.recipient, "date": p.date,
            "subtotal": p.subtotal, "vat": p.vat, "discount": p.discount, "total": p.total,
            "lines": [{"desc": l.description, "qty": l.qty, "unit": l.unit, "amount": l.amount, "conf": {"tag": 1.0, "ocr": 1.0}, "src": []} for l in p.lines],
            "conf": {k: {"tag": 1.0, "ocr": 1.0} for k in ("vendor", "recipient", "invoice_id", "date", "subtotal", "vat", "discount", "total")}, "src": {}}
