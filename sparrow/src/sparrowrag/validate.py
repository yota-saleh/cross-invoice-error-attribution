"""Stage 3 (Sparrow): accounting validation.  Each check is pass / fail / unavailable.
  C1 qty x net price == net worth      (per item)       C4 sum of item gross == gross total
  C2 net worth x (1+VAT%) == gross     (per item)       C5 net total + VAT total == gross total
  C3 sum of item net worth == net total                 C6 VAT total == VAT% x net total
Tolerances: 1 cent per rounded row, n_items cents for sums."""
from __future__ import annotations
import re

PASS, FAIL, NA = "pass", "fail", "unavailable"
DIAGS = ["consistent", "unverifiable", "item_amount_disagrees", "net_total_disagrees", "gross_total_disagrees", "vat_total_disagrees", "item_missing_or_extra", "multiple_disagreements"]


def _rate(items):
    for it in items:
        m = re.fullmatch(r"(\d+)\s?%", (it.get("vat") or "").strip())
        if m: return int(m.group(1)) / 100
    return None


def validate(rec: dict) -> dict:
    items = rec.get("items") or []; n = max(1, len(items)); rate = _rate(items)
    nt, vt, gt = rec.get("net_total"), rec.get("vat_total"), rec.get("gross_total")
    st = {}
    c1 = [(it["qty"], it["net_price"], it["net_worth"]) for it in items if None not in (it.get("qty"), it.get("net_price"), it.get("net_worth"))]
    st["C1_qty_x_price"] = NA if not c1 else (FAIL if any(abs(round(q * p / 100) - w) > 1 for q, p, w in c1) else PASS)
    c2 = [(it["net_worth"], it["gross"], rate) for it in items if it.get("net_worth") is not None and it.get("gross") is not None and rate is not None]
    st["C2_net_to_gross"] = NA if not c2 else (FAIL if any(abs(round(w * (1 + r)) - g) > 1 for w, g, r in c2) else PASS)
    nets = [it["net_worth"] for it in items if it.get("net_worth") is not None]
    st["C3_items_vs_net_total"] = NA if (not items or len(nets) != len(items) or nt is None) else (PASS if abs(sum(nets) - nt) <= n else FAIL)
    grs = [it["gross"] for it in items if it.get("gross") is not None]
    st["C4_items_vs_gross_total"] = NA if (not items or len(grs) != len(items) or gt is None) else (PASS if abs(sum(grs) - gt) <= n else FAIL)
    st["C5_net_plus_vat_vs_gross"] = NA if None in (nt, vt, gt) else (PASS if abs(nt + vt - gt) <= 1 else FAIL)
    st["C6_vat_rate"] = NA if (nt is None or vt is None or rate is None) else (PASS if abs(round(nt * rate) - vt) <= n else FAIL)
    f = {k: v == FAIL for k, v in st.items()}; n_fail = sum(f.values()); n_na = sum(v == NA for v in st.values())
    if n_fail == 0: diag = "consistent" if n_na == 0 else "unverifiable"
    elif (f["C1_qty_x_price"] or f["C2_net_to_gross"]) and not (f["C3_items_vs_net_total"] and f["C4_items_vs_gross_total"]): diag = "item_amount_disagrees"
    elif f["C3_items_vs_net_total"] and f["C4_items_vs_gross_total"] and not f["C5_net_plus_vat_vs_gross"]: diag = "item_missing_or_extra"
    elif f["C3_items_vs_net_total"] and not f["C4_items_vs_gross_total"]: diag = "net_total_disagrees"
    elif f["C4_items_vs_gross_total"] and not f["C3_items_vs_net_total"]: diag = "gross_total_disagrees"
    elif f["C5_net_plus_vat_vs_gross"] and f["C6_vat_rate"] and not (f["C3_items_vs_net_total"] or f["C4_items_vs_gross_total"]): diag = "vat_total_disagrees"
    else: diag = "multiple_disagreements"
    return {"status": st, "n_fail": n_fail, "n_unavailable": n_na, "consistent": n_fail == 0, "diagnosis": diag}
