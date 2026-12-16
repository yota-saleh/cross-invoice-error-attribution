"""Stage 3 (Cruz): validation of an extracted receipt record.  Receipts have no line items, so the available checks are
  V1 seller NIF check digit (Portuguese mod-11)     V4 date plausibility (2017-2021)
  V2 buyer NIF check digit                            V5 total plausibility (0 < total <= 5,000.00)
  V3 VAT amount plausible: iva <= 18.71% of total (23% VAT is the highest rate) and >= 0
Each check is pass / fail / unavailable."""
from __future__ import annotations
from .textutil import nif_valid

PASS, FAIL, NA = "pass", "fail", "unavailable"
DIAGS = ["consistent", "unverifiable", "nif_invalid", "vat_implausible", "date_implausible", "total_implausible", "multiple_failures"]


def validate(rec: dict) -> dict:
    st = {}
    for key, field in (("V1_seller_nif", "nif_seller"), ("V2_buyer_nif", "nif_buyer")):
        v = nif_valid(rec.get(field)) if rec.get(field) else None
        st[key] = NA if v is None else (PASS if v else FAIL)
    t, iva = rec.get("total"), rec.get("iva")
    st["V3_vat_plausible"] = NA if (t is None or iva is None) else (PASS if 0 <= iva <= 0.1871 * t + 1 else FAIL)
    d = rec.get("date")
    st["V4_date_plausible"] = NA if not d else (PASS if "2017-01-01" <= d <= "2021-12-31" else FAIL)
    st["V5_total_plausible"] = NA if t is None else (PASS if 0 < t <= 500000 else FAIL)
    f = {k: v == FAIL for k, v in st.items()}; n_fail = sum(f.values()); n_na = sum(v == NA for v in st.values())
    if n_fail == 0: diag = "consistent" if n_na <= 2 else "unverifiable"
    elif n_fail > 1: diag = "multiple_failures"
    elif f["V1_seller_nif"] or f["V2_buyer_nif"]: diag = "nif_invalid"
    elif f["V3_vat_plausible"]: diag = "vat_implausible"
    elif f["V4_date_plausible"]: diag = "date_implausible"
    else: diag = "total_implausible"
    return {"status": st, "n_fail": n_fail, "n_unavailable": n_na, "consistent": n_fail == 0, "diagnosis": diag}
