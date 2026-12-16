"""Answer-risk models for selective answering.

Both policies use the SAME learner (gradient boosting) trained cross-fitted by
invoice fold; they differ only in input features:
  * confidence-only   (S3-conf):  tagger / OCR confidence, missing fields, #lines
  * validation-aware  (S4):       the above + accounting-check outcomes and diagnosis
Target: the extracted record differs from printed gold in any field or line item.
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

from .evalx import field_match, match_lines, FIELDS
from .validate import validate

DIAGS = ["consistent", "unverifiable", "subtotal_disagrees", "total_disagrees", "line_amount_disagrees", "line_missing_or_extra", "multiple_disagreements"]


def conf_features(rec):
    amt = [f for f in ("subtotal", "vat", "discount", "total") if rec.get(f) is not None]
    tag = [rec["conf"][f]["tag"] for f in amt if f in rec["conf"]] + [l["conf"]["tag"] for l in rec["lines"]]
    ocr = [rec["conf"][f]["ocr"] for f in amt if f in rec["conf"]] + [l["conf"]["ocr"] for l in rec["lines"]]
    allt = tag + [rec["conf"][f]["tag"] for f in ("vendor", "date", "recipient") if f in rec["conf"]]
    allo = ocr + [rec["conf"][f]["ocr"] for f in ("vendor", "date", "recipient") if f in rec["conf"]]
    miss = sum(rec.get(f) is None for f in ("vendor", "date", "recipient", "subtotal", "total"))
    return [min(tag) if tag else 0.0, float(np.mean(allt)) if allt else 0.0, min(ocr) if ocr else 0.0,
            float(np.mean(allo)) if allo else 0.0, miss, np.log1p(len(rec["lines"]))]


def full_features(rec, val=None):
    v = val or validate(rec); s = v["status"]
    f = conf_features(rec)
    f += [float(s["C1_line_arithmetic"] == "fail"), float(s["C2_lines_sum_vs_subtotal"] == "fail"),
          float(s["C3_subtotal_vat_discount_vs_total"] == "fail"), float(s["C3b_lines_vat_discount_vs_total"] == "fail"),
          float(v["n_unavailable"])]
    f += [float(v["diagnosis"] == d) for d in DIAGS]
    return f


def has_error(rec, printed) -> bool:
    """Record differs from printed gold in a way that matters for QA.  Name fields are compared at the
    entity-resolution threshold (fuzzy ratio >= 88), so accent-only OCR misreads are not counted as errors."""
    from rapidfuzz import fuzz
    from .textutil import norm_text
    for f in FIELDS:
        if f in ("vendor", "recipient"):
            g = printed.vendor if f == "vendor" else printed.recipient
            v = rec.get(f)
            if v is None or fuzz.ratio(norm_text(v), norm_text(g)) < 88:
                return True
        elif not field_match(rec, printed, f)["correct"]:
            return True
    tp = match_lines(rec["lines"], printed.lines)
    return not (tp == len(printed.lines) == len(rec["lines"]))


class RiskModels:
    def __init__(self):
        self.models = {}   # (fold, kind) -> clf

    def fit(self, fold, kind, recs, printed, ids):
        X = [(conf_features if kind == "conf" else full_features)(recs[d]) for d in ids]
        y = [int(has_error(recs[d], printed[d])) for d in ids]
        if len(set(y)) < 2:
            self.models[(fold, kind)] = None; return
        clf = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.1, subsample=0.8, random_state=0)
        self.models[(fold, kind)] = clf.fit(X, y)

    def p_error(self, fold, kind, rec):
        m = self.models.get((fold, kind))
        if m is None:
            return 0.0
        x = (conf_features if kind == "conf" else full_features)(rec)
        return float(m.predict_proba([x])[0, 1])
