"""Answer-risk models (Cruz): same learner for both policies, different features.
S3-conf: OCR / tagger confidence only.  S4: confidence + validation outcomes (NIF check digits, VAT/date/total plausibility).
Target: the extracted record differs from gold in a field that matters for QA."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from .evalx import field_match
from .validate import validate, DIAGS

KEY = ("total", "iva", "date", "company", "invoice_number", "nif_seller")


def conf_features(rec):
    tag = [rec["conf"][f]["tag"] for f in KEY if rec.get(f) not in (None, "") and f in rec["conf"]]
    ocr = [rec["conf"][f]["ocr"] for f in KEY if rec.get(f) not in (None, "") and f in rec["conf"]]
    t_tot = rec["conf"].get("total", {}).get("tag", 0.0) if rec.get("total") is not None else 0.0
    t_dat = rec["conf"].get("date", {}).get("tag", 0.0) if rec.get("date") else 0.0
    miss = sum(rec.get(f) in (None, "") for f in ("total", "date", "company", "invoice_number", "nif_seller"))
    return [min(tag) if tag else 0.0, float(np.mean(tag)) if tag else 0.0, min(ocr) if ocr else 0.0, float(np.mean(ocr)) if ocr else 0.0, t_tot, t_dat, miss]


def full_features(rec, val=None):
    v = val or validate(rec)
    return conf_features(rec) + [float(x == "fail") for x in v["status"].values()] + [float(v["n_unavailable"])] + [float(v["diagnosis"] == d) for d in DIAGS]


def has_error(rec, d) -> bool:
    """Record is wrong in a way that changes QA answers: total, date, or seller identity (NIF equal OR company fuzzy >= 88).
    Invoice-number / address / VAT noise is excluded, otherwise ~89% of OCR records count as 'wrong' and the target is saturated."""
    if not field_match(rec, d, "total")["correct"] or not field_match(rec, d, "date")["correct"]: return True
    nif_ok = bool(d.nif_seller) and rec.get("nif_seller") == d.nif_seller
    comp_ok = field_match(rec, d, "company")["fuzzy"] and bool(d.company)
    return not (nif_ok or comp_ok or (not d.nif_seller and not d.company))


class RiskModels:
    def __init__(self): self.models = {}

    def fit(self, fold, kind, recs, docs, ids):
        X = [(conf_features if kind == "conf" else full_features)(recs[d]) for d in ids]; y = [int(has_error(recs[d], docs[d])) for d in ids]
        if len(set(y)) < 2: self.models[(fold, kind)] = None; return
        self.models[(fold, kind)] = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.1, subsample=0.8, random_state=0).fit(X, y)

    def p_error(self, fold, kind, rec):
        m = self.models.get((fold, kind))
        return 0.0 if m is None else float(m.predict_proba([(conf_features if kind == "conf" else full_features)(rec)])[0, 1])
