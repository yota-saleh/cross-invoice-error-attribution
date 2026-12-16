"""Answer-risk models (Sparrow): same learner for both policies, different features.
S3-conf: confidence only.  S4: confidence + accounting-check outcomes.  Target: record differs from gold."""
from __future__ import annotations
import numpy as np
from rapidfuzz import fuzz
from sklearn.ensemble import GradientBoostingClassifier
from .evalx import match_items
from .textutil import norm_text
from .validate import validate, DIAGS

AMT = ("net_total", "vat_total", "gross_total"); TXT = ("invoice_no", "date", "seller", "client")


def conf_features(rec):
    tag = [rec["conf"][f]["tag"] for f in AMT if rec.get(f) is not None and f in rec["conf"]] + [it["conf"]["tag"] for it in rec["items"]]
    ocr = [rec["conf"][f]["ocr"] for f in AMT if rec.get(f) is not None and f in rec["conf"]] + [it["conf"]["ocr"] for it in rec["items"]]
    allt = tag + [rec["conf"][f]["tag"] for f in TXT if f in rec["conf"]]; allo = ocr + [rec["conf"][f]["ocr"] for f in TXT if f in rec["conf"]]
    miss = sum(rec.get(f) in (None, "") for f in TXT + AMT)
    return [min(tag) if tag else 0.0, float(np.mean(allt)) if allt else 0.0, min(ocr) if ocr else 0.0, float(np.mean(allo)) if allo else 0.0, miss, np.log1p(len(rec["items"]))]


def full_features(rec, val=None):
    v = val or validate(rec); s = v["status"]
    return conf_features(rec) + [float(x == "fail") for x in s.values()] + [float(v["n_unavailable"])] + [float(v["diagnosis"] == d) for d in DIAGS]


def has_error(rec, d) -> bool:
    """Record differs from gold in a way that matters for QA (IBAN is not used by any question and is excluded)."""
    if str(rec.get("invoice_no") or "").replace(" ", "") != d.invoice_no.replace(" ", ""): return True
    if rec.get("date") != d.date: return True
    for f in AMT:
        if rec.get(f) != getattr(d, f): return True
    for f in ("seller", "client"):
        if rec.get(f) is None or fuzz.ratio(norm_text(rec[f]), norm_text(getattr(d, f))) < 88: return True
    if str(rec.get("seller_tax_id") or "").replace(" ", "") != d.seller_tax_id.replace(" ", ""): return True
    tp = match_items(rec["items"], d.items)
    return not (tp == len(d.items) == len(rec["items"]))


class RiskModels:
    def __init__(self): self.models = {}

    def fit(self, fold, kind, recs, docs, ids):
        X = [(conf_features if kind == "conf" else full_features)(recs[d]) for d in ids]; y = [int(has_error(recs[d], docs[d])) for d in ids]
        if len(set(y)) < 2: self.models[(fold, kind)] = None; return
        self.models[(fold, kind)] = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.1, subsample=0.8, random_state=0).fit(X, y)

    def p_error(self, fold, kind, rec):
        m = self.models.get((fold, kind))
        return 0.0 if m is None else float(m.predict_proba([(conf_features if kind == "conf" else full_features)(rec)])[0, 1])
