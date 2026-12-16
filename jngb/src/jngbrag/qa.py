"""Stage 5: query router, slot parser and SQL executor."""
from __future__ import annotations
import calendar, re
from dataclasses import dataclass, field
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .store import Collection
from .textutil import norm_text

ID_RE = re.compile(r"INV-\d{4}-\d{4}")
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
INTENTS = ["lookup", "filter", "aggregate", "compare", "validate"]


_PERIOD_RE = re.compile(r"(the first quarter of 2026|Q1 2026|(?:January|February|March|April|May|June) 2026)", re.I)


def mask_entities(t: str, vendors=(), recipients=()):
    """Replace entity values by placeholders so the router learns phrasing, not names."""
    for name in sorted(list(vendors) + list(recipients), key=len, reverse=True):
        t = re.sub(re.escape(name), " ENTITY ", t)
    t = re.sub(r"\d{1,2} (?:January|February|March|April|May|June) 2026", " DAY ", t)
    t = _PERIOD_RE.sub(" PERIOD ", t)
    t = ID_RE.sub(" IDTOKEN ", t)
    t = re.sub(r"\b\d[\d,.]*\b", " NUM ", t)
    return re.sub(r"\s+", " ", t)


class Router:
    """Intent classifier over entity-masked questions.
    kind='tfidf': word 1-2gram TF-IDF + LR;  kind='dense': bge-small sentence embeddings + LR."""
    def __init__(self, kind="dense", vendors=(), recipients=()):
        self.kind, self.vendors, self.recipients = kind, list(vendors), list(recipients)
        self.clf = LogisticRegression(max_iter=3000, C=10.0)
        self.tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True) if kind == "tfidf" else None
        self._emb = None

    def _m(self, t):
        return mask_entities(t, self.vendors, self.recipients)

    def _embed(self, texts):
        if self._emb is None:
            from sentence_transformers import SentenceTransformer
            from .config import EMBED_MODEL
            self._emb = SentenceTransformer(EMBED_MODEL, device="cpu")
        return self._emb.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)

    def _x(self, texts, fit=False):
        texts = [self._m(t) for t in texts]
        if self.kind == "tfidf":
            return self.tf.fit_transform(texts) if fit else self.tf.transform(texts)
        return self._embed(texts)

    def fit(self, questions):
        self.clf.fit(self._x([q["question"] for q in questions], fit=True), [q["intent"] for q in questions]); return self

    def predict_many(self, texts):
        p = self.clf.predict_proba(self._x(texts))
        return [(self.clf.classes_[i], float(p[k, i])) for k, i in enumerate(p.argmax(1))]

    def predict(self, text):
        return self.predict_many([text])[0]


def _period(text):
    t = text.lower()
    if re.search(r"\bq1\b|first quarter", t):
        return ("q1", "2026-01-01", "2026-03-31")
    for name, mi in MONTHS.items():
        if re.search(rf"\b{name}\b", t):
            last = calendar.monthrange(2026, mi)[1]
            return (f"2026-{mi:02d}", f"2026-{mi:02d}-01", f"2026-{mi:02d}-{last:02d}")
    return (None, None, None)


def parse(text: str, col: Collection, intent: str) -> dict:
    t = text; tl = text.lower()
    p = {"intent": intent, "ids": ID_RE.findall(t)}
    p["period"], p["start"], p["end"] = _period(t)
    vs = col.find_all_vendors(t); p["vendors"] = vs; p["vendor"] = vs[0] if vs else None
    p["recipient"] = col.find_recipient(t)
    if intent == "aggregate":
        p["op"] = ("count" if re.search(r"how many|number of|\bcount\b", tl) else
                   "avg" if re.search(r"average|\bmean\b|on average", tl) else
                   "max" if re.search(r"largest|biggest|highest|maximum|\bmax\b", tl) else
                   "min" if re.search(r"smallest|lowest|minimum|\bmin\b", tl) else "sum")
    if intent == "lookup":
        f = ("n_lines" if re.search(r"line items|\blines\b|\bitems\b|separate lines", tl) else
             "vat" if re.search(r"\bvat\b|\btax\b", tl) else
             "subtotal" if re.search(r"subtotal|\bnet\b", tl) else
             "recipient" if re.search(r"billed to|customer|addressed|bill-to|to whom|received", tl) else
             "vendor" if re.search(r"who issued|vendor|supplier|sender|issued by|sent", tl) else
             "date" if re.search(r"\bdate\b|\bwhen\b|\bdated\b", tl) and not p["vendors"] else
             "total")
        p["field"] = f
        m = re.search(r"(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})", tl)
        if m and not p["ids"]:
            p["desc_date"] = f"{m.group(3)}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
            p["field"] = "total"
    if intent == "filter":
        m = re.search(r"(?:eur\s*|exceeds\s+|above\s+|than\s+)(\d[\d,. ]*\d)", tl)
        if re.search(r"above|exceed|greater than|more than|worth more", tl) and m:
            p["threshold"] = int(re.sub(r"\D", "", m.group(1))) * 100
    return p


def _exec_ids(col, ids):
    return [i for i in ids]


def execute(col: Collection, p: dict, candidates=None) -> dict:
    """Run a parsed query against the collection (optionally restricted to candidate invoice ids)."""
    out = {"abstain": False, "answer": None, "evidence": [], "reason": None}
    intent = p["intent"]
    cand = list(candidates) if candidates is not None else None
    if cand is not None and not cand:
        out.update(abstain=True, reason="no_candidates"); return out

    def abst(r):
        out.update(abstain=True, reason=r, answer=None, evidence=[]); return out

    if intent == "lookup":
        if p["ids"]:
            r = col.row(p["ids"][0])
            if r is None or (cand is not None and p["ids"][0] not in cand): return abst("unknown_invoice")
            ids = [p["ids"][0]]
        elif p.get("desc_date") and p["vendor"]:
            ids = col.ids(vendor=p["vendor"], start=p["desc_date"], end=p["desc_date"], candidates=cand)
            if len(ids) != 1: return abst("no_unique_match")
            r = col.row(ids[0])
        else:
            return abst("unparsed")
        f = p["field"]
        val = {"n_lines": r["n_lines"]}.get(f, r.get(f))
        if val is None: return abst("field_missing")
        out.update(answer=val, evidence=ids); return out

    if intent in ("filter", "aggregate", "compare") or (intent == "validate" and not p["ids"]):
        if intent == "compare":
            if len(p["vendors"]) < 2 or p["start"] is None: return abst("unparsed")
            sums, ev = [], []
            for v in p["vendors"][:2]:
                ids = col.ids(vendor=v, start=p["start"], end=p["end"], candidates=cand)
                if not ids: return abst("empty_group")
                sums.append(col.agg("sum", vendor=v, start=p["start"], end=p["end"], candidates=cand)); ev += ids
            if sums[0] == sums[1]: return abst("tie")
            out.update(answer=p["vendors"][0] if sums[0] > sums[1] else p["vendors"][1], evidence=sorted(ev)); return out
        kw = dict(start=p["start"], end=p["end"], candidates=cand)
        if intent == "filter" and p.get("threshold") is not None:
            kw["min_total"] = p["threshold"]
        elif intent == "filter" and p.get("recipient") and not p["vendors"]:
            kw["recipient"] = p["recipient"]
        else:
            if not p["vendor"]: return abst("unknown_vendor")
            kw["vendor"] = p["vendor"]
        if intent in ("aggregate", "validate") and not p["vendor"]: return abst("unknown_vendor")
        if intent == "filter" and p.get("threshold") is None and kw.get("recipient") is None and not p["vendor"]: return abst("unparsed")
        ids = col.ids(**kw)
        if not ids: return abst("empty_group")
        if intent == "filter":
            out.update(answer=ids, evidence=ids); return out
        if intent == "validate":
            n_bad = sum(1 for i in ids if not col.row(i)["consistent"])
            out.update(answer=n_bad, evidence=ids); return out
        op = p["op"]
        if op == "count": val = len(ids)
        elif op == "avg": val = round(col.agg("sum", **kw) / len(ids))
        else: val = col.agg(op, **kw)
        out.update(answer=val, evidence=ids); return out

    if intent == "validate":
        r = col.row(p["ids"][0])
        if r is None or (cand is not None and p["ids"][0] not in cand): return abst("unknown_invoice")
        out.update(answer="yes" if r["consistent"] else "no", evidence=[p["ids"][0]]); return out
    return abst("unparsed")
