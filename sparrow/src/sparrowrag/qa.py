"""Stage 5 (Sparrow): intent router, slot parser, SQL executor."""
from __future__ import annotations
import calendar, re
from sklearn.linear_model import LogisticRegression
from .store import Collection
from .questions import canon, span

NO_RE = re.compile(r"\b\d{8}\b"); TAX_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b"); MONEY_RE = re.compile(r"\$\s?\d[\d,]*")
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
QW = {"first": 1, "second": 2, "third": 3, "fourth": 4}
INTENTS = ["lookup", "filter", "aggregate", "compare"]
PERIOD_RE = re.compile(r"(?P<m>(?:%s)\s+(?P<my>\d{4}))|(?P<q>Q(?P<qi>[1-4])\s+(?P<qy>\d{4}))|(?P<qw>the\s+(?P<qwi>first|second|third|fourth)\s+quarter\s+of\s+(?P<qwy>\d{4}))|(?P<y>\b(?:19|20)\d{2}\b)" % "|".join(m.capitalize() for m in MONTHS), re.I)


def mask_entities(t: str):
    t = TAX_RE.sub(" TAXID ", t); t = NO_RE.sub(" IDTOKEN ", t); t = MONEY_RE.sub(" AMOUNT ", t)
    t = PERIOD_RE.sub(" PERIOD ", t)
    return re.sub(r"\s+", " ", t)


class Router:
    """bge-small embeddings of entity-masked questions + logistic regression."""
    def __init__(self):
        self.clf = LogisticRegression(max_iter=3000, C=10.0); self._emb = None

    def _embed(self, texts):
        if self._emb is None:
            from sentence_transformers import SentenceTransformer
            from .config import EMBED_MODEL
            self._emb = SentenceTransformer(EMBED_MODEL, device="cpu")
        return self._emb.encode([mask_entities(t) for t in texts], normalize_embeddings=True, batch_size=64, show_progress_bar=False)

    def fit(self, questions):
        self.clf.fit(self._embed([q["question"] for q in questions]), [q["intent"] for q in questions]); return self

    def predict_many(self, texts):
        p = self.clf.predict_proba(self._embed(texts))
        return [(self.clf.classes_[i], float(p[k, i])) for k, i in enumerate(p.argmax(1))]


def find_periods(text):
    """All period mentions in order -> [{kind, y, i, label, start, end}]."""
    t = TAX_RE.sub(" ", NO_RE.sub(" ", MONEY_RE.sub(" ", text))); out = []
    for m in PERIOD_RE.finditer(t):
        if m.group("m"):
            mo = MONTHS[m.group("m").split()[0].lower()]; kind, y, i = "month", int(m.group("my")), mo
        elif m.group("q"): kind, y, i = "quarter", int(m.group("qy")), int(m.group("qi"))
        elif m.group("qw"): kind, y, i = "quarter", int(m.group("qwy")), QW[m.group("qwi").lower()]
        else: kind, y, i = "year", int(m.group("y")), None
        s, e = span(kind, y, i); out.append({"kind": kind, "y": y, "i": i, "label": canon(kind, y, i), "start": s, "end": e})
    return out


def parse(text: str, col: Collection, intent: str) -> dict:
    tl = text.lower(); p = {"intent": intent, "invoice_nos": NO_RE.findall(text), "tax_ids": TAX_RE.findall(text)}
    pers = find_periods(text); p["periods"] = pers
    p["start"], p["end"] = (pers[0]["start"], pers[0]["end"]) if pers else (None, None)
    m = MONEY_RE.search(text)
    p["threshold"] = int(re.sub(r"\D", "", m.group(0))) * 100 if m and re.search(r"above|exceed|greater|more than|worth more|larger|over", tl) else None
    if intent == "aggregate":
        p["op"] = ("argmax" if re.search(r"which invoice|name the invoice|invoice number has|which invoice number", tl) and re.search(r"highest|largest|biggest|top|maximum", tl) else
                   "count" if re.search(r"how many|number of|\bcount\b", tl) else
                   "avg" if re.search(r"average|\bmean\b|on average", tl) else
                   "max" if re.search(r"highest|largest|biggest|maximum|\bmax\b", tl) else
                   "min" if re.search(r"smallest|lowest|minimum|\bmin\b", tl) else "sum")
        p["field"] = "vat_total" if re.search(r"\bvat\b|\btax\b", tl) else "gross_total"
    if intent == "lookup":
        if p["tax_ids"]: p["field"] = "date" if re.search(r"\bdate\b|\bwhen\b|\bdated\b", tl) else "gross_total"
        else:
            p["field"] = ("n_items" if re.search(r"line items|\bitems\b|separate lines|\blines\b", tl) else
                          "net_total" if re.search(r"\bnet\b|before vat", tl) else
                          "vat_total" if re.search(r"\bvat\b|tax total|tax amount|tax figure", tl) else
                          "client" if re.search(r"client|addressed|billed|issued to|customer|bill to", tl) else
                          "seller" if re.search(r"seller|supplier|sender|company issued|issued by", tl) else
                          "date" if re.search(r"\bdate\b|\bwhen\b|\bdated\b", tl) else "gross_total")
    return p


def _canon_rows(col, ids): return ids


def execute(col: Collection, p: dict, candidates=None) -> dict:
    out = {"abstain": False, "answer": None, "evidence": [], "reason": None}
    cand = list(candidates) if candidates is not None else None
    def abst(r): out.update(abstain=True, reason=r, answer=None, evidence=[]); return out
    if cand is not None and not cand: return abst("no_candidates")
    it = p["intent"]
    if it == "lookup":
        ids = col.ids(invoice_no=p["invoice_nos"][0], candidates=cand) if p["invoice_nos"] else (col.ids(tax_id=p["tax_ids"][0].replace(" ", ""), candidates=cand) if p["tax_ids"] else [])
        if not ids: return abst("unknown_invoice")
        r = col.row(ids[0]); f = p["field"]; val = r.get("n_items") if f == "n_items" else r.get(f)
        if val in (None, ""): return abst("field_missing")
        out.update(answer=val, evidence=[ids[0]]); return out
    if it == "compare":
        if len(p["periods"]) < 2: return abst("unparsed")
        sums, ev = [], []
        for per in p["periods"][:2]:
            ids = col.ids(start=per["start"], end=per["end"], candidates=cand)
            if not ids: return abst("empty_group")
            sums.append(col.agg("sum", start=per["start"], end=per["end"], candidates=cand)); ev += ids
        if sums[0] == sums[1]: return abst("tie")
        out.update(answer=p["periods"][0]["label"] if sums[0] > sums[1] else p["periods"][1]["label"], evidence=sorted(set(ev))); return out
    kw = dict(start=p["start"], end=p["end"], candidates=cand)
    if it == "filter":
        if p.get("threshold") is not None: kw["min_gross"] = p["threshold"]
        elif p["start"] is None: return abst("unparsed")
    if it == "aggregate" and p["start"] is None and not p["periods"]:
        pass   # whole collection
    ids = col.ids(**kw)
    if not ids: return abst("empty_group")
    if it == "filter":
        out.update(answer=[col.row(i)["invoice_no"] for i in ids], evidence=ids); return out
    op, f = p["op"], p["field"]
    if op == "count": val = len(ids)
    elif op == "avg":
        s, n = col.agg("sum", field=f, **kw), col.agg("count", **kw)
        val = round(s / n) if s is not None else None
    elif op == "argmax":
        d = col.argext("max", field=f, **kw); val = col.row(d)["invoice_no"] if d else None
    else: val = col.agg(op, field=f, **kw)
    if val is None: return abst("no_value")
    out.update(answer=val, evidence=ids); return out
