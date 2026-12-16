"""Stage 5 (Cruz): intent router, slot parser, SQL executor."""
from __future__ import annotations
import calendar, re
from sklearn.linear_model import LogisticRegression
from .store import Collection
from .labels import alnum
from .questions import canon, span

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
QW = {"first": 1, "second": 2, "third": 3, "fourth": 4}
QUOTE_RE = re.compile(r"[\"“]([^\"”]{4,})[\"”]")
MONEY_RE = re.compile(r"€\s?(\d[\d.,]*)")
PERIOD_RE = re.compile(r"(?P<m>(?:%s)\s+(?P<my>\d{4}))|(?P<q>Q(?P<qi>[1-4])\s+(?P<qy>\d{4}))|(?P<qw>the\s+(?P<qwi>first|second|third|fourth)\s+quarter\s+of\s+(?P<qwy>\d{4}))|(?P<y>\b(?:19|20)\d{2}\b)" % "|".join(m.capitalize() for m in MONTHS), re.I)
DAY_RE = re.compile(r"(\d{1,2})\s+(%s)\s+(\d{4})" % "|".join(m.capitalize() for m in MONTHS), re.I)


def mask_entities(t: str, sellers=()):
    for name in sorted(sellers, key=len, reverse=True):
        if len(name) >= 4: t = re.sub(re.escape(name), " SELLER ", t, flags=re.I)
    t = QUOTE_RE.sub(" DOCNO ", t); t = MONEY_RE.sub(" AMOUNT ", t); t = DAY_RE.sub(" DAY ", t); t = PERIOD_RE.sub(" PERIOD ", t)
    return re.sub(r"\s+", " ", t)


class Router:
    """bge-small embeddings of entity-masked questions + logistic regression."""
    def __init__(self, sellers=()):
        self.sellers = list(sellers); self.clf = LogisticRegression(max_iter=3000, C=10.0); self._emb = None

    def _embed(self, texts):
        if self._emb is None:
            from sentence_transformers import SentenceTransformer
            from .config import EMBED_MODEL
            self._emb = SentenceTransformer(EMBED_MODEL, device="cpu")
        return self._emb.encode([mask_entities(t, self.sellers) for t in texts], normalize_embeddings=True, batch_size=64, show_progress_bar=False)

    def fit(self, questions):
        self.clf.fit(self._embed([q["question"] for q in questions]), [q["intent"] for q in questions]); return self

    def predict_many(self, texts):
        p = self.clf.predict_proba(self._embed(texts))
        return [(self.clf.classes_[i], float(p[k, i])) for k, i in enumerate(p.argmax(1))]


def find_periods(text):
    t = MONEY_RE.sub(" ", QUOTE_RE.sub(" ", text)); out = []
    for m in PERIOD_RE.finditer(DAY_RE.sub(" ", t)):
        if m.group("m"): kind, y, i = "month", int(m.group("my")), MONTHS[m.group("m").split()[0].lower()]
        elif m.group("q"): kind, y, i = "quarter", int(m.group("qy")), int(m.group("qi"))
        elif m.group("qw"): kind, y, i = "quarter", int(m.group("qwy")), QW[m.group("qwi").lower()]
        else: kind, y, i = "year", int(m.group("y")), None
        s, e = span(kind, y, i); out.append({"kind": kind, "y": y, "i": i, "label": canon(kind, y, i), "start": s, "end": e})
    return out


def pers_only(text):
    """True when the only capitalised phrases after a preposition are period words (e.g. 'in March 2019', 'for Q2 2019')."""
    t = PERIOD_RE.sub(" ", DAY_RE.sub(" ", text))
    return not re.search(r"\b(?:from|by|at|of|for)\s+[A-Z][\w&.\-]+", t)


def parse(text: str, col: Collection, intent: str) -> dict:
    tl = text.lower(); p = {"intent": intent}
    q = QUOTE_RE.search(text); p["inv_no"] = alnum(q.group(1)) if q else None
    pers = find_periods(text); p["periods"] = pers; p["start"], p["end"] = (pers[0]["start"], pers[0]["end"]) if pers else (None, None)
    m = DAY_RE.search(text); p["date"] = f"{m.group(3)}-{MONTHS[m.group(2).lower()]:02d}-{int(m.group(1)):02d}" if m else None
    p["sellers"] = col.find_sellers(QUOTE_RE.sub(" ", text)); p["seller"] = p["sellers"][0] if p["sellers"] else None
    m = MONEY_RE.search(text); p["threshold"] = int(float(re.sub(r"[^\d.]", "", m.group(1).replace(",", ".")) or 0) * 100) if m and re.search(r"above|exceed|greater|more than|worth more|larger|over", tl) else None
    p["names_unknown_seller"] = bool(re.search(r"\b(?:from|by|at|of|for)\s+[A-Z][\w&.\-]+(?:\s+[A-Z][\w&.\-]+){0,3}", QUOTE_RE.sub(" ", text))) and p["seller"] is None and not pers_only(text)
    if intent == "aggregate":
        p["op"] = ("argmax_seller" if re.search(r"which (?:seller|company|supplier|merchant)|name the merchant|most money|top total|largest spending|highest total spending", tl) and p["seller"] is None else
                   "count" if re.search(r"how many|number of|\bcount\b", tl) else
                   "avg" if re.search(r"average|\bmean\b|on average|typical", tl) else
                   "max" if re.search(r"highest|largest|biggest|maximum|\bmax\b|top amount", tl) else
                   "min" if re.search(r"smallest|lowest|minimum|\bmin\b", tl) else "sum")
        p["field"] = "iva" if re.search(r"\bvat\b|\btax\b|\biva\b", tl) else "total"
    if intent == "lookup":
        p["field"] = ("iva" if re.search(r"\bvat\b|tax amount|tax figure", tl) else
                      "seller" if re.search(r"which (?:company|merchant)|who is the (?:seller|issuer)|issuer|merchant is named|company issued|seller on", tl) else
                      "date" if re.search(r"\bdate\b|\bwhen\b|\bdated\b", tl) and not p["date"] else "total")
    return p


def execute(col: Collection, p: dict, candidates=None) -> dict:
    out = {"abstain": False, "answer": None, "evidence": [], "reason": None}
    cand = list(candidates) if candidates is not None else None
    def abst(r): out.update(abstain=True, reason=r, answer=None, evidence=[]); return out
    if cand is not None and not cand: return abst("no_candidates")
    it = p["intent"]
    if it == "lookup":
        if p["inv_no"]: ids = col.ids(inv_no=p["inv_no"], candidates=cand)
        elif p["seller"] and p["date"]: ids = col.ids(seller_id=p["seller"], date=p["date"], candidates=cand)
        else: return abst("unparsed")
        if len(ids) != 1: return abst("no_unique_match" if ids else "unknown_invoice")
        r = col.row(ids[0]); f = p["field"]; val = {"total": r["total"], "iva": r["iva"], "date": r["date"], "seller": r["seller"]}.get(f)
        if val in (None, ""): return abst("field_missing")
        out.update(answer=val, evidence=[ids[0]]); return out
    if it == "compare":
        if len(p["sellers"]) < 2: return abst("unparsed")
        sums, ev = [], []
        for s in p["sellers"][:2]:
            ids = col.ids(seller_id=s, start=p["start"], end=p["end"], candidates=cand)
            if not ids: return abst("empty_group")
            sums.append(col.agg("sum", seller_id=s, start=p["start"], end=p["end"], candidates=cand)); ev += ids
        if None in sums: return abst("no_value")
        if sums[0] == sums[1]: return abst("tie")
        winner = col.display.get(p["sellers"][0] if sums[0] > sums[1] else p["sellers"][1])
        if not winner: return abst("no_name")
        out.update(answer=winner, evidence=sorted(set(ev))); return out
    kw = dict(start=p["start"], end=p["end"], candidates=cand)
    if p["seller"] is not None: kw["seller_id"] = p["seller"]
    elif it in ("filter", "aggregate") and p.get("names_unknown_seller"): return abst("unknown_seller")
    if it == "filter":
        if p.get("threshold") is not None: kw["min_total"] = p["threshold"]
        elif p["seller"] is None: return abst("unknown_seller")
    ids = col.ids(**kw)
    if not ids: return abst("empty_group")
    if it == "filter":
        out.update(answer=sorted(col.db.execute("SELECT inv_no FROM invoices WHERE doc_id IN (%s)" % ",".join("?" * len(ids)), ids).fetchall() and [r[0] for r in col.db.execute("SELECT inv_no FROM invoices WHERE doc_id IN (%s) AND inv_no IS NOT NULL" % ",".join("?" * len(ids)), ids)]), evidence=ids); return out
    op, f = p["op"], p["field"]
    if op == "count": val = len(ids)
    elif op == "avg":
        s, n = col.agg("sum", field=f, **kw), len(ids); val = round(s / n) if s is not None else None
    elif op == "argmax_seller":
        top = col.sums_by_seller(field=f, **kw)
        val = col.display.get(top[0][0]) if top and (len(top) == 1 or top[0][1] != top[1][1]) else None
    else: val = col.agg(op, field=f, **kw)
    if val is None: return abst("no_value")
    out.update(answer=val, evidence=ids); return out
