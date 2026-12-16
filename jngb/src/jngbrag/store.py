"""Stage 4: entity resolution, SQLite store and SQL executor."""
from __future__ import annotations
import sqlite3
from collections import Counter
from rapidfuzz import fuzz
from .textutil import norm_text
from .validate import validate

MONTH_NAMES = {1: "January", 2: "February", 3: "March", 4: "April", 5: "May", 6: "June"}


def resolve_entities(names, threshold=88):
    """Greedy clustering of raw strings; canonical = most frequent surface form."""
    cnt = Counter(n for n in names if n)
    canon, mapping = [], {}
    for n, _ in cnt.most_common():
        for c in canon:
            if fuzz.ratio(norm_text(n), norm_text(c)) >= threshold:
                mapping[n] = c; break
        else:
            canon.append(n); mapping[n] = n
    return mapping, canon


class Collection:
    """A queryable invoice collection built from records (gold or extracted)."""

    def __init__(self, records: dict, name="collection"):
        self.name = name
        self.records = records
        vm, self.vendors = resolve_entities([r["vendor"] for r in records.values()])
        rm, self.recipients = resolve_entities([r["recipient"] for r in records.values()])
        self.db = sqlite3.connect(":memory:")
        c = self.db.cursor()
        c.execute("""CREATE TABLE invoices(doc_id TEXT PRIMARY KEY, vendor TEXT, recipient TEXT, date TEXT, month TEXT,
                     subtotal INTEGER, vat INTEGER, discount INTEGER, total INTEGER, n_lines INTEGER,
                     consistent INTEGER, diagnosis TEXT)""")
        c.execute("CREATE TABLE items(doc_id TEXT, idx INTEGER, descr TEXT, qty INTEGER, unit INTEGER, amount INTEGER)")
        self.val = {}
        for d, r in records.items():
            v = validate(r); self.val[d] = v
            c.execute("INSERT INTO invoices VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                d, vm.get(r["vendor"]) if r["vendor"] else None, rm.get(r["recipient"]) if r["recipient"] else None,
                r["date"], r["date"][:7] if r["date"] else None, r["subtotal"], r["vat"], r["discount"], r["total"],
                len(r["lines"]), int(v["consistent"]), v["diagnosis"]))
            for i, l in enumerate(r["lines"]):
                c.execute("INSERT INTO items VALUES(?,?,?,?,?,?)", (d, i, l["desc"], l["qty"], l["unit"], l["amount"]))
        self.db.commit()

    # ---------------- SQL helpers ----------------
    @staticmethod
    def _where(vendor=None, recipient=None, start=None, end=None, min_total=None, candidates=None, require_date=True):
        cl, args = [], []
        if vendor is not None: cl.append("vendor=?"); args.append(vendor)
        if recipient is not None: cl.append("recipient=?"); args.append(recipient)
        if start is not None: cl.append("date>=?"); args.append(start)
        if end is not None: cl.append("date<=?"); args.append(end)
        if min_total is not None: cl.append("total>?"); args.append(min_total)
        if candidates is not None:
            cl.append("doc_id IN (%s)" % ",".join("?" * len(candidates))); args += list(candidates)
        return (" WHERE " + " AND ".join(cl)) if cl else "", args

    def ids(self, **kw):
        w, a = self._where(**kw)
        return [r[0] for r in self.db.execute("SELECT doc_id FROM invoices" + w + " ORDER BY doc_id", a)]

    def agg(self, op, **kw):
        w, a = self._where(**kw)
        fn = {"sum": "SUM(total)", "count": "COUNT(*)", "avg": "AVG(total)", "max": "MAX(total)", "min": "MIN(total)"}[op]
        return self.db.execute(f"SELECT {fn} FROM invoices" + w, a).fetchone()[0]

    def row(self, doc_id):
        r = self.db.execute("SELECT doc_id,vendor,recipient,date,subtotal,vat,discount,total,n_lines,consistent FROM invoices WHERE doc_id=?", (doc_id,)).fetchone()
        return None if r is None else dict(zip(["doc_id", "vendor", "recipient", "date", "subtotal", "vat", "discount", "total", "n_lines", "consistent"], r))

    def find_vendor(self, text: str, threshold=90):
        """Resolve a vendor mention in free text to a canonical vendor (accent/case-insensitive)."""
        t = norm_text(text); best, bs = None, 0
        for v in self.vendors:
            nv = norm_text(v)
            if nv and nv in t: s = 100 + len(nv) / 100   # longest verbatim match wins
            else: s = fuzz.partial_ratio(nv, t) if len(nv) >= 6 else 0
            if s > bs: best, bs = v, s
        return best if bs >= threshold else None

    def find_all_vendors(self, text: str, threshold=90):
        t = norm_text(text); hits = []
        for v in self.vendors:
            nv = norm_text(v)
            s = 100 if (nv and nv in t) else (fuzz.partial_ratio(nv, t) if len(nv) >= 6 else 0)
            if s >= threshold: hits.append((s, t.find(nv) if nv in t else 10 ** 6, v))
        hits.sort(key=lambda x: (x[1], -x[0]))
        out = []
        for _, _, v in hits:
            if v not in out: out.append(v)
        return out

    def find_recipient(self, text: str, threshold=90):
        t = norm_text(text); best, bs = None, 0
        for v in self.recipients:
            nv = norm_text(v)
            s = 100 + len(nv) / 100 if nv in t else (fuzz.partial_ratio(nv, t) if len(nv) >= 6 else 0)
            if s > bs: best, bs = v, s
        return best if bs >= threshold else None
