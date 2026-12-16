"""Stage 4 (Cruz): seller entity resolution, SQLite store, SQL executor."""
from __future__ import annotations
import re, sqlite3
from collections import Counter, defaultdict
from rapidfuzz import fuzz
from .labels import alnum
from .textutil import norm_text, nif_digits, nif_valid
from .validate import validate


def resolve_sellers(records: dict):
    """doc_id -> seller_id.  Records sharing a (checksum-valid or any 9-digit) NIF form one seller; records without a NIF
    join the seller whose known company spelling is fuzzily equal (>= 88), else become their own seller."""
    by_nif = defaultdict(list); no_nif = []
    for d, r in records.items():
        n = nif_digits(r.get("nif_seller"))
        (by_nif[n].append(d) if len(n) == 9 else no_nif.append(d))
    sid, names = {}, {}
    for n, ds in by_nif.items():
        for d in ds: sid[d] = "nif:" + n
        names["nif:" + n] = {norm_text(records[d]["company"]) for d in ds if records[d].get("company")}
    for d in sorted(no_nif):
        nm = norm_text(records[d].get("company") or "")
        best, bs = None, 0
        for s, ns in names.items():
            for x in ns:
                r = fuzz.ratio(nm, x)
                if r > bs: best, bs = s, r
        if nm and bs >= 88: sid[d] = best
        else:
            s = "name:" + (nm or d); sid[d] = s; names.setdefault(s, set()).add(nm)
    return sid


class Collection:
    def __init__(self, records: dict, name="collection"):
        self.name, self.records = name, records
        self.sid = resolve_sellers(records)
        spell = defaultdict(Counter)
        for d, r in records.items():
            if r.get("company"): spell[self.sid[d]][r["company"].strip()] += 1
        self.display = {s: c.most_common(1)[0][0] for s, c in spell.items()}
        self.variants = {s: {norm_text(x) for x in c} for s, c in spell.items()}
        self.db = sqlite3.connect(":memory:"); c = self.db.cursor()
        c.execute("""CREATE TABLE invoices(doc_id TEXT PRIMARY KEY, inv_no TEXT, date TEXT, seller_id TEXT, nif_seller TEXT, total INTEGER, iva INTEGER, consistent INTEGER, diagnosis TEXT)""")
        self.val = {}
        for d, r in records.items():
            v = validate(r); self.val[d] = v
            c.execute("INSERT INTO invoices VALUES(?,?,?,?,?,?,?,?,?)", (d, alnum(r.get("invoice_number")) or None, r.get("date"), self.sid[d], nif_digits(r.get("nif_seller")) or None,
                                                                          r.get("total"), r.get("iva"), int(v["consistent"]), v["diagnosis"]))
        self.db.commit()

    @staticmethod
    def _where(seller_id=None, start=None, end=None, min_total=None, candidates=None, inv_no=None, date=None):
        cl, a = [], []
        if seller_id is not None: cl.append("seller_id=?"); a.append(seller_id)
        if start is not None: cl.append("date>=?"); a.append(start)
        if end is not None: cl.append("date<=?"); a.append(end)
        if min_total is not None: cl.append("total>?"); a.append(min_total)
        if inv_no is not None: cl.append("inv_no=?"); a.append(inv_no)
        if date is not None: cl.append("date=?"); a.append(date)
        if candidates is not None: cl.append("doc_id IN (%s)" % ",".join("?" * len(candidates))); a += list(candidates)
        return (" WHERE " + " AND ".join(cl)) if cl else "", a

    def ids(self, **kw):
        w, a = self._where(**kw)
        return [r[0] for r in self.db.execute("SELECT doc_id FROM invoices" + w + " ORDER BY doc_id", a)]

    def agg(self, op, field="total", **kw):
        w, a = self._where(**kw)
        if op == "count": return self.db.execute("SELECT COUNT(*) FROM invoices" + w, a).fetchone()[0]
        fn = {"sum": f"SUM({field})", "avg": f"AVG({field})", "max": f"MAX({field})", "min": f"MIN({field})"}[op]
        return self.db.execute(f"SELECT {fn} FROM invoices" + w + (" AND " if w else " WHERE ") + f"{field} IS NOT NULL", a).fetchone()[0]

    def sums_by_seller(self, field="total", **kw):
        w, a = self._where(**kw)
        return self.db.execute(f"SELECT seller_id,SUM({field}) FROM invoices" + w + (" AND " if w else " WHERE ") + f"{field} IS NOT NULL GROUP BY seller_id ORDER BY SUM({field}) DESC, seller_id", a).fetchall()

    def row(self, doc_id):
        cols = ["doc_id", "inv_no", "date", "seller_id", "nif_seller", "total", "iva"]
        r = self.db.execute("SELECT " + ",".join(cols) + " FROM invoices WHERE doc_id=?", (doc_id,)).fetchone()
        return None if r is None else dict(zip(cols, r)) | {"seller": self.display.get(r[3])}

    def find_sellers(self, text: str, threshold=90):
        """Seller mentions in free text -> seller ids in order of appearance (accent/case-insensitive)."""
        t = " " + norm_text(text) + " "; hits = []
        for s, vs in self.variants.items():
            best, pos = 0, 10 ** 6
            for v in vs:
                if len(v) < 4: continue
                if f" {v} " in t: sc, p = 100 + len(v) / 100, t.find(f" {v} ")
                elif len(v) >= 7: sc, p = fuzz.partial_ratio(v, t), 10 ** 5
                else: continue
                if sc > best: best, pos = sc, p
            if best >= threshold: hits.append((pos, -best, s))
        hits.sort(); out = []
        for _, _, s in hits:
            if s not in out: out.append(s)
        return out
