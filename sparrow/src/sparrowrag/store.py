"""Stage 4 (Sparrow): SQLite store and SQL executor.  There are no repeated sellers in this dataset, so invoices are
located by invoice number / seller tax id / period / amount rather than by vendor."""
from __future__ import annotations
import re, sqlite3
from .validate import validate


class Collection:
    def __init__(self, records: dict, name="collection"):
        self.name, self.records = name, records
        self.db = sqlite3.connect(":memory:"); c = self.db.cursor()
        c.execute("""CREATE TABLE invoices(doc_id TEXT PRIMARY KEY, invoice_no TEXT, date TEXT, seller TEXT, client TEXT, seller_tax_id TEXT,
                     net_total INTEGER, vat_total INTEGER, gross_total INTEGER, n_items INTEGER, consistent INTEGER, diagnosis TEXT)""")
        self.val = {}
        for d, r in records.items():
            v = validate(r); self.val[d] = v
            c.execute("INSERT INTO invoices VALUES(?,?,?,?,?,?,?,?,?,?,?,?)", (
                d, re.sub(r"\s", "", r["invoice_no"]) if r.get("invoice_no") else None, r.get("date"), r.get("seller"), r.get("client"),
                re.sub(r"\s", "", r["seller_tax_id"]) if r.get("seller_tax_id") else None, r.get("net_total"), r.get("vat_total"), r.get("gross_total"),
                len(r["items"]), int(v["consistent"]), v["diagnosis"]))
        self.db.commit()

    @staticmethod
    def _where(start=None, end=None, min_gross=None, candidates=None, invoice_no=None, tax_id=None):
        cl, a = [], []
        if start is not None: cl.append("date>=?"); a.append(start)
        if end is not None: cl.append("date<=?"); a.append(end)
        if start is not None or end is not None: cl.append("date IS NOT NULL")
        if min_gross is not None: cl.append("gross_total>?"); a.append(min_gross)
        if invoice_no is not None: cl.append("invoice_no=?"); a.append(invoice_no)
        if tax_id is not None: cl.append("seller_tax_id=?"); a.append(tax_id)
        if candidates is not None: cl.append("doc_id IN (%s)" % ",".join("?" * len(candidates))); a += list(candidates)
        return (" WHERE " + " AND ".join(cl)) if cl else "", a

    def ids(self, **kw):
        w, a = self._where(**kw)
        return [r[0] for r in self.db.execute("SELECT doc_id FROM invoices" + w + " ORDER BY doc_id", a)]

    def agg(self, op, field="gross_total", **kw):
        w, a = self._where(**kw)
        fn = {"sum": f"SUM({field})", "count": "COUNT(*)", "avg": f"AVG({field})", "max": f"MAX({field})", "min": f"MIN({field})"}[op]
        return self.db.execute(f"SELECT {fn} FROM invoices" + w + (" AND " if w else " WHERE ") + f"{field} IS NOT NULL" if op != "count" else f"SELECT COUNT(*) FROM invoices" + w, a).fetchone()[0]

    def argext(self, which, field="gross_total", **kw):
        w, a = self._where(**kw)
        rows = self.db.execute(f"SELECT doc_id,{field} FROM invoices" + w + (" AND " if w else " WHERE ") + f"{field} IS NOT NULL ORDER BY {field} {'DESC' if which == 'max' else 'ASC'}, doc_id LIMIT 2", a).fetchall()
        if not rows or (len(rows) > 1 and rows[0][1] == rows[1][1]): return None
        return rows[0][0]

    def row(self, doc_id):
        cols = ["doc_id", "invoice_no", "date", "seller", "client", "seller_tax_id", "net_total", "vat_total", "gross_total", "n_items", "consistent"]
        r = self.db.execute("SELECT " + ",".join(cols) + " FROM invoices WHERE doc_id=?", (doc_id,)).fetchone()
        return None if r is None else dict(zip(cols, r))
