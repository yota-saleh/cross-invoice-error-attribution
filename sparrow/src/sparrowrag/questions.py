"""Cross-invoice QA benchmark for Sparrow (no repeated sellers => questions use invoice numbers, seller tax ids,
periods and amounts).  Gold comes from the labels.  Router-training phrasings differ from test phrasings."""
from __future__ import annotations
import calendar, random
from collections import defaultdict
from .data import Doc

MONTHS = {i: calendar.month_name[i] for i in range(1, 13)}
QWORD = {1: "first", 2: "second", 3: "third", 4: "fourth"}
NO_DATA_YEARS = [2022, 2010]


def canon(kind, y, i=None):
    if kind == "year": return f"{y}"
    return f"{y}-Q{i}" if kind == "quarter" else f"{y}-{i:02d}"


def span(kind, y, i=None):
    if kind == "year": return f"{y}-01-01", f"{y}-12-31"
    if kind == "quarter": a, b = 3 * (i - 1) + 1, 3 * i; return f"{y}-{a:02d}-01", f"{y}-{b:02d}-{calendar.monthrange(y, b)[1]:02d}"
    return f"{y}-{i:02d}-01", f"{y}-{i:02d}-{calendar.monthrange(y, i)[1]:02d}"


def surface(rng, kind, y, i=None):
    if kind == "year": return str(y)
    if kind == "quarter": return rng.choice([f"Q{i} {y}", f"the {QWORD[i]} quarter of {y}"])
    return f"{MONTHS[i]} {y}"


TRAIN = {
 "lookup:gross": ["What is the gross total of invoice {no}?", "How much is invoice {no} for, including VAT?", "Tell me the total amount payable on invoice {no}.", "What does invoice {no} come to in total?"],
 "lookup:net": ["What is the net total of invoice {no}?", "Tell me the net worth total on invoice {no}.", "What is the amount before VAT on invoice {no}?"],
 "lookup:vat": ["What is the total VAT on invoice {no}?", "How much VAT is charged on invoice {no}?", "Tell me the VAT amount of invoice {no}."],
 "lookup:date": ["What is the date of invoice {no}?", "When was invoice {no} issued?", "Tell me the issue date of invoice {no}."],
 "lookup:seller": ["Who is the seller on invoice {no}?", "Which company issued invoice {no}?", "Name the seller of invoice {no}."],
 "lookup:client": ["Who is the client on invoice {no}?", "Who was invoice {no} issued to?", "Name the client of invoice {no}."],
 "lookup:n_items": ["How many line items does invoice {no} have?", "How many items are listed on invoice {no}?", "Tell me the number of items on invoice {no}."],
 "lookup:taxid_gross": ["What is the gross total of the invoice whose seller tax ID is {tid}?", "How much was invoiced by the seller with tax ID {tid}?"],
 "lookup:taxid_date": ["What is the date of the invoice whose seller tax ID is {tid}?", "When did the seller with tax ID {tid} issue its invoice?"],
 "filter:period": ["List all invoices issued in {p}.", "Which invoices were issued during {p}?", "Pull up the invoices from {p}."],
 "filter:threshold_year": ["Which invoices issued in {p} have a gross total above ${t}?", "List the {p} invoices larger than ${t}."],
 "filter:threshold": ["Which invoices have a gross total above ${t}?", "List invoices with a total greater than ${t}."],
 "aggregate:sum": ["What is the total gross amount invoiced in {p}?", "How much was invoiced in total during {p}?", "Sum the gross totals of the invoices issued in {p}."],
 "aggregate:count": ["How many invoices were issued in {p}?", "How many invoices are there for {p}?", "Tell me the number of invoices issued during {p}."],
 "aggregate:avg": ["What is the average gross total of the invoices issued in {p}?", "What was the average invoice amount during {p}?"],
 "aggregate:max": ["What is the largest gross total among the invoices issued in {p}?", "What was the biggest invoice amount during {p}?"],
 "aggregate:min": ["What is the smallest gross total among the invoices issued in {p}?", "What was the lowest invoice amount during {p}?"],
 "aggregate:argmax": ["Which invoice has the highest gross total in {p}?", "Which invoice was the biggest during {p}?"],
 "aggregate:sum_vat": ["How much VAT was charged in total in {p}?", "What is the total VAT across invoices issued during {p}?"],
 "compare:higher_period": ["Which period had the higher total gross amount, {p1} or {p2}?", "Compare {p1} against {p2}: which was invoiced more?"],
}
TEST = {
 "lookup:gross": ["What total amount is printed on invoice {no}?", "Please give me the amount due on invoice {no}."],
 "lookup:net": ["What net amount does invoice {no} show?", "Invoice {no} - net total?"],
 "lookup:vat": ["Which VAT figure appears on invoice {no}?", "What tax total is shown on invoice {no}?"],
 "lookup:date": ["On what date was invoice {no} dated?", "What invoice date does {no} carry?"],
 "lookup:seller": ["Which supplier is named on invoice {no}?", "Who is the sender of invoice {no}?"],
 "lookup:client": ["To whom is invoice {no} addressed?", "Who is billed on invoice {no}?"],
 "lookup:n_items": ["How many separate lines are billed on invoice {no}?", "Count the line items in invoice {no}."],
 "lookup:taxid_gross": ["What does the invoice from seller tax ID {tid} total?", "Give me the amount due for the supplier with tax number {tid}."],
 "lookup:taxid_date": ["What invoice date does the seller with tax number {tid} carry?", "On what date did supplier tax ID {tid} invoice?"],
 "filter:period": ["Show me every invoice dated {p}.", "Give the invoice numbers for {p}."],
 "filter:threshold_year": ["Show {p} invoices whose total exceeds ${t}.", "Which invoices from {p} are worth more than ${t}?"],
 "filter:threshold": ["Show invoices whose total exceeds ${t}.", "Which invoices are worth more than ${t}?"],
 "aggregate:sum": ["Add up the gross totals of all invoices dated {p}.", "What is the combined value of the invoices from {p}?"],
 "aggregate:count": ["What is the number of invoices received for {p}?", "Count the invoices dated {p}."],
 "aggregate:avg": ["What is the mean gross total of the invoices from {p}?", "On average, how much was each invoice in {p}?"],
 "aggregate:max": ["What is the highest gross total among the invoices from {p}?", "Find the maximum invoice total for {p}."],
 "aggregate:min": ["What is the lowest gross total among the invoices from {p}?", "Find the minimum invoice total for {p}."],
 "aggregate:argmax": ["Name the invoice with the largest gross total in {p}.", "Which invoice number has the top total for {p}?"],
 "aggregate:sum_vat": ["Add up the VAT of all invoices dated {p}.", "What VAT total do the invoices from {p} carry?"],
 "compare:higher_period": ["Between {p1} and {p2}, which had the larger invoiced total?", "In which was more invoiced: {p1} or {p2}?"],
}
INTENT = lambda key: key.split(":")[0]


def generate(docs: dict[str, Doc], templates, n_per_key: dict, seed: int, prefix="Q"):
    rng = random.Random(seed); inv = sorted(docs.values(), key=lambda d: d.doc_id)
    by_tax = defaultdict(list)
    for d in inv:
        if d.seller_tax_id: by_tax[d.seller_tax_id.replace(" ", "")].append(d)
    years = sorted({int(d.date[:4]) for d in inv})
    Q = []

    def add(key, text, atype, answer, evidence, **meta):
        Q.append({"qid": f"{prefix}{len(Q):04d}", "type": key, "intent": INTENT(key), "answer_type": atype, "question": text, "answer": answer,
                  "evidence": sorted(evidence), "answerable": answer != "ABSTAIN", **meta})

    def pick_period(minn=1, maxn=10 ** 9, kinds=("month", "quarter", "year"), weights=(4, 3, 2)):
        for _ in range(200):
            kind = rng.choices(kinds, weights[:len(kinds)])[0]; y = rng.choice(years)
            i = None if kind == "year" else (rng.randint(1, 4) if kind == "quarter" else rng.randint(1, 12))
            s, e = span(kind, y, i); sel = [d for d in inv if s <= d.date <= e]
            if minn <= len(sel) <= maxn: return kind, y, i, s, e, sel
        return None

    tm = lambda key: rng.choice(templates[key])
    for key in templates:
        n = n_per_key.get(key, 0); made = tries = 0
        while made < n and tries < n * 60:
            tries += 1
            if key.startswith("lookup:") and "taxid" not in key:
                f = key.split(":")[1]; d = rng.choice(inv)
                ans = {"gross": d.gross_total, "net": d.net_total, "vat": d.vat_total, "date": d.date, "seller": d.seller, "client": d.client, "n_items": len(d.items)}[f]
                if ans in (None, ""): continue
                at = {"gross": "money", "net": "money", "vat": "money", "date": "date", "seller": "text", "client": "text", "n_items": "count"}[f]
                add(key, tm(key).format(no=d.invoice_no), at, d.invoice_no if False else ans, [d.doc_id], field=f, n_evidence=1)
            elif key.startswith("lookup:taxid"):
                d = rng.choice(inv); tid = d.seller_tax_id.replace(" ", "")
                if not tid or len(by_tax[tid]) != 1: continue
                f = key.split("_")[1]; ans = d.gross_total if f == "gross" else d.date
                add(key, tm(key).format(tid=tid), "money" if f == "gross" else "date", ans, [d.doc_id], field=f, n_evidence=1)
            elif key == "filter:period":
                pp = pick_period(1, 14, ("month", "quarter"), (3, 1))
                if not pp: continue
                kind, y, i, s, e, sel = pp
                add(key, tm(key).format(p=surface(rng, kind, y, i)), "idset", [d.invoice_no for d in sel], [d.doc_id for d in sel], n_evidence=len(sel), period=canon(kind, y, i))
            elif key == "filter:threshold_year":
                pp = pick_period(8, 10 ** 9, ("year",), (1,))
                if not pp: continue
                kind, y, i, s, e, sel = pp; tops = sorted(sel, key=lambda d: -d.gross_total); k = rng.randint(2, 10)
                if len(tops) <= k: continue
                t = tops[k - 1].gross_total // 100 - rng.randint(1, 50); ev = [d for d in sel if d.gross_total > t * 100]
                if not 2 <= len(ev) <= 14: continue
                add(key, tm(key).format(p=surface(rng, kind, y), t=f"{t:,}"), "idset", [d.invoice_no for d in ev], [d.doc_id for d in ev], n_evidence=len(ev), period=canon(kind, y), threshold=t * 100)
            elif key == "filter:threshold":
                tops = sorted(inv, key=lambda d: -d.gross_total); k = rng.randint(2, 12); t = tops[k - 1].gross_total // 100 - rng.randint(1, 300)
                ev = [d for d in inv if d.gross_total > t * 100]
                if not 2 <= len(ev) <= 14: continue
                add(key, tm(key).format(t=f"{t:,}"), "idset", [d.invoice_no for d in ev], [d.doc_id for d in ev], n_evidence=len(ev), threshold=t * 100)
            elif key.startswith("aggregate:"):
                op = key.split(":")[1]; pp = pick_period(1)
                if not pp: continue
                kind, y, i, s, e, sel = pp; g = [d.gross_total for d in sel]
                if op == "sum": val, at = sum(g), "money"
                elif op == "count": val, at = len(g), "count"
                elif op == "avg": val, at = round(sum(g) / len(g)), "money"
                elif op == "max": val, at = max(g), "money"
                elif op == "min": val, at = min(g), "money"
                elif op == "argmax":
                    top = sorted(sel, key=lambda d: -d.gross_total)
                    if len(top) > 1 and top[0].gross_total == top[1].gross_total: continue
                    val, at = top[0].invoice_no, "text"
                else:
                    v = [d.vat_total for d in sel]
                    if None in v: continue
                    val, at = sum(v), "money"
                add(key, tm(key).format(p=surface(rng, kind, y, i)), at, val, [d.doc_id for d in sel], n_evidence=len(sel), period=canon(kind, y, i), op=op)
            elif key == "compare:higher_period":
                kind = rng.choice(["year", "quarter", "month"]); y1, y2 = rng.sample(years, 2) if kind == "year" else (rng.choice(years),) * 2
                if kind == "year": i1 = i2 = None
                else:
                    hi = 4 if kind == "quarter" else 12; i1, i2 = rng.sample(range(1, hi + 1), 2)
                if kind != "year" and rng.random() < 0.5: y2 = rng.choice(years)
                a = span(kind, y1, i1); b = span(kind, y2, i2)
                A = [d for d in inv if a[0] <= d.date <= a[1]]; B = [d for d in inv if b[0] <= d.date <= b[1]]
                sa, sb = sum(d.gross_total for d in A), sum(d.gross_total for d in B)
                if not A or not B or sa == sb or canon(kind, y1, i1) == canon(kind, y2, i2): continue
                add(key, tm(key).format(p1=surface(rng, kind, y1, i1), p2=surface(rng, kind, y2, i2)), "text", canon(kind, y1, i1) if sa > sb else canon(kind, y2, i2),
                    [d.doc_id for d in A + B], n_evidence=len(A) + len(B), period=canon(kind, y1, i1), period2=canon(kind, y2, i2))
            made = len([q for q in Q if q["type"] == key])
    for _ in range(n_per_key.get("unanswerable", 0)):
        t = rng.choice(["invoice", "taxid", "period", "period"])
        if t == "invoice":
            no = str(rng.randint(10 ** 7, 10 ** 8 - 1)); key = "lookup:gross"
            if any(d.invoice_no == no for d in inv): continue
            add(key, tm(key).format(no=no), "money", "ABSTAIN", [], unanswerable_kind="missing_invoice", n_evidence=0)
        elif t == "taxid":
            tid = f"{rng.randint(100, 999)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"; key = "lookup:taxid_gross"
            add(key, tm(key).format(tid=tid), "money", "ABSTAIN", [], unanswerable_kind="unknown_tax_id", n_evidence=0)
        else:
            key = rng.choice(["aggregate:sum", "aggregate:count", "filter:period"]); y = rng.choice(NO_DATA_YEARS)
            at = {"aggregate:sum": "money", "aggregate:count": "count", "filter:period": "idset"}[key]
            add(key, tm(key).format(p=str(y)), at, "ABSTAIN", [], unanswerable_kind="empty_period", n_evidence=0)
    rng.shuffle(Q)
    for i, q in enumerate(Q): q["qid"] = f"{prefix}{i:04d}"
    return Q


N_TEST = {"lookup:gross": 30, "lookup:net": 14, "lookup:vat": 14, "lookup:date": 20, "lookup:seller": 14, "lookup:client": 14, "lookup:n_items": 14,
          "lookup:taxid_gross": 12, "lookup:taxid_date": 12, "filter:period": 50, "filter:threshold_year": 30, "filter:threshold": 20,
          "aggregate:sum": 45, "aggregate:count": 30, "aggregate:avg": 25, "aggregate:max": 25, "aggregate:min": 25, "aggregate:argmax": 25,
          "aggregate:sum_vat": 15, "compare:higher_period": 50, "unanswerable": 50}
N_TRAIN = {k: (v if v < 40 else 40) * 3 // 2 for k, v in N_TEST.items()}


def build_test(docs, seed=1234): return generate(docs, TEST, N_TEST, seed, "T")
def build_router_train(docs, seed=777): return generate(docs, TRAIN, N_TRAIN, seed, "R")
