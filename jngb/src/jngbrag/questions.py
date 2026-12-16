"""Cross-invoice QA benchmark generated from printed gold.

Every question carries: intent, answer type, gold answer, gold evidence IDs
(the invoices that must be used to establish the answer), and metadata used for
stratification.  Router-training questions use different phrasing templates from
the test questions.
"""
from __future__ import annotations
import random
from collections import defaultdict
from .data import PrintedInvoice
from .textutil import norm_text

MONTHS = {"2026-01": "January", "2026-02": "February", "2026-03": "March", "2026-04": "April", "2026-05": "May"}
FAKE_VENDORS = ["Globex Corporation", "Soylent Industries Ltd", "Hooli Europe GmbH", "Pied Piper S.A.", "Oscorp Holdings AG", "Gringotts Banking Ltd"]

# ----- phrasing pools --------------------------------------------------------------------------
PER = {  # period surface forms
    "month": ["{M} 2026"],
    "q1": ["Q1 2026", "the first quarter of 2026"],
}
TRAIN = {
    "lookup:total": ["What is the total on invoice {id}?", "How much is invoice {id} for in total?", "Tell me the total amount of {id}.", "What does invoice {id} come to?", "I need the final amount for {id}.", "Could you tell me what {id} totals?"],
    "lookup:subtotal": ["What is the subtotal on invoice {id}?", "Tell me the subtotal of {id}.", "What is the amount before VAT on {id}?", "Show the subtotal figure for invoice {id}."],
    "lookup:vendor": ["Who issued invoice {id}?", "Which vendor sent invoice {id}?", "Name the company that billed us on invoice {id}.", "Invoice {id} comes from which company?"],
    "lookup:recipient": ["Who was invoice {id} billed to?", "Which customer received invoice {id}?", "Name the client on invoice {id}.", "Invoice {id} was sent to which company?"],
    "lookup:date": ["What is the date of invoice {id}?", "When was invoice {id} issued?", "Tell me the issue date for {id}.", "Which day is printed on invoice {id}?"],
    "lookup:n_lines": ["How many line items does invoice {id} have?", "How many items are listed on {id}?", "What is the number of rows in invoice {id}?", "Tell me how many positions {id} contains."],
    "lookup:vat": ["What is the VAT amount on invoice {id}?", "How much VAT is shown on {id}?", "Show the VAT line for invoice {id}.", "What did they charge in VAT on {id}?"],
    "lookup:desc_total": ["What is the total of the invoice that {v} issued on {d}?", "How much was the invoice from {v} on {d}?"],
    "filter:vendor_period": ["List all invoices issued by {v} in {p}.", "Which invoices did {v} send in {p}?", "Pull up the invoices {v} issued during {p}.", "I want to see all of {v}'s invoices for {p}."],
    "filter:threshold": ["Which invoices have a total above EUR {t}?", "List invoices with a printed total greater than {t} EUR.", "Find invoices larger than EUR {t}.", "Which invoices are over {t} EUR?"],
    "filter:recipient_period": ["Which invoices were billed to {r} in {p}?", "List the invoices for customer {r} in {p}.", "Pull up the invoices sent to {r} during {p}.", "What invoices did {r} receive in {p}?"],
    "aggregate:sum": ["What is the total amount billed by {v} in {p}?", "How much did {v} invoice in total during {p}?", "Sum the invoice totals for {v} during {p}.", "What is the overall invoiced value of {v} for {p}?"],
    "aggregate:count": ["How many invoices did {v} issue in {p}?", "How many invoices were sent by {v} in {p}?", "Tell me the number of invoices {v} sent during {p}.", "What count of invoices does {v} have for {p}?"],
    "aggregate:avg": ["What is the average invoice total for {v} in {p}?", "What was the average amount of {v}'s invoices in {p}?", "Compute the mean invoice value of {v} for {p}.", "What does a typical {v} invoice come to in {p}?"],
    "aggregate:max": ["What is the largest invoice total from {v} in {p}?", "What is the biggest invoice {v} issued in {p}?", "What was the top invoice amount for {v} during {p}?", "Which is the maximum total {v} billed in {p}?"],
    "aggregate:min": ["What is the smallest invoice total from {v} in {p}?", "What is the lowest invoice {v} issued in {p}?", "What was the minimum invoice amount for {v} during {p}?", "Which is the least total {v} billed in {p}?"],
    "compare:higher": ["Which vendor billed more in {p}, {v1} or {v2}?", "Who invoiced more during {p}: {v1} or {v2}?", "Compare {v1} against {v2} for {p}: who has the higher total?", "Who had the bigger invoiced amount in {p}, {v1} or {v2}?"],
    "validate:single": ["Does invoice {id} add up correctly?", "Are the printed amounts on {id} consistent?", "Check whether the numbers on {id} are right.", "Can I trust the amounts on invoice {id}?"],
    "validate:count": ["How many of {v}'s invoices have amounts that do not add up?", "How many invoices from {v} are inconsistent?", "Tell me how many of the invoices from {v} contain calculation errors.", "What is the number of {v} invoices with wrong arithmetic?"],
}
TEST = {
    "lookup:total": ["What total amount is printed on invoice {id}?", "Please give me the amount due on {id}.", "{id}: what is the grand total?"],
    "lookup:subtotal": ["What subtotal does invoice {id} show?", "{id} - net subtotal?"],
    "lookup:vendor": ["Which supplier is named on invoice {id}?", "Who is the sender of {id}?"],
    "lookup:recipient": ["To whom is invoice {id} addressed?", "Who is the bill-to party on {id}?"],
    "lookup:date": ["On what date was invoice {id} dated?", "What invoice date does {id} carry?"],
    "lookup:n_lines": ["How many separate lines are billed on invoice {id}?", "Count the line items in {id}."],
    "lookup:vat": ["Which VAT figure appears on invoice {id}?", "What tax amount is shown on {id}?"],
    "lookup:desc_total": ["What does the invoice from {v} dated {d} total?", "How much is the {v} invoice of {d} for?"],
    "filter:vendor_period": ["Show me every invoice from {v} dated {p}.", "Give the invoice numbers for {v} in {p}."],
    "filter:threshold": ["Show invoices whose total exceeds EUR {t}.", "Which invoices are worth more than {t} euros?"],
    "filter:recipient_period": ["List the invoices addressed to {r} dated {p}.", "Show every invoice for {r} in {p}."],
    "aggregate:sum": ["Add up the printed totals of all invoices from {v} dated {p}.", "What is the combined value of {v}'s invoices in {p}?"],
    "aggregate:count": ["What is the number of invoices received from {v} during {p}?", "Count the invoices from {v} in {p}."],
    "aggregate:avg": ["What is the mean printed total of {v}'s invoices in {p}?", "On average, how much was each {v} invoice in {p}?"],
    "aggregate:max": ["What is the highest printed total among {v}'s invoices in {p}?", "Find the maximum invoice total for {v} in {p}."],
    "aggregate:min": ["What is the lowest printed total among {v}'s invoices in {p}?", "Find the minimum invoice total for {v} in {p}."],
    "compare:higher": ["Between {v1} and {v2}, who invoiced the larger total in {p}?", "In {p}, did {v1} or {v2} bill the higher amount?"],
    "validate:single": ["Do the figures printed on {id} reconcile?", "Is the arithmetic on invoice {id} correct?"],
    "validate:count": ["Count the invoices from {v} whose printed figures are inconsistent.", "For {v}, how many invoices contain amounts that fail to add up?"],
}
INTENT = lambda key: key.split(":")[0]


def money_str(c): return f"{c // 100:,}"


def _period(rng, kind):
    if kind == "q1":
        return rng.choice(PER["q1"]), "2026-01-01", "2026-03-31"
    m = kind
    y, mo = m.split("-")
    import calendar
    last = calendar.monthrange(int(y), int(mo))[1]
    return PER["month"][0].format(M=MONTHS[m]), f"{m}-01", f"{m}-{last:02d}"


def generate(printed: dict[str, PrintedInvoice], templates, n_per_key: dict, seed: int, id_prefix="Q"):
    rng = random.Random(seed)
    inv = sorted(printed.values(), key=lambda p: p.doc_id)
    ids = [p.doc_id for p in inv]
    vendors = sorted({p.vendor for p in inv}); recips = sorted({p.recipient for p in inv})
    by_v = defaultdict(list)
    for p in inv: by_v[p.vendor].append(p)
    months = ["2026-01", "2026-02", "2026-03", "2026-04"]

    def in_period(p, s, e): return s <= p.date <= e
    Q = []

    def add(key, text, intent, atype, answer, evidence, **meta):
        Q.append({"qid": f"{id_prefix}{len(Q):04d}", "type": key, "intent": intent, "answer_type": atype,
                  "question": text, "answer": answer, "evidence": sorted(evidence), "answerable": answer != "ABSTAIN", **meta})

    def tmpl(key): return rng.choice(templates[key])

    for key in templates:
        n = n_per_key.get(key, 0); intent = INTENT(key); tries = 0; made = 0
        while made < n and tries < n * 50:
            tries += 1
            if key.startswith("lookup:") and key != "lookup:desc_total":
                f = key.split(":")[1]; p = rng.choice(inv)
                ans = {"total": p.total, "subtotal": p.subtotal, "vendor": p.vendor, "recipient": p.recipient,
                       "date": p.date, "n_lines": len(p.lines), "vat": p.vat}[f]
                if ans is None: continue
                at = {"total": "money", "subtotal": "money", "vat": "money", "vendor": "text", "recipient": "text", "date": "date", "n_lines": "count"}[f]
                add(key, tmpl(key).format(id=p.doc_id), intent, at, ans, [p.doc_id], field=f, n_evidence=1)
            elif key == "lookup:desc_total":
                p = rng.choice(inv)
                same = [q for q in by_v[p.vendor] if q.date == p.date]
                if len(same) != 1: continue
                d = p.date; dtxt = f"{int(d[8:])} {MONTHS.get(d[:7])} 2026"
                add(key, tmpl(key).format(v=p.vendor, d=dtxt), intent, "money", p.total, [p.doc_id], field="total", n_evidence=1)
            elif key == "filter:vendor_period":
                v = rng.choice(vendors); kind = rng.choice(months + ["q1"]); ptxt, s, e = _period(rng, kind)
                ev = [p.doc_id for p in by_v[v] if in_period(p, s, e)]
                if not 1 <= len(ev) <= 14: continue
                add(key, tmpl(key).format(v=v, p=ptxt), intent, "idset", ev, ev, n_evidence=len(ev), vendor=v, period=kind)
            elif key == "filter:threshold":
                tot = sorted([p.total for p in inv], reverse=True); k = rng.randint(2, 12)
                t = (tot[k - 1] // 100) - rng.randint(1, 400)   # threshold in whole euros
                ev = [p.doc_id for p in inv if p.total > t * 100]
                if not 2 <= len(ev) <= 14: continue
                add(key, tmpl(key).format(t=f"{t:,}"), intent, "idset", ev, ev, n_evidence=len(ev), threshold=t * 100)
            elif key == "filter:recipient_period":
                r = rng.choice(recips); kind = rng.choice(months + ["q1"]); ptxt, s, e = _period(rng, kind)
                ev = [p.doc_id for p in inv if p.recipient == r and in_period(p, s, e)]
                if not 1 <= len(ev) <= 14: continue
                add(key, tmpl(key).format(r=r, p=ptxt), intent, "idset", ev, ev, n_evidence=len(ev), recipient=r, period=kind)
            elif key.startswith("aggregate:"):
                op = key.split(":")[1]; v = rng.choice(vendors); kind = rng.choice(months + ["q1", "q1"]); ptxt, s, e = _period(rng, kind)
                sel = [p for p in by_v[v] if in_period(p, s, e)]
                if not sel: continue
                tt = [p.total for p in sel]
                val = {"sum": sum(tt), "count": len(tt), "avg": round(sum(tt) / len(tt)), "max": max(tt), "min": min(tt)}[op]
                add(key, tmpl(key).format(v=v, p=ptxt), intent, "count" if op == "count" else "money", val, [p.doc_id for p in sel],
                    n_evidence=len(sel), vendor=v, period=kind, op=op)
            elif key == "compare:higher":
                v1, v2 = rng.sample(vendors, 2); kind = rng.choice(["q1", "q1", "2026-02", "2026-03"]); ptxt, s, e = _period(rng, kind)
                a = [p for p in by_v[v1] if in_period(p, s, e)]; b = [p for p in by_v[v2] if in_period(p, s, e)]
                sa, sb = sum(p.total for p in a), sum(p.total for p in b)
                if not a or not b or sa == sb: continue
                add(key, tmpl(key).format(v1=v1, v2=v2, p=ptxt), intent, "text", v1 if sa > sb else v2, [p.doc_id for p in a + b],
                    n_evidence=len(a) + len(b), vendor=v1, vendor2=v2, period=kind)
            elif key == "validate:single":
                p = rng.choice(inv)
                add(key, tmpl(key).format(id=p.doc_id), intent, "yesno", "yes" if p.meta["consistency"] == "correct" else "no", [p.doc_id], n_evidence=1)
            elif key == "validate:count":
                v = rng.choice(vendors); sel = by_v[v]
                add(key, tmpl(key).format(v=v), intent, "count", sum(p.meta["consistency"] != "correct" for p in sel), [p.doc_id for p in sel], n_evidence=len(sel), vendor=v)
            made = len([q for q in Q if q["type"] == key])

    # ---------------- unanswerable (gold = ABSTAIN) ----------------
    base_u = ["lookup:total", "aggregate:sum", "aggregate:sum", "filter:vendor_period", "aggregate:count"]
    for _ in range(n_per_key.get("unanswerable", 0)):
        t = rng.choice(["id", "vendor", "period"])
        if t == "id":
            fake = f"INV-2026-{rng.randint(201, 260):04d}"; key = "lookup:total"
            add(key, tmpl(key).format(id=fake), "lookup", "money", "ABSTAIN", [], unanswerable_kind="missing_invoice", n_evidence=0)
        elif t == "vendor":
            key = rng.choice(["aggregate:sum", "aggregate:count", "filter:vendor_period"]); ptxt, s, e = _period(rng, "q1")
            fv = rng.choice(FAKE_VENDORS)
            at = {"aggregate:sum": "money", "aggregate:count": "count", "filter:vendor_period": "idset"}[key]
            add(key, tmpl(key).format(v=fv, p=ptxt), INTENT(key), at, "ABSTAIN", [], unanswerable_kind="unknown_vendor", n_evidence=0)
        else:
            key = rng.choice(["aggregate:sum", "aggregate:count"]); v = rng.choice(vendors)
            ptxt = "May 2026"
            add(key, tmpl(key).format(v=v, p=ptxt), INTENT(key), "count" if key.endswith("count") else "money", "ABSTAIN", [], unanswerable_kind="empty_period", n_evidence=0)
    rng.shuffle(Q)
    for i, q in enumerate(Q): q["qid"] = f"{id_prefix}{i:04d}"
    return Q


N_TEST = {"lookup:total": 34, "lookup:subtotal": 14, "lookup:vendor": 14, "lookup:recipient": 12, "lookup:date": 12, "lookup:n_lines": 10,
          "lookup:vat": 12, "lookup:desc_total": 30, "filter:vendor_period": 50, "filter:threshold": 24, "filter:recipient_period": 26,
          "aggregate:sum": 60, "aggregate:count": 30, "aggregate:avg": 20, "aggregate:max": 20, "aggregate:min": 20,
          "compare:higher": 50, "validate:single": 40, "validate:count": 24, "unanswerable": 60}
N_TRAIN = {k: (v if v < 40 else 40) * 3 // 2 for k, v in N_TEST.items()}


def build_test(printed, seed=1234): return generate(printed, TEST, N_TEST, seed, "T")
def build_router_train(printed, seed=777): return generate(printed, TRAIN, N_TRAIN, seed, "R")
