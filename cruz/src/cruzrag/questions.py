"""Cross-invoice QA benchmark for Cruz & Castelli receipts.  Gold comes from the annotations.  Sellers repeat (105 of 260
have >= 2 receipts), so questions use sellers, periods, amounts and quoted invoice numbers.  Router-training phrasings
differ from test phrasings.  Money in cents; set answers are alphanumeric-normalised invoice numbers."""
from __future__ import annotations
import calendar, random
from collections import defaultdict
from .data import Doc, doc_to_record
from .labels import alnum
from .store import Collection

MONTHS = {i: calendar.month_name[i] for i in range(1, 13)}
QWORD = {1: "first", 2: "second", 3: "third", 4: "fourth"}
FAKE_SELLERS = ["Globex Supermercados", "Soylent Restauracao Lda", "Hooli Combustiveis SA", "Pied Piper Informatica", "Gringotts Seguros SA"]
NO_DATA_YEARS = [2016, 2022]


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
 "lookup:total": ['What is the total of the receipt "{no}"?', 'How much was the document "{no}" for?', 'Tell me the amount paid on "{no}".'],
 "lookup:date": ['What is the date of the receipt "{no}"?', 'When was the document "{no}" issued?'],
 "lookup:seller": ['Which company issued the receipt "{no}"?', 'Who is the seller on the document "{no}"?'],
 "lookup:iva": ['How much VAT is on the receipt "{no}"?', 'What is the VAT amount of the document "{no}"?'],
 "lookup:total_sd": ["What was the total of the receipt from {s} dated {d}?", "How much did {s} charge on {d}?"],
 "filter:seller_period": ["List the receipts issued by {s} in {p}.", "Which receipts did {s} issue during {p}?", "Pull up the documents from {s} in {p}."],
 "filter:threshold": ["Which receipts have a total above €{t}?", "List the documents with a total greater than €{t}."],
 "filter:threshold_period": ["Which receipts from {p} are above €{t}?", "List the {p} documents larger than €{t}."],
 "aggregate:sum": ["How much was spent at {s} in {p}?", "What is the total amount of {s}'s receipts in {p}?", "Sum the receipts from {s} for {p}."],
 "aggregate:count": ["How many receipts did {s} issue in {p}?", "Tell me the number of documents from {s} in {p}."],
 "aggregate:avg": ["What is the average receipt amount at {s} in {p}?", "What was the typical total of {s} in {p}?"],
 "aggregate:max": ["What is the largest receipt from {s} in {p}?", "What was the biggest amount at {s} during {p}?"],
 "aggregate:min": ["What is the smallest receipt from {s} in {p}?", "What was the lowest amount at {s} during {p}?"],
 "aggregate:sum_iva": ["How much VAT was charged by {s} in {p}?", "What is the total VAT on {s}'s receipts in {p}?"],
 "aggregate:sum_period": ["How much was spent in total in {p}?", "What is the total amount of all receipts in {p}?"],
 "aggregate:count_period": ["How many receipts were issued in {p}?", "Tell me the number of documents in {p}."],
 "aggregate:argmax_seller": ["Which seller received the most money in {p}?", "Which company had the highest total spending in {p}?"],
 "compare:higher": ["Where was more spent in {p}, {s1} or {s2}?", "Compare {s1} against {s2} for {p}: which has the higher total?"],
}
TEST = {
 "lookup:total": ['What total amount is printed on the receipt "{no}"?', 'Please give me the sum on the document "{no}".'],
 "lookup:date": ['On what date was the receipt "{no}" dated?', 'What date does the document "{no}" carry?'],
 "lookup:seller": ['Which merchant is named on the receipt "{no}"?', 'Who is the issuer of the document "{no}"?'],
 "lookup:iva": ['Which VAT figure appears on the receipt "{no}"?', 'What tax amount is shown on the document "{no}"?'],
 "lookup:total_sd": ["What does the receipt from {s} dated {d} total?", "How much is the {s} receipt of {d} for?"],
 "filter:seller_period": ["Show me every receipt from {s} dated {p}.", "Give the receipt numbers for {s} in {p}."],
 "filter:threshold": ["Show receipts whose total exceeds €{t}.", "Which documents are worth more than €{t}?"],
 "filter:threshold_period": ["Show the {p} receipts whose total exceeds €{t}.", "Which documents from {p} are worth more than €{t}?"],
 "aggregate:sum": ["Add up all receipts from {s} dated {p}.", "What is the combined value of the {s} receipts in {p}?"],
 "aggregate:count": ["What is the number of receipts received from {s} during {p}?", "Count the {s} receipts in {p}."],
 "aggregate:avg": ["What is the mean total of the {s} receipts in {p}?", "On average, how much was each {s} receipt in {p}?"],
 "aggregate:max": ["What is the highest total among the {s} receipts in {p}?", "Find the maximum receipt for {s} in {p}."],
 "aggregate:min": ["What is the lowest total among the {s} receipts in {p}?", "Find the minimum receipt for {s} in {p}."],
 "aggregate:sum_iva": ["Add up the VAT of the {s} receipts dated {p}.", "What VAT total do the {s} receipts from {p} carry?"],
 "aggregate:sum_period": ["Add up all receipts dated {p}.", "What is the combined value of the receipts from {p}?"],
 "aggregate:count_period": ["What is the number of receipts received in {p}?", "Count the receipts dated {p}."],
 "aggregate:argmax_seller": ["Name the merchant with the largest spending in {p}.", "Which supplier took in the top total in {p}?"],
 "compare:higher": ["Between {s1} and {s2}, which got the larger total in {p}?", "In {p}, was more spent at {s1} or {s2}?"],
}
INTENT = lambda key: key.split(":")[0]


def generate(docs: dict, templates, n_per_key: dict, seed: int, prefix="Q"):
    rng = random.Random(seed); col = Collection({d: doc_to_record(x) for d, x in docs.items()}, "gold")
    inv = sorted(docs.values(), key=lambda d: d.doc_id); sid = col.sid
    disp = lambda s: (col.display.get(s) or "").title()
    inv_count = defaultdict(int)
    for d in inv: inv_count[alnum(d.invoice_number)] += 1
    uniq_inv = lambda d: bool(alnum(d.invoice_number)) and len(alnum(d.invoice_number)) >= 6 and inv_count[alnum(d.invoice_number)] == 1
    by_seller = defaultdict(list)
    for d in inv: by_seller[sid[d.doc_id]].append(d)
    named = [s for s, ds in by_seller.items() if col.display.get(s) and len(ds) >= 2 and len(col.display[s]) >= 5]
    sd_count = defaultdict(int)
    for d in inv: sd_count[(sid[d.doc_id], d.date)] += 1
    Q = []

    def add(key, text, atype, answer, evidence, **meta):
        Q.append({"qid": f"{prefix}{len(Q):04d}", "type": key, "intent": INTENT(key), "answer_type": atype, "question": text, "answer": answer,
                  "evidence": sorted(evidence), "answerable": answer != "ABSTAIN", **meta})

    def pick_period(minn=1, maxn=10 ** 9, kinds=("month", "quarter", "year"), weights=(4, 3, 2), pool=None):
        pool = inv if pool is None else pool
        for _ in range(300):
            kind = rng.choices(kinds, weights[:len(kinds)])[0]; y = rng.choice([2017, 2018, 2019] if kind == "year" else [2018, 2019])
            i = None if kind == "year" else (rng.randint(1, 4) if kind == "quarter" else rng.randint(1, 12))
            s, e = span(kind, y, i); sel = [d for d in pool if s <= d.date <= e]
            if minn <= len(sel) <= maxn: return kind, y, i, s, e, sel
        return None

    def dtext(d): y, m, dd = d.date.split("-"); return f"{int(dd)} {MONTHS[int(m)]} {y}"
    tm = lambda key: rng.choice(templates[key])
    for key in templates:
        n = n_per_key.get(key, 0); tries = 0
        while len([q for q in Q if q["type"] == key]) < n and tries < n * 80:
            tries += 1
            if key in ("lookup:total", "lookup:date", "lookup:seller", "lookup:iva"):
                d = rng.choice(inv)
                if not uniq_inv(d): continue
                f = key.split(":")[1]; ans = {"total": d.total, "date": d.date, "seller": col.display.get(sid[d.doc_id]), "iva": d.iva}[f]
                if ans in (None, ""): continue
                add(key, tm(key).format(no=d.invoice_number), {"total": "money", "date": "date", "seller": "seller", "iva": "money"}[f], ans, [d.doc_id], n_evidence=1)
            elif key == "lookup:total_sd":
                d = rng.choice(inv); s = sid[d.doc_id]
                if s not in named or sd_count[(s, d.date)] != 1: continue
                add(key, tm(key).format(s=disp(s), d=dtext(d)), "money", d.total, [d.doc_id], n_evidence=1)
            elif key == "filter:seller_period":
                s = rng.choice(named); pp = pick_period(2, 14, pool=by_seller[s]) if rng.random() < 0.7 else None
                sel = by_seller[s] if pp is None else pp[5]
                if pp is None and not 2 <= len(sel) <= 14: continue
                if not all(uniq_inv(d) for d in sel): continue
                ptxt = "2017-2019" if pp is None else surface(rng, pp[0], pp[1], pp[2])
                if pp is None: continue
                add(key, tm(key).format(s=disp(s), p=ptxt), "idset", sorted(alnum(d.invoice_number) for d in sel), [d.doc_id for d in sel], n_evidence=len(sel), seller=s, period=canon(*pp[:3]))
            elif key in ("filter:threshold", "filter:threshold_period"):
                pp = pick_period(10, 10 ** 9, ("month", "quarter", "year")) if key.endswith("period") else None
                pool = inv if pp is None else pp[5]; tops = sorted(pool, key=lambda d: -d.total); k = rng.randint(2, 12)
                if len(tops) <= k: continue
                t = tops[k - 1].total // 100 - rng.randint(0, 3); ev = [d for d in pool if d.total > t * 100]
                if t < 1 or not 2 <= len(ev) <= 14 or not all(uniq_inv(d) for d in ev): continue
                meta = dict(threshold=t * 100) | ({} if pp is None else dict(period=canon(*pp[:3])))
                add(key, tm(key).format(t=t, **({} if pp is None else dict(p=surface(rng, *pp[:3])))), "idset", sorted(alnum(d.invoice_number) for d in ev), [d.doc_id for d in ev], n_evidence=len(ev), **meta)
            elif key.startswith("aggregate:"):
                op = key.split(":")[1]
                if op in ("sum_period", "count_period", "argmax_seller"):
                    pp = pick_period(3); 
                    if not pp: continue
                    sel = pp[5]; tt = [d.total for d in sel]
                    if op == "sum_period": val, at = sum(tt), "money"
                    elif op == "count_period": val, at = len(tt), "count"
                    else:
                        sums = defaultdict(int)
                        for d in sel: sums[sid[d.doc_id]] += d.total
                        top = sorted(sums.items(), key=lambda t: -t[1])
                        if len(top) > 1 and top[0][1] == top[1][1] or not col.display.get(top[0][0]): continue
                        val, at = col.display[top[0][0]], "seller"
                    add(key, tm(key).format(p=surface(rng, *pp[:3])), at, val, [d.doc_id for d in sel], n_evidence=len(sel), period=canon(*pp[:3]), op=op)
                    continue
                s = rng.choice(named); pp = pick_period(1, 10 ** 9, pool=by_seller[s])
                if not pp: continue
                sel = pp[5]; tt = [d.total for d in sel]
                if op == "sum": val, at = sum(tt), "money"
                elif op == "count": val, at = len(tt), "count"
                elif op == "avg": val, at = round(sum(tt) / len(tt)), "money"
                elif op == "max": val, at = max(tt), "money"
                elif op == "min": val, at = min(tt), "money"
                else:
                    iv = [d.iva for d in sel]
                    if None in iv: continue
                    val, at = sum(iv), "money"
                add(key, tm(key).format(s=disp(s), p=surface(rng, *pp[:3])), at, val, [d.doc_id for d in sel], n_evidence=len(sel), seller=s, period=canon(*pp[:3]), op=op)
            elif key == "compare:higher":
                s1, s2 = rng.sample(named, 2); pp = pick_period(1, 10 ** 9, ("quarter", "year"), (1, 2))
                if not pp: continue
                A = [d for d in by_seller[s1] if pp[3] <= d.date <= pp[4]]; B = [d for d in by_seller[s2] if pp[3] <= d.date <= pp[4]]
                sa, sb = sum(d.total for d in A), sum(d.total for d in B)
                if not A or not B or sa == sb: continue
                add(key, tm(key).format(s1=disp(s1), s2=disp(s2), p=surface(rng, *pp[:3])), "seller", col.display[s1] if sa > sb else col.display[s2], [d.doc_id for d in A + B],
                    n_evidence=len(A) + len(B), seller=s1, seller2=s2, period=canon(*pp[:3]))
    for _ in range(n_per_key.get("unanswerable", 0)):
        t = rng.choice(["invoice", "seller", "period", "period"])
        if t == "invoice":
            key = "lookup:total"; add(key, tm(key).format(no=f"FS {rng.randint(10**9, 10**10)}/{rng.randint(10**6, 10**7)}"), "money", "ABSTAIN", [], unanswerable_kind="missing_invoice", n_evidence=0)
        elif t == "seller":
            key = rng.choice(["aggregate:sum", "aggregate:count", "filter:seller_period"]); at = {"aggregate:sum": "money", "aggregate:count": "count", "filter:seller_period": "idset"}[key]
            add(key, tm(key).format(s=rng.choice(FAKE_SELLERS), p="2019"), at, "ABSTAIN", [], unanswerable_kind="unknown_seller", n_evidence=0)
        else:
            key = rng.choice(["aggregate:sum_period", "aggregate:count_period"]); y = rng.choice(NO_DATA_YEARS)
            add(key, tm(key).format(p=str(y)), "money" if key.endswith("sum_period") else "count", "ABSTAIN", [], unanswerable_kind="empty_period", n_evidence=0)
    rng.shuffle(Q)
    for i, q in enumerate(Q): q["qid"] = f"{prefix}{i:04d}"
    return Q


N_TEST = {"lookup:total": 30, "lookup:date": 20, "lookup:seller": 20, "lookup:iva": 15, "lookup:total_sd": 40, "filter:seller_period": 45, "filter:threshold": 25, "filter:threshold_period": 20,
          "aggregate:sum": 35, "aggregate:count": 25, "aggregate:avg": 20, "aggregate:max": 20, "aggregate:min": 20, "aggregate:sum_iva": 15, "aggregate:sum_period": 20,
          "aggregate:count_period": 15, "aggregate:argmax_seller": 20, "compare:higher": 45, "unanswerable": 50}
N_TRAIN = {k: (v if v < 40 else 40) * 3 // 2 for k, v in N_TEST.items()}


def build_test(docs, seed=1234): return generate(docs, TEST, N_TEST, seed, "T")
def build_router_train(docs, seed=777): return generate(docs, TRAIN, N_TRAIN, seed, "R")
