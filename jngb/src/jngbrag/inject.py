"""Controlled error injection into extracted records (RQ1).

Nested design: every invoice gets one uniform draw u (seeded); the invoice is
corrupted at rate r iff u < r, so the 5% set is a subset of the 10% set, etc.
All random choices for an invoice are fixed per (seed, doc, kind) => paired
comparisons across rates and across systems.
"""
from __future__ import annotations
import copy, random
from datetime import date, timedelta

KINDS = ["amount", "vendor_swap", "date_shift", "row_drop", "date_blank", "vendor_blank"]


def _rng(seed, doc, salt):
    return random.Random(f"{seed}|{doc}|{salt}")


def _digit_corrupt(c: int, rng) -> int:
    s = str(abs(c)); pos = rng.randrange(len(s))
    opts = [d for d in "0123456789" if d != s[pos] and not (pos == 0 and len(s) > 1 and d == "0")]
    s = s[:pos] + rng.choice(opts) + s[pos + 1:]
    return (-1 if c < 0 else 1) * int(s)


def inject(records: dict, rate: float, kind: str, seed: int, vendor_pool: list[str]):
    out, info = {}, {}
    for d, rec in records.items():
        r2 = copy.deepcopy(rec)
        u = _rng(seed, d, "u").random()
        if rate > 0 and u < rate:
            k = kind if kind != "mixed" else _rng(seed, d, "k").choice(KINDS)
            rng = _rng(seed, d, "op:" + k)
            applied = None
            if k == "amount":
                targets = [f for f in ("total", "subtotal", "vat") if r2.get(f) not in (None, 0)] + \
                          [f"line{i}" for i, l in enumerate(r2["lines"]) if l.get("amount")]
                if targets:
                    t = rng.choice(targets)
                    if t.startswith("line"):
                        i = int(t[4:]); r2["lines"][i]["amount"] = _digit_corrupt(r2["lines"][i]["amount"], rng)
                    else:
                        r2[t] = _digit_corrupt(r2[t], rng)
                    applied = t
            elif k == "vendor_swap" and r2.get("vendor"):
                others = [v for v in vendor_pool if v != r2["vendor"]]
                r2["vendor"] = rng.choice(others); applied = "vendor"
            elif k == "date_shift" and r2.get("date"):
                y, m, dd = (int(x) for x in r2["date"].split("-"))
                delta = rng.choice([-1, 1]) * rng.randint(3, 40)
                r2["date"] = (date(y, m, dd) + timedelta(days=delta)).isoformat(); applied = "date"
            elif k == "row_drop" and len(r2["lines"]) >= 2:
                del r2["lines"][rng.randrange(len(r2["lines"]))]; applied = "row"
            elif k == "date_blank" and r2.get("date"):
                r2["date"] = None; r2["conf"]["date"] = {"tag": 0.2, "ocr": 0.3}; applied = "date"
            elif k == "vendor_blank" and r2.get("vendor"):
                r2["vendor"] = None; r2["conf"]["vendor"] = {"tag": 0.2, "ocr": 0.3}; applied = "vendor"
            if applied:
                info[d] = {"kind": k, "field": applied}
        out[d] = r2
    return out, info
