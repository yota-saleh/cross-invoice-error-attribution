"""Controlled error injection into extracted records (nested, seeded, paired across rates)."""
from __future__ import annotations
import copy, random
from datetime import date, timedelta

KINDS = ["amount", "date_shift", "date_blank", "row_drop", "seller_swap", "id_blank"]


def _rng(seed, doc, salt): return random.Random(f"{seed}|{doc}|{salt}")


def _digit_corrupt(c: int, rng) -> int:
    s = str(abs(c)); pos = rng.randrange(len(s))
    opts = [d for d in "0123456789" if d != s[pos] and not (pos == 0 and len(s) > 1 and d == "0")]
    s = s[:pos] + rng.choice(opts) + s[pos + 1:]
    return (-1 if c < 0 else 1) * int(s)


def inject(records: dict, rate: float, kind: str, seed: int, seller_pool: list):
    out, info = {}, {}
    for d, rec in records.items():
        r2 = copy.deepcopy(rec); u = _rng(seed, d, "u").random()
        if rate > 0 and u < rate:
            k = kind if kind != "mixed" else _rng(seed, d, "k").choice(KINDS); rng = _rng(seed, d, "op:" + k); applied = None
            if k == "amount":
                t = [f for f in ("gross_total", "net_total", "vat_total") if r2.get(f)] + [f"item{i}" for i, it in enumerate(r2["items"]) if it.get("net_worth")]
                if t:
                    c = rng.choice(t)
                    if c.startswith("item"): i = int(c[4:]); r2["items"][i]["net_worth"] = _digit_corrupt(r2["items"][i]["net_worth"], rng)
                    else: r2[c] = _digit_corrupt(r2[c], rng)
                    applied = c
            elif k == "date_shift" and r2.get("date"):
                y, m, dd = (int(x) for x in r2["date"].split("-"))
                r2["date"] = (date(y, m, dd) + timedelta(days=rng.choice([-1, 1]) * rng.randint(20, 400))).isoformat(); applied = "date"
            elif k == "date_blank" and r2.get("date"):
                r2["date"] = None; r2["conf"]["date"] = {"tag": 0.2, "ocr": 0.3}; applied = "date"
            elif k == "row_drop" and len(r2["items"]) >= 2:
                del r2["items"][rng.randrange(len(r2["items"]))]; applied = "row"
            elif k == "seller_swap" and r2.get("seller"):
                r2["seller"] = rng.choice([s for s in seller_pool if s != r2["seller"]]); applied = "seller"
            elif k == "id_blank" and r2.get("invoice_no"):
                r2["invoice_no"] = None; r2["conf"]["invoice_no"] = {"tag": 0.2, "ocr": 0.3}; applied = "invoice_no"
            if applied: info[d] = {"kind": k, "field": applied}
        out[d] = r2
    return out, info
