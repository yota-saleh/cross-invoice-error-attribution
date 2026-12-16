"""Controlled error injection into extracted receipt records (nested, seeded, paired across rates)."""
from __future__ import annotations
import copy, random
from datetime import date, timedelta

KINDS = ["amount", "date_shift", "date_blank", "seller_swap", "nif_error", "id_blank"]


def _rng(seed, doc, salt): return random.Random(f"{seed}|{doc}|{salt}")


def _digit_corrupt_int(c: int, rng) -> int:
    s = str(abs(c)); pos = rng.randrange(len(s))
    opts = [d for d in "0123456789" if d != s[pos] and not (pos == 0 and len(s) > 1 and d == "0")]
    return (-1 if c < 0 else 1) * int(s[:pos] + rng.choice(opts) + s[pos + 1:])


def inject(records: dict, rate: float, kind: str, seed: int, company_pool: list):
    out, info = {}, {}
    for d, rec in records.items():
        r2 = copy.deepcopy(rec); u = _rng(seed, d, "u").random()
        if rate > 0 and u < rate:
            k = kind if kind != "mixed" else _rng(seed, d, "k").choice(KINDS); rng = _rng(seed, d, "op:" + k); applied = None
            if k == "amount":
                t = [f for f in ("total", "iva") if r2.get(f)]
                if t: c = rng.choice(t); r2[c] = _digit_corrupt_int(r2[c], rng); applied = c
            elif k == "date_shift" and r2.get("date"):
                y, m, dd = (int(x) for x in r2["date"].split("-"))
                r2["date"] = (date(y, m, dd) + timedelta(days=rng.choice([-1, 1]) * rng.randint(20, 400))).isoformat(); applied = "date"
            elif k == "date_blank" and r2.get("date"):
                r2["date"] = None; r2["conf"]["date"] = {"tag": 0.2, "ocr": 0.3}; applied = "date"
            elif k == "seller_swap" and r2.get("company"):
                r2["company"] = rng.choice([c for c in company_pool if c != r2["company"]]); r2["nif_seller"] = None; applied = "seller"
            elif k == "nif_error" and r2.get("nif_seller"):
                s = r2["nif_seller"]; i = rng.randrange(len(s)); r2["nif_seller"] = s[:i] + rng.choice([x for x in "0123456789" if x != s[i]]) + s[i + 1:]; applied = "nif_seller"
            elif k == "id_blank" and r2.get("invoice_number"):
                r2["invoice_number"] = None; r2["conf"]["invoice_number"] = {"tag": 0.2, "ocr": 0.3}; applied = "invoice_number"
            if applied: info[d] = {"kind": k, "field": applied}
        out[d] = r2
    return out, info
