"""Load JNGB ground truth and derive *printed gold*.

The dataset's JSON holds canonical values plus ``rendered_*`` values.  For
evaluating *reading* we need what is actually printed on the page, which also
depends on the VAT variant (gross prices for ``explicit_included``), whether a
VAT / discount line is printed at all, and whether unit prices are printed
(paragraph layout with quantity 1 prints only the line amount).
All money is held as integer cents.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from typing import Optional

import pandas as pd

from .config import RAW


def cents(x) -> int:
    return int((Decimal(str(x)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def fmt_number(c: int, number_format: str) -> str:
    """Format integer cents the way the generator prints amounts."""
    neg = c < 0
    c = abs(c)
    s = f"{c // 100}.{c % 100:02d}"
    ip, dp = s.split(".")
    thou, dec = {"english": (",", "."), "german": (".", ","), "swiss": ("'", ".")}[number_format]
    rev = ip[::-1]
    ip = thou.join(rev[i:i + 3] for i in range(0, len(rev), 3))[::-1]
    return ("-" if neg else "") + ip + dec + dp


@dataclass
class PrintedLine:
    description: str
    qty: int
    unit: Optional[int]      # cents, None when not printed
    amount: int              # cents


@dataclass
class PrintedInvoice:
    doc_id: str
    vendor: str
    recipient: str
    date: str                       # ISO
    subtotal: int                   # printed subtotal (gross if VAT included)
    vat: Optional[int]              # printed VAT total, None if no VAT line printed
    discount: Optional[int]         # printed discount (positive cents), None if not printed
    total: int                      # printed total
    lines: list = field(default_factory=list)
    # variant labels (gold metadata, NEVER given to the extractor)
    meta: dict = field(default_factory=dict)


def load_ground_truth() -> dict:
    out = {}
    for p in sorted((RAW / "output" / "ground_truth").glob("*.json")):
        g = json.loads(p.read_text())
        out[g["invoice_id"]] = g
    return out


def to_printed(g: dict) -> PrintedInvoice:
    v = g["variants"]
    incl = v["vat_variant"] == "explicit_included"
    rate_none = v["edge_case"] == "reverse_charge"
    vat_c = cents(g["vat_amount"])
    sub_printed = cents(g["rendered_subtotal"]) + (vat_c if incl else 0)
    vat_printed = None if (incl or rate_none) else vat_c
    disc_printed = None
    if g.get("discount") and v["discount_variant"] != "trade_terms":
        disc_printed = cents(g["discount_amount"])
    lines = []
    para = v["layout"] == "paragraph"
    for li in g["line_items"]:
        q = int(li["quantity"])
        unit_c = cents(li["unit_price"])
        if incl:
            rate = Decimal(li["vat_rate"])
            unit_c = cents((Decimal(li["unit_price"]) * (1 + rate)).quantize(Decimal("0.01"), ROUND_HALF_UP))
        amt_c = unit_c * q
        unit_printed = None if (para and q == 1) else unit_c
        lines.append(PrintedLine(li["description"], q, unit_printed, amt_c))
    y, m, d = (int(x) for x in g["date"].split("-"))
    return PrintedInvoice(
        doc_id=g["invoice_id"], vendor=g["vendor"], recipient=g["recipient"],
        date=date(y, m, d).isoformat(), subtotal=sub_printed, vat=vat_printed,
        discount=disc_printed, total=cents(g["rendered_total"]), lines=lines,
        meta={**v, "canonical_total": cents(g["total"]), "canonical_subtotal": cents(g["subtotal"]),
              "is_credit_note": bool(g.get("is_credit_note"))},
    )


def load_printed() -> dict[str, PrintedInvoice]:
    return {k: to_printed(g) for k, g in load_ground_truth().items()}


def manifest_df() -> pd.DataFrame:
    return pd.read_csv(RAW / "output" / "manifest.csv")


if __name__ == "__main__":
    P = load_printed()
    print(len(P)); print(asdict(P["INV-2026-0001"]))
