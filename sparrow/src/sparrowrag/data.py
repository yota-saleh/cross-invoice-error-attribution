"""Sparrow / KatanaML: load Donut-style labels, normalise the irregular ones, derive typed gold.
Money and quantities are integer hundredths.  Gold = what the label says (the dataset has no separate 'printed' value)."""
from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Optional

from .config import PROC
from .textutil import parse_gold_amount, parse_date


@dataclass
class Item:
    desc: str
    qty: Optional[int]
    net_price: Optional[int]
    net_worth: Optional[int]
    vat: Optional[str]
    gross: Optional[int]


@dataclass
class Doc:
    doc_id: str
    split: str
    invoice_no: str
    date: Optional[str]
    seller: str
    client: str
    seller_tax_id: str
    client_tax_id: str
    iban: str
    items: list = field(default_factory=list)
    net_total: Optional[int] = None
    vat_total: Optional[int] = None
    gross_total: Optional[int] = None


def normalise_label(r):
    g = r["gt"].get("gt_parse") if isinstance(r["gt"], dict) else None
    if not g or not isinstance(g, dict):
        return None
    if "None" in g and isinstance(g["None"], dict):      # label-key bug in a few records
        g = g["None"]
    if "header" in g:
        return {"header": g["header"], "items": g.get("items") or [], "summary": g.get("summary") or {}}
    if "invoice_no" in g:                               # flat records (single item)
        h = {k: g.get(k, "") for k in ["invoice_no", "invoice_date", "seller", "client", "seller_tax_id", "client_tax_id", "iban"]}
        it = [{k: g.get(k, "") for k in ["item_desc", "item_qty", "item_net_price", "item_net_worth", "item_vat", "item_gross_worth"]}]
        return {"header": h, "items": it, "summary": {k: g.get(k, "") for k in ["total_net_worth", "total_vat", "total_gross_worth"]}}
    return None


def load_docs(usable_only=True) -> dict[str, Doc]:
    R = json.load(open(PROC / "ground_truth.json"))
    out = {}
    for r in R:
        n = normalise_label(r)
        if n is None:
            continue
        h, s = n["header"], n["summary"]
        d = Doc(doc_id=r["doc_id"], split=r["split"], invoice_no=str(h.get("invoice_no", "") or ""), date=parse_date(h.get("invoice_date", "")),
                seller=h.get("seller", "") or "", client=h.get("client", "") or "", seller_tax_id=h.get("seller_tax_id", "") or "",
                client_tax_id=h.get("client_tax_id", "") or "", iban=h.get("iban", "") or "",
                net_total=parse_gold_amount(s.get("total_net_worth")), vat_total=parse_gold_amount(s.get("total_vat")),
                gross_total=parse_gold_amount(s.get("total_gross_worth")))
        for i in n["items"]:
            d.items.append(Item(i.get("item_desc", "") or "", parse_gold_amount(i.get("item_qty")), parse_gold_amount(i.get("item_net_price")),
                                parse_gold_amount(i.get("item_net_worth")), i.get("item_vat"), parse_gold_amount(i.get("item_gross_worth"))))
        out[d.doc_id] = d
    if usable_only:   # the QA collection needs an invoice number, a date, a seller and a gross total
        out = {k: d for k, d in out.items() if d.invoice_no and d.date and d.seller and d.gross_total is not None and d.items}
    return out


def doc_to_record(d: Doc) -> dict:
    one = {"tag": 1.0, "ocr": 1.0}
    return {"doc_id": d.doc_id, "invoice_no": d.invoice_no, "date": d.date, "seller": d.seller, "client": d.client,
            "seller_tax_id": d.seller_tax_id, "client_tax_id": d.client_tax_id, "iban": d.iban,
            "net_total": d.net_total, "vat_total": d.vat_total, "gross_total": d.gross_total,
            "items": [{"desc": i.desc, "qty": i.qty, "net_price": i.net_price, "net_worth": i.net_worth, "vat": i.vat, "gross": i.gross, "conf": one, "src": []} for i in d.items],
            "conf": {k: one for k in ("invoice_no", "date", "seller", "client", "seller_tax_id", "client_tax_id", "iban", "net_total", "vat_total", "gross_total")}, "src": {}}
