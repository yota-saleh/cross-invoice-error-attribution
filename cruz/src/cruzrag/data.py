"""Cruz & Castelli dataset: annotation loader, normalisation, de-duplication, typed gold.  Money in cents."""
from __future__ import annotations
import json
from dataclasses import dataclass
from typing import Optional

from .config import ANN
from .textutil import parse_date, parse_gold_amount, nif_digits, norm_text


@dataclass
class Doc:
    doc_id: str
    company: str
    date: Optional[str]
    address: str
    total: Optional[int]
    invoice_number: str
    nif_buyer: str
    nif_seller: str
    iva: Optional[int]

    @property
    def seller_key(self):
        return nif_digits(self.nif_seller) or norm_text(self.company)


def load_raw() -> dict:
    out = {}
    for p in sorted(ANN.glob("*.txt")):
        g = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        out[p.stem] = Doc(doc_id=p.stem, company=(g.get("company") or "").strip(), date=parse_date(g.get("date", "")), address=(g.get("address") or "").strip(),
                          total=parse_gold_amount(g.get("total")), invoice_number=(g.get("invoice_number") or "").strip(),
                          nif_buyer=nif_digits(g.get("nif_buyer")), nif_seller=nif_digits(g.get("nif_seller")), iva=parse_gold_amount(g.get("iva_amount")))
    return out


def load_docs(usable_only=True, dedup=True) -> dict:
    """Usable collection = parsable date and total, and a company name or seller NIF; exact duplicates
    (same seller, invoice number, date and total) are collapsed to the first document."""
    docs = load_raw()
    if usable_only:
        docs = {k: d for k, d in docs.items() if d.date and d.total is not None and d.total > 0 and (d.company or d.nif_seller)}
    if dedup:
        seen, keep = {}, {}
        for k, d in docs.items():
            key = (d.seller_key, d.invoice_number, d.date, d.total) if d.invoice_number else None
            if key and key in seen: continue
            if key: seen[key] = k
            keep[k] = d
        docs = keep
    return docs


def doc_to_record(d: Doc) -> dict:
    one = {"tag": 1.0, "ocr": 1.0}
    return {"doc_id": d.doc_id, "company": d.company, "date": d.date, "address": d.address, "total": d.total, "invoice_number": d.invoice_number,
            "nif_buyer": d.nif_buyer, "nif_seller": d.nif_seller, "iva": d.iva,
            "conf": {k: one for k in ("company", "date", "address", "total", "invoice_number", "nif_buyer", "nif_seller", "iva")}, "src": {}}
