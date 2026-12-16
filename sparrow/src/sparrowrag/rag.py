"""Top-k RAG baselines (Sparrow): context building, prompt, answer parsing."""
from __future__ import annotations
import re
from .retrieval import fmt_usd
from .qa import find_periods
from .textutil import parse_date, norm_text

SYSTEM = ("You answer questions about invoices using ONLY the invoice excerpts provided. "
          "If the excerpts do not contain what is needed, answer UNKNOWN. Be concise.")
FORMAT = {"money": "an amount in USD with two decimals, e.g. $1,234.56", "count": "a single whole number",
          "idset": "the 8-digit invoice numbers as a comma-separated list", "text": "just the answer (a name, an invoice number, or a period like 2015, Q2 2015 or March 2015)",
          "date": "a date in MM/DD/YYYY format"}
DOCID = re.compile(r"\b(?:tr|va|te)\d{4}\b")


def expected_type(p: dict) -> str:
    it = p["intent"]
    if it == "lookup": return {"gross_total": "money", "net_total": "money", "vat_total": "money", "date": "date", "seller": "text", "client": "text", "n_items": "count"}.get(p.get("field"), "money")
    if it == "filter": return "idset"
    if it == "aggregate": return "count" if p.get("op") == "count" else ("text" if p.get("op") == "argmax" else "money")
    return "text"


def _q(it): return "n/a" if it["qty"] is None else f"{it['qty'] / 100:g}"


def record_context(r: dict) -> str:
    L = "; ".join(f"({i + 1}) {it['desc']}: qty {_q(it)}, net price {fmt_usd(it['net_price'])}, net worth {fmt_usd(it['net_worth'])}, gross {fmt_usd(it['gross'])}" for i, it in enumerate(r["items"]))
    return (f"[{r['doc_id']}] Invoice no {r['invoice_no']} | Date {r['date']} | Seller: {r['seller']} | Client: {r['client']} | Seller tax id {r['seller_tax_id']} | "
            f"Net total {fmt_usd(r['net_total'])} | VAT total {fmt_usd(r['vat_total'])} | Gross total {fmt_usd(r['gross_total'])} | Items: {L}")


def build_prompt(context: str, question: str, atype: str) -> str:
    return (f"Invoice excerpts:\n{context}\n\nQuestion: {question}\n\nReply in exactly this format:\nANSWER: <{FORMAT[atype]}>\nSOURCES: <the [ids] like tr0001 of the invoices you used, comma-separated>")


def _money(s: str):
    m = re.search(r"-?\$?\s?(\d[\d,]*)(?:\.(\d+))?", s)
    if not m: return None
    whole = int(m.group(1).replace(",", "")); frac = (m.group(2) or "0")[:2].ljust(2, "0")
    return whole * 100 + int(frac)


def parse_output(text: str, atype: str):
    m = re.search(r"ANSWER:\s*(.*?)(?:\n\s*SOURCES:|$)", text, re.S | re.I); ans = (m.group(1) if m else text).strip()
    src = re.split(r"SOURCES:", text, flags=re.I)[-1] if re.search(r"SOURCES:", text, re.I) else ""
    ids = sorted(set(DOCID.findall(src)))
    if re.search(r"\bUNKNOWN\b|cannot be (?:determined|answered)|not (?:found|available|provided|enough)", ans, re.I):
        return {"abstain": True, "answer": None, "evidence": ids, "cited": bool(ids), "raw": text}
    val = None
    if atype == "money": val = _money(ans)
    elif atype == "count":
        mm = re.search(r"-?\d+", ans.replace(",", "")); val = int(mm.group(0)) if mm else None
    elif atype == "idset": val = sorted(set(re.findall(r"\b\d{8}\b", ans)))
    elif atype == "date":
        mm = re.search(r"\d{2}/\d{2}/\d{4}", ans); val = parse_date(mm.group(0)) if mm else None
        if val is None:
            mm = re.search(r"\d{4}-\d{2}-\d{2}", ans); val = mm.group(0) if mm else None
    else:
        mm = re.search(r"\b\d{8}\b", ans); per = find_periods(ans)
        val = mm.group(0) if mm else (per[0]["label"] if per else ans)
    if val in (None, [], ""): return {"abstain": True, "answer": None, "evidence": ids, "cited": bool(ids), "raw": text}
    return {"abstain": False, "answer": val, "evidence": ids, "cited": bool(ids), "raw": text}
