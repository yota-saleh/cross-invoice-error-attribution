"""Top-k RAG baselines (Cruz): context, prompt, answer parsing."""
from __future__ import annotations
import re
from .retrieval import fmt_eur
from .labels import alnum
from .textutil import parse_date, parse_gold_amount

SYSTEM = ("You answer questions about receipts and invoices using ONLY the excerpts provided. "
          "If the excerpts do not contain what is needed, answer UNKNOWN. Be concise.")
FORMAT = {"money": "an amount in euros with two decimals, e.g. 12.99", "count": "a single whole number",
          "idset": "the invoice numbers as a comma-separated list", "text": "just the answer (a company name or a period like 2019)",
          "date": "a date in YYYY-MM-DD format", "seller": "just the company name"}
DOCID = re.compile(r"\b20\d{6}_\d{6}\b")


def expected_type(p: dict) -> str:
    it = p["intent"]
    if it == "lookup": return {"total": "money", "iva": "money", "date": "date", "seller": "seller"}.get(p.get("field"), "money")
    if it == "filter": return "idset"
    if it == "aggregate": return "count" if p.get("op") == "count" else ("seller" if p.get("op") == "argmax_seller" else "money")
    return "seller"


def record_context(r: dict) -> str:
    return (f"[{r['doc_id']}] Seller: {r['company']} | Seller NIF {r['nif_seller']} | Address: {r['address']} | Date {r['date']} | Invoice number {r['invoice_number']} | "
            f"Total {fmt_eur(r['total'])} | VAT {fmt_eur(r['iva'])}")


def build_prompt(context: str, question: str, atype: str) -> str:
    return (f"Excerpts:\n{context}\n\nQuestion: {question}\n\nReply in exactly this format:\nANSWER: <{FORMAT[atype]}>\n"
            f"SOURCES: <the [ids] like 20190101_120000 of the receipts you used, comma-separated>")


def _money(s: str):
    m = re.search(r"\d[\d.,]*", s)
    return parse_gold_amount(m.group(0)) if m else None


def parse_output(text: str, atype: str):
    m = re.search(r"ANSWER:\s*(.*?)(?:\n\s*SOURCES:|$)", text, re.S | re.I); ans = (m.group(1) if m else text).strip()
    src = re.split(r"SOURCES:", text, flags=re.I)[-1] if re.search(r"SOURCES:", text, re.I) else ""
    ids = sorted(set(DOCID.findall(src)))
    if re.search(r"\bUNKNOWN\b|cannot be (?:determined|answered)|not (?:found|available|provided|enough)", ans, re.I):
        return {"abstain": True, "answer": None, "evidence": ids, "cited": bool(ids), "raw": text}
    if atype == "money": val = _money(ans)
    elif atype == "count":
        mm = re.search(r"-?\d+", ans.replace(",", "")); val = int(mm.group(0)) if mm else None
    elif atype == "idset": val = sorted({alnum(x) for x in re.split(r"[,;\n]", ans) if len(alnum(x)) >= 4})
    elif atype == "date": val = parse_date(ans)
    else: val = ans.strip().strip(".")
    if val in (None, [], ""): return {"abstain": True, "answer": None, "evidence": ids, "cited": bool(ids), "raw": text}
    return {"abstain": False, "answer": val, "evidence": ids, "cited": bool(ids), "raw": text}
