"""Top-k RAG baselines: context building, prompt, and answer parsing."""
from __future__ import annotations
import re
from .retrieval import fmt_eur
from .textutil import is_amount, parse_amount, norm_text

SYSTEM = ("You answer questions about invoices using ONLY the invoice excerpts provided. "
          "If the excerpts do not contain what is needed, answer UNKNOWN. Be concise.")

FORMAT = {
    "money": "an amount in EUR with two decimals, e.g. 1,234.56",
    "count": "a single whole number",
    "idset": "the invoice numbers as a comma-separated list, e.g. INV-2026-0001, INV-2026-0002",
    "text": "just the name",
    "date": "a date in YYYY-MM-DD format",
    "yesno": "yes or no",
}


def expected_type(p: dict) -> str:
    it = p["intent"]
    if it == "lookup":
        return {"total": "money", "subtotal": "money", "vat": "money", "discount": "money", "vendor": "text",
                "recipient": "text", "date": "date", "n_lines": "count"}.get(p.get("field", "total"), "money")
    if it == "filter": return "idset"
    if it == "aggregate": return "count" if p.get("op") == "count" else "money"
    if it == "compare": return "text"
    if it == "validate": return "yesno" if p["ids"] else "count"
    return "text"


def record_context(rec: dict) -> str:
    L = "; ".join(f"({i + 1}) {l['desc']}: qty {l['qty']}, unit {fmt_eur(l['unit'])}, amount {fmt_eur(l['amount'])}" for i, l in enumerate(rec["lines"]))
    return (f"[{rec['doc_id']}] Vendor: {rec['vendor']} | Bill to: {rec['recipient']} | Date: {rec['date']} | Subtotal: {fmt_eur(rec['subtotal'])} | "
            f"VAT: {fmt_eur(rec['vat'])} | Discount: {fmt_eur(rec['discount'])} | Total: {fmt_eur(rec['total'])} EUR | Lines: {L}")


def build_prompt(context: str, question: str, atype: str) -> str:
    return (f"Invoice excerpts:\n{context}\n\nQuestion: {question}\n\n"
            f"Reply in exactly this format:\nANSWER: <{FORMAT[atype]}>\nSOURCES: <invoice numbers you used, comma-separated>")


def _money(s: str):
    toks = [t for t in re.split(r"\s+", s.replace("EUR", " ").strip()) if t]
    for t in toks:
        v = parse_amount(t)
        if v is not None:
            return v
    m = re.search(r"-?\d[\d,.']*", s)
    if m:
        d = re.sub(r"[^\d-]", "", m.group(0))
        return int(d) * 100 if d not in ("", "-") else None
    return None


def parse_output(text: str, atype: str):
    m = re.search(r"ANSWER:\s*(.*?)(?:\n\s*SOURCES:|$)", text, re.S | re.I)
    ans = (m.group(1) if m else text).strip()
    src_part = re.split(r"SOURCES:", text, flags=re.I)[-1] if re.search(r"SOURCES:", text, re.I) else ""
    ids = sorted(set(re.findall(r"INV-\d{4}-\d{4}", src_part))) or (sorted(set(re.findall(r"INV-\d{4}-\d{4}", ans))) if atype == "idset" else [])
    cited = bool(ids)
    if re.search(r"\bUNKNOWN\b|cannot be (?:determined|answered)|not (?:found|available|provided|enough)", ans, re.I):
        return {"abstain": True, "answer": None, "evidence": ids, "cited": cited, "raw": text}
    val = None
    if atype == "money": val = _money(ans)
    elif atype == "count":
        mm = re.search(r"-?\d+", ans.replace(",", "")); val = int(mm.group(0)) if mm else None
    elif atype == "idset": val = sorted(set(re.findall(r"INV-\d{4}-\d{4}", ans)))
    elif atype == "date":
        mm = re.search(r"\d{4}-\d{2}-\d{2}", ans); val = mm.group(0) if mm else None
    elif atype == "yesno":
        mm = re.match(r"\s*(yes|no)\b", ans, re.I); val = mm.group(1).lower() if mm else None
    else: val = ans
    if val is None or val == []:
        return {"abstain": True, "answer": None, "evidence": ids, "cited": cited, "raw": text}
    return {"abstain": False, "answer": val, "evidence": ids, "cited": cited, "raw": text}
