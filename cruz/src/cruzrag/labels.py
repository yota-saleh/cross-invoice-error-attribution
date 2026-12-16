"""Weak token labels for the tagger (Cruz & Castelli).  Gold-driven and substring-aware: OCR on phone photos glues
tokens together ('Classe:1Taxa:1,35'), so amounts / dates / tax numbers are searched INSIDE tokens, names and
addresses by fuzzy window search.  Labels are used only to train the tagger and are verified by a round-trip decode
against gold (the 'ceiling' row of the extraction table)."""
from __future__ import annotations
import json, re
from rapidfuzz import fuzz
from .config import OCR_DIR
from .data import Doc
from .textutil import parse_date, parse_gold_amount, nif_digits, norm_text

LABELS = ["O", "COMPANY", "ADDRESS", "DATE", "TOTAL", "IVA", "INVNO", "NIF_SELLER", "NIF_BUYER"]
L2I = {l: i for i, l in enumerate(LABELS)}
AMT_SUB = re.compile(r"\d{1,3}(?:[ ]\d{3})*[.,]\d{2}(?!\d)|\d+[.,]\d{2}(?!\d)")


def load_ocr(doc_id: str) -> dict:
    return json.loads((OCR_DIR / f"{doc_id}.json").read_text())


def amounts_in(token: str) -> list[int]:
    out = []
    for m in AMT_SUB.finditer(token):
        c = parse_gold_amount(m.group(0))
        if c is not None: out.append(c)
    return out


def alnum(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", (s or "").upper())


def line_windows(W, max_len=3):
    """Windows of 1..max_len consecutive words on the same OCR line: (start, end_exclusive)."""
    for i in range(len(W)):
        for n in range(1, max_len + 1):
            j = i + n
            if j > len(W) or W[j - 1]["line"] != W[i]["line"]: break
            yield i, j


def best_window(W, target: str, lens, lo=0, hi=None, min_ratio=70):
    tn = norm_text(target); best = (0, None, None)
    hi = len(W) if hi is None else min(hi, len(W))
    for n in lens:
        for s in range(lo, hi - n + 1):
            r = fuzz.ratio(norm_text(" ".join(w["text"] for w in W[s:s + n])), tn)
            if r > best[0]: best = (r, s, s + n)
    return best if best[0] >= min_ratio else (best[0], None, None)


def make_labels(doc_id: str, d: Doc, ocr=None):
    ocr = ocr or load_ocr(doc_id); W = ocr["words"]; y = [L2I["O"]] * len(W)
    for i, w in enumerate(W):
        a = amounts_in(w["text"])
        if d.total is not None and d.total in a: y[i] = L2I["TOTAL"]
        elif d.iva is not None and d.iva in a: y[i] = L2I["IVA"]
        if y[i] == L2I["O"] and d.date and parse_date(w["text"]) == d.date: y[i] = L2I["DATE"]
    for lab, gold in (("NIF_SELLER", d.nif_seller), ("NIF_BUYER", d.nif_buyer)):
        if len(gold) != 9: continue
        for s, e in line_windows(W, 3):
            if gold in re.sub(r"\D", "", "".join(w["text"] for w in W[s:e])):
                for k in range(s, e):
                    if y[k] == L2I["O"] and re.search(r"\d", W[k]["text"]): y[k] = L2I[lab]
                break
    g = alnum(d.invoice_number)
    if len(g) >= 4:
        best = (0, None, None)
        for s, e in line_windows(W, 3):
            t = alnum("".join(w["text"] for w in W[s:e]))
            r = 100 if g in t else fuzz.ratio(t, g)
            if r > best[0]: best = (r, s, e)
        if best[0] >= 80:
            for k in range(best[1], best[2]):
                if y[k] == L2I["O"]: y[k] = L2I["INVNO"]
    if d.company:
        r, s, e = best_window(W, d.company, range(max(1, len(d.company.split()) - 1), len(d.company.split()) + 3), 0, 60, 70)
        if s is not None:
            for k in range(s, e):
                if y[k] == L2I["O"]: y[k] = L2I["COMPANY"]
    if d.address and len(d.address.split()) >= 2:
        n0 = len(d.address.split())
        r, s, e = best_window(W, d.address, range(max(2, n0 - 2), n0 + 4), 0, 80, 62)
        if s is not None:
            for k in range(s, e):
                if y[k] == L2I["O"]: y[k] = L2I["ADDRESS"]
    return y
