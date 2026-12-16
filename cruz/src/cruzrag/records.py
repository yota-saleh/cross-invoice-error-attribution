"""Extracted-record schema, tagger-output decoding and the OCR + rules baseline (Cruz & Castelli)."""
from __future__ import annotations
import re
from collections import defaultdict
from .labels import LABELS, L2I, amounts_in, AMT_SUB
from .textutil import parse_date, parse_gold_amount, nif_digits, nif_valid


def new_record(doc_id):
    return {"doc_id": doc_id, "company": None, "date": None, "address": None, "total": None, "invoice_number": None,
            "nif_buyer": None, "nif_seller": None, "iva": None, "conf": {}, "src": {}}


def _conf(W, probs, idxs):
    if not idxs: return {"tag": 0.0, "ocr": 0.0}
    return {"tag": float(min(probs[i] for i in idxs)) if probs is not None else 1.0, "ocr": float(min(W[i]["conf"] for i in idxs))}


def _nif_from(W, idxs):
    """9-digit tax number from labelled tokens (concatenated per OCR line); prefer one passing the checksum."""
    by_line = defaultdict(list)
    for i in idxs: by_line[W[i]["line"]].append(i)
    cands = []
    for ln, ii in by_line.items():
        digits = re.sub(r"\D", "", "".join(W[i]["text"] for i in sorted(ii)))
        cands += re.findall(r"(?=(\d{9}))", digits)
    for c in cands:
        if nif_valid(c): return c
    return cands[0] if cands else None


def decode_tags(doc_id, W, pred, probs=None):
    rec = new_record(doc_id); pr = (lambda i: probs[i]) if probs is not None else (lambda i: 1.0)
    by = defaultdict(list)
    for i, l in enumerate(pred): by[LABELS[l]].append(i)

    def put(key, val, idxs):
        rec[key] = val; rec["conf"][key] = _conf(W, probs, idxs); rec["src"][key] = [W[i]["id"] for i in idxs]
    for lab, key in (("TOTAL", "total"), ("IVA", "iva")):
        c = [(i, amounts_in(W[i]["text"])) for i in by[lab]]; c = [(i, a) for i, a in c if a]
        if c:
            i, a = max(c, key=lambda t: pr(t[0])); put(key, a[0], [i])
    c = [(i, parse_date(W[i]["text"])) for i in by["DATE"]]; c = [(i, v) for i, v in c if v]
    if c:
        i, v = max(c, key=lambda t: pr(t[0])); put("date", v, [i])
    for lab, key in (("NIF_SELLER", "nif_seller"), ("NIF_BUYER", "nif_buyer")):
        if by[lab]:
            v = _nif_from(W, by[lab])
            if v: put(key, v, by[lab])
    if by["INVNO"]:
        run = sorted(by["INVNO"], key=lambda i: i)
        put("invoice_number", " ".join(W[i]["text"] for i in run), run)
    for lab, key in (("COMPANY", "company"), ("ADDRESS", "address")):
        if by[lab]: put(key, " ".join(W[i]["text"] for i in sorted(by[lab])), sorted(by[lab]))
    return rec


# ===================== OCR + rules baseline =====================
TOTAL_KW = re.compile(r"total|a pagar|quantia|valor|pagamento|compra|montante|pago", re.I)
IVA_KW = re.compile(r"\biva\b|imposto", re.I)
INV_RX = re.compile(r"(?:FS|FT|FR|FATURA|FACTURA|RECIBO|DOC\w*)\s*[A-Z]{0,3}\s*[:.]?\s*([A-Z]{0,3}\s?\d[\dA-Z/\-]{3,})", re.I)


def rules_extract(doc_id, ocr):
    W = ocr["words"]; lines = ocr["lines"]; rec = new_record(doc_id); pred = [L2I["O"]] * len(W)
    line_words = defaultdict(list)
    for i, w in enumerate(W): line_words[w["line"]].append(i)
    # total: amounts on lines with a total-like keyword (last one), else the largest plausible amount
    cand = [(ln, i, a) for ln, ii in line_words.items() for i in ii for a in amounts_in(W[i]["text"]) if 0 < a < 500000]
    kw = [c for c in cand if TOTAL_KW.search(lines[c[0]])]
    if kw: pred[kw[-1][1]] = L2I["TOTAL"]; tot_idx = kw[-1][1]
    elif cand: tot_idx = max(cand, key=lambda c: c[2])[1]; pred[tot_idx] = L2I["TOTAL"]
    iv = [c for c in cand if IVA_KW.search(lines[c[0]]) and c[1] != (kw[-1][1] if kw else -1)]
    if iv: pred[iv[0][1]] = L2I["IVA"]
    for i, w in enumerate(W):
        if parse_date(w["text"]): pred[i] = L2I["DATE"]; break
    nifs = []
    for ln, ii in line_words.items():
        digits = re.sub(r"\D", "", "".join(W[i]["text"] for i in ii))
        for m in re.finditer(r"(?=(\d{9}))", digits):
            if nif_valid(m.group(1)) and m.group(1) not in [n[0] for n in nifs]: nifs.append((m.group(1), ii))
    for (n, ii), lab in zip(nifs[:2], ("NIF_SELLER", "NIF_BUYER")):
        for i in ii:
            if re.search(r"\d", W[i]["text"]): pred[i] = L2I[lab]
    for ln, txt in enumerate(lines):
        m = INV_RX.search(txt)
        if m:
            for i in line_words[ln]: pred[i] = L2I["INVNO"]
            break
    named = [ln for ln, t in enumerate(lines[:6]) if len(re.findall(r"[A-Za-z]", t)) >= 4 and not re.search(r"\d{5,}", t)]
    if named:
        for i in line_words[named[0]]: pred[i] = L2I["COMPANY"]
        for ln in range(named[0] + 1, min(named[0] + 4, len(lines))):
            if re.search(r"\d{4}-\d{3}|rua|av\.|avenida|praca|lisboa|porto", lines[ln], re.I):
                for i in line_words[ln]: pred[i] = L2I["ADDRESS"]
    return decode_tags(doc_id, W, pred)
