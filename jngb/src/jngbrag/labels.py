"""Weak token labels for the tagger, derived from ground truth.

Printed gold values are aligned to OCR words by (a) sequence alignment of the
expected amount sequence against the amount-like OCR tokens, and (b) fuzzy
window search for names/descriptions.  Labels exist ONLY for training the
tagger; they are verified by a round-trip check against printed gold.
"""
from __future__ import annotations
import difflib, json
from decimal import Decimal, ROUND_HALF_UP
from rapidfuzz import fuzz

from .config import OCR_DIR
from .data import PrintedInvoice, load_ground_truth, cents
from .textutil import is_amount, parse_amount, norm_text

LABELS = ["O", "VENDOR", "RECIPIENT", "INVNO", "DATE", "SUBTOTAL", "VAT",
          "DISCOUNT", "TOTAL", "LI_DESC", "LI_QTY", "LI_UNIT", "LI_AMT"]
L2I = {l: i for i, l in enumerate(LABELS)}


def load_ocr(doc_id: str) -> dict:
    return json.loads((OCR_DIR / f"{doc_id}.json").read_text())


def _expected_sequence(p: PrintedInvoice, gt: dict):
    """Amounts in reading order with their roles."""
    seq = []
    for i, l in enumerate(p.lines):
        if l.unit is not None:
            seq.append(("LI_UNIT", i, l.unit))
        seq.append(("LI_AMT", i, l.amount))
    seq.append(("SUBTOTAL", 0, p.subtotal))
    if p.vat is not None:
        v = p.meta
        if v["edge_case"] == "mixed_vat" and v["layout"] != "mixed":
            by = {}
            for li in gt["line_items"]:
                amt = (Decimal(li["unit_price"]) * li["quantity"] * Decimal(li["vat_rate"])).quantize(Decimal("0.01"), ROUND_HALF_UP)
                by[li["vat_rate"]] = by.get(li["vat_rate"], Decimal(0)) + amt
            for r in sorted(by, key=lambda x: -Decimal(x)):
                seq.append(("VAT", 0, cents(by[r])))
        else:
            seq.append(("VAT", 0, p.vat))
    if p.discount is not None:
        seq.append(("DISCOUNT", 0, -p.discount))   # printed with a leading minus
    seq.append(("TOTAL", 0, p.total))
    return seq


def _best_window(words, target, lo, hi, min_ratio):
    tl = len(target.split())
    best = (0, None, None)
    for s in range(lo, min(hi, len(words))):
        for n in (tl - 1, tl, tl + 1):
            if n < 1 or s + n > len(words):
                continue
            r = fuzz.ratio(norm_text(" ".join(w["text"] for w in words[s:s + n])), norm_text(target))
            if r > best[0]:
                best = (r, s, s + n)
    return best if best[0] >= min_ratio else (best[0], None, None)


def make_labels(doc_id: str, p: PrintedInvoice, gt: dict, ocr: dict | None = None):
    ocr = ocr or load_ocr(doc_id)
    W = ocr["words"]
    y = [L2I["O"]] * len(W)
    row_of = [-1] * len(W)

    # ---- amounts: align expected sequence to amount-like tokens
    cand = [(i, parse_amount(w["text"])) for i, w in enumerate(W) if is_amount(w["text"])]
    seq = _expected_sequence(p, gt)
    sm = difflib.SequenceMatcher(None, [c for _, c in cand], [abs(s[2]) if s[0] == "DISCOUNT" else s[2] for s in seq], autojunk=False)
    # NB discount compared by magnitude: OCR cents are signed, so compare abs for all
    sm = difflib.SequenceMatcher(None, [abs(c) for _, c in cand], [abs(s[2]) for s in seq], autojunk=False)
    amt_idx = {}   # (role, line) -> token index
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and (a1 - a0) == (b1 - b0)):
            for k in range(a1 - a0):
                ti = cand[a0 + k][0]
                role, li, _ = seq[b0 + k]
                y[ti] = L2I[role]
                row_of[ti] = li if role.startswith("LI_") else -1
                amt_idx[(role, li)] = ti

    # ---- header strings
    first = 0
    for s_name, target, lab, lo, hi, mr in (("vendor", p.vendor, "VENDOR", 0, 25, 80),):
        r, a, b = _best_window(W, target, lo, hi, mr)
        if a is not None:
            for k in range(a, b):
                y[k] = L2I[lab]
    for i, w in enumerate(W):                        # invoice id
        if w["text"] == p.doc_id or fuzz.ratio(w["text"], p.doc_id) >= 90:
            y[i] = L2I["INVNO"]; break
    for i, w in enumerate(W):                        # date after the first "Date:"
        if w["text"].rstrip(":").lower() == "date":
            for k in range(i + 1, min(i + 4, len(W))):
                y[k] = L2I["DATE"]
            break
    bill = next((i for i, w in enumerate(W) if w["text"].lower().startswith("bill")), None)
    if bill is not None:
        r, a, b = _best_window(W, p.recipient, bill + 1, bill + 12, 70)
        if a is not None:
            for k in range(a, b):
                y[k] = L2I["RECIPIENT"]

    # ---- line items: qty and description
    SKIP = {"\u00d7", "x", "X", "*", "EUR", "=", "we", "invoice", "For"}
    hdr = next((i for i, w in enumerate(W) if w["text"] == "Amount"), None)
    if hdr is None:
        hdr = next((i for i, w in enumerate(W) if w["text"].lower().startswith("follows")), -1)
    prev_end = hdr
    for i, l in enumerate(p.lines):
        a_i = amt_idx.get(("LI_AMT", i))
        u_i = amt_idx.get(("LI_UNIT", i))
        if a_i is None:
            continue
        anchor = a_i
        if u_i is not None:
            anchor = u_i
            k = u_i - 1
            while k > prev_end and W[k]["text"].rstrip(".,;") in SKIP:
                k -= 1
            if k > prev_end and W[k]["text"].strip().isdigit() and int(W[k]["text"]) == l.qty:
                y[k] = L2I["LI_QTY"]; row_of[k] = i
                anchor = k
        gold_tokens = l.description.split()
        ptr = 0
        for k in range(prev_end + 1, anchor):
            if y[k] != L2I["O"] or W[k]["text"].rstrip(".,;") in SKIP:
                continue
            y[k] = L2I["LI_DESC"]; row_of[k] = i; ptr += 1
        # wrapped continuation after the amount: strict matching of remaining gold tokens
        for k in range(a_i + 1, min(a_i + 8, len(W))):
            if ptr >= len(gold_tokens):
                break
            if y[k] == L2I["O"] and (W[k]["text"] == gold_tokens[ptr] or fuzz.ratio(norm_text(W[k]["text"]), norm_text(gold_tokens[ptr])) >= 82):
                y[k] = L2I["LI_DESC"]; row_of[k] = i; ptr += 1
        last_desc = max([k for k in range(len(W)) if y[k] == L2I["LI_DESC"] and row_of[k] == i] + [a_i])
        prev_end = max(a_i, last_desc)
    return y, row_of


if __name__ == "__main__":
    from .data import load_printed
    P = load_printed(); GT = load_ground_truth()
    for d in ["INV-2026-0002", "INV-2026-0005"]:
        y, _ = make_labels(d, P[d], GT[d]); W = load_ocr(d)["words"]
        print(d, [(w["text"], LABELS[l]) for w, l in zip(W, y) if l])
