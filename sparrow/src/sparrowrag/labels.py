"""Weak token labels for the tagger (Sparrow).  Item/summary amounts are aligned to the gold values by sequence
alignment; names, ids and descriptions use column geometry.  Labels are used ONLY for training and are verified by a
round-trip decode against the gold (the 'ceiling' row of the extraction table)."""
from __future__ import annotations
import difflib, json, re
from .config import OCR_DIR
from .data import Doc
from .textutil import is_amount, parse_amount, DATE_RE

LABELS = ["O", "INVNO", "DATE", "SELLER", "CLIENT", "SELLER_TAX", "CLIENT_TAX", "IBAN", "LI_DESC", "LI_QTY",
          "LI_NET_PRICE", "LI_NET_WORTH", "LI_VAT", "LI_GROSS", "TOT_NET", "TOT_VAT", "TOT_GROSS"]
L2I = {l: i for i, l in enumerate(LABELS)}
NUMERIC_LI = {"LI_QTY", "LI_NET_PRICE", "LI_NET_WORTH", "LI_VAT", "LI_GROSS"}


def load_ocr(doc_id: str) -> dict:
    return json.loads((OCR_DIR / f"{doc_id}.json").read_text())


def yc(w): return w["y"] + w["h"] / 2


def find(W, text, start=0, last=False, pred=None):
    idx = [i for i in range(start, len(W)) if W[i]["text"].rstrip(":").lower() == text.lower() and (pred is None or pred(W[i]))]
    return (idx[-1] if last else idx[0]) if idx else None


def header_geometry(W, pw):
    """Row/column anchors from the page itself: y of Seller/Client/Tax/IBAN/ITEMS/SUMMARY/Total and Client x."""
    g = {}
    s = find(W, "Seller"); c = find(W, "Client"); items = find(W, "ITEMS"); summ = find(W, "SUMMARY")
    tax = find(W, "Tax"); ib = find(W, "IBAN")
    g["seller_y"] = yc(W[s]) if s is not None else None
    g["client_x"] = W[c]["x"] if c is not None else 0.5 * pw
    g["tax_y"] = (W[tax]["y"] - 2) if tax is not None else (W[ib]["y"] - 2 if ib is not None else None)
    g["items_y"] = W[items]["y"] if items is not None else None
    g["summary_y"] = W[summ]["y"] if summ is not None else None
    g["idx"] = {"seller": s, "client": c, "items": items, "summary": summ, "tax": tax, "iban": ib}
    return g


def block_tokens(W, pw, g, side):
    """Indices of seller (left) or client (right) address-block tokens above the Tax/IBAN line."""
    if g["seller_y"] is None or g["tax_y"] is None:
        return []
    out = []
    for i, w in enumerate(W):
        if yc(w) > g["seller_y"] + 0.5 * w["h"] and w["y"] < g["tax_y"] and w["text"].rstrip(":") not in ("Seller", "Client"):
            right = w["x"] >= g["client_x"] - 0.02 * pw
            if (side == "right") == right:
                out.append(i)
    return out


def after_label(W, label, start=0, nxt=1, pred=None):
    i = find(W, label, start, pred=pred)
    return None if i is None or i + nxt >= len(W) else i + nxt


def make_labels(doc_id: str, d: Doc, ocr=None):
    ocr = ocr or load_ocr(doc_id); W = ocr["words"]; pw = ocr["page_w"]
    y = [L2I["O"]] * len(W)
    g = header_geometry(W, pw)
    # ---- header
    i = after_label(W, "no", 0)
    if i is not None: y[i] = L2I["INVNO"]
    for k, w in enumerate(W):
        if DATE_RE.match(w["text"]): y[k] = L2I["DATE"]; break
    for k in block_tokens(W, pw, g, "left"): y[k] = L2I["SELLER"]
    for k in block_tokens(W, pw, g, "right"): y[k] = L2I["CLIENT"]
    tx = [k for k, w in enumerate(W) if w["text"].rstrip(":") == "Id" and k + 1 < len(W)]
    for k in tx:
        side = "right" if W[k]["x"] >= g["client_x"] - 0.02 * pw else "left"
        if g["tax_y"] is not None and abs(yc(W[k]) - g["tax_y"]) < 40:
            y[k + 1] = L2I["CLIENT_TAX" if side == "right" else "SELLER_TAX"]
    ib = g["idx"]["iban"]
    if ib is not None and ib + 1 < len(W): y[ib + 1] = L2I["IBAN"]
    # ---- amounts: sequence alignment to gold
    cand = [(i, parse_amount(w["text"])) for i, w in enumerate(W) if is_amount(w["text"])]
    seq = []
    for k, it in enumerate(d.items):
        for role, val in (("LI_QTY", it.qty), ("LI_NET_PRICE", it.net_price), ("LI_NET_WORTH", it.net_worth), ("LI_GROSS", it.gross)):
            if val is not None: seq.append((role, k, val))
    summ = [("SKIP", 0, d.net_total), ("SKIP", 1, d.vat_total), ("SKIP", 2, d.gross_total)]
    seq += [s for s in summ if s[2] is not None]
    seq += [(r, 0, v) for r, v in (("TOT_NET", d.net_total), ("TOT_VAT", d.vat_total), ("TOT_GROSS", d.gross_total)) if v is not None]
    sm = difflib.SequenceMatcher(None, [abs(c) for _, c in cand], [abs(s[2]) for s in seq], autojunk=False)
    pos = {}
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and a1 - a0 == b1 - b0):
            for k in range(a1 - a0):
                ti = cand[a0 + k][0]; role, row, _ = seq[b0 + k]
                if role != "SKIP":
                    y[ti] = L2I[role]; pos[(role, row)] = ti
    for k in range(len(d.items)):
        a, b = pos.get(("LI_NET_WORTH", k)), pos.get(("LI_GROSS", k))
        if a is not None and b is not None:
            for t in range(a + 1, b):
                if re.fullmatch(r"\d+\s?%", W[t]["text"]): y[t] = L2I["LI_VAT"]
    # ---- descriptions: item-region tokens in the description column, attached to the row above by y
    anchors = sorted(((yc(W[pos[("LI_QTY", k)]]), k) for k in range(len(d.items)) if ("LI_QTY", k) in pos))
    if not anchors:
        anchors = sorted(((yc(W[pos[("LI_NET_WORTH", k)]]), k) for k in range(len(d.items)) if ("LI_NET_WORTH", k) in pos))
    lo = g["items_y"]; hi = g["summary_y"]
    if anchors and lo is not None and hi is not None:
        first_y = anchors[0][0] - 0.9 * W[0]["h"] - 8
        for i, w in enumerate(W):
            if w["y"] < lo or w["y"] >= hi or yc(w) < first_y - 4: continue
            xr = w["x"] / pw
            if 0.125 <= xr < 0.375 and y[i] == L2I["O"]: y[i] = L2I["LI_DESC"]
    return y, pos
