"""Extracted-record schema, tagger-output decoding and the OCR + layout-rules baseline (Sparrow)."""
from __future__ import annotations
import re
from collections import defaultdict
from .labels import LABELS, L2I, NUMERIC_LI, header_geometry, block_tokens, yc, find
from .textutil import is_amount, parse_amount, parse_date, DATE_RE


def text_lines(words):
    """Cluster OCR words into visual text lines by y-centre; returns lists of word indices (left to right)."""
    order = sorted(range(len(words)), key=lambda i: yc(words[i])); lines, cur = [], []
    for i in order:
        if cur and abs(yc(words[i]) - yc(words[cur[-1]])) > 0.6 * max(words[i]["h"], words[cur[-1]]["h"]):
            lines.append(cur); cur = []
        cur.append(i)
    if cur: lines.append(cur)
    return [sorted(l, key=lambda i: words[i]["x"]) for l in lines]


def new_record(doc_id):
    return {"doc_id": doc_id, "invoice_no": None, "date": None, "seller": None, "client": None, "seller_tax_id": None,
            "client_tax_id": None, "iban": None, "net_total": None, "vat_total": None, "gross_total": None,
            "items": [], "conf": {}, "src": {}}


def _conf(words, probs, idxs):
    if not idxs: return {"tag": 0.0, "ocr": 0.0}
    return {"tag": float(min(probs[i] for i in idxs)) if probs is not None else 1.0, "ocr": float(min(words[i]["conf"] for i in idxs))}


def join_tokens(words, idxs):
    """Join tokens in reading order (visual line by y, then x)."""
    idxs = sorted(idxs, key=lambda i: yc(words[i])); lines, cur = [], []
    for i in idxs:
        if cur and abs(yc(words[i]) - yc(words[cur[-1]])) > 0.6 * max(words[i]["h"], words[cur[-1]]["h"]):
            lines.append(cur); cur = []
        cur.append(i)
    if cur: lines.append(cur)
    return " ".join(words[i]["text"] for ln in lines for i in sorted(ln, key=lambda i: words[i]["x"]))


def decode_tags(doc_id, words, pred, probs=None):
    rec = new_record(doc_id)
    pr = (lambda i: probs[i]) if probs is not None else (lambda i: 1.0)
    by = defaultdict(list)
    for i, l in enumerate(pred): by[LABELS[l]].append(i)

    def put(key, text, idxs):
        rec[key] = text; rec["conf"][key] = _conf(words, probs, idxs); rec["src"][key] = [words[i]["id"] for i in idxs]
    for lab, key in (("SELLER", "seller"), ("CLIENT", "client")):
        if by[lab]: put(key, join_tokens(words, by[lab]), by[lab])
    for lab, key in (("INVNO", "invoice_no"), ("SELLER_TAX", "seller_tax_id"), ("CLIENT_TAX", "client_tax_id"), ("IBAN", "iban")):
        if by[lab]:
            i = max(by[lab], key=pr); put(key, words[i]["text"], [i])
    if by["DATE"]:
        i = max(by["DATE"], key=pr); put("date", parse_date(words[i]["text"]), [i])
    for lab, key in (("TOT_NET", "net_total"), ("TOT_VAT", "vat_total"), ("TOT_GROSS", "gross_total")):
        c = [(i, parse_amount(words[i]["text"])) for i in by[lab]]; c = [(i, v) for i, v in c if v is not None]
        if c:
            i, v = max(c, key=lambda t: pr(t[0])); put(key, v, [i])
    # ---- items: cluster numeric-labelled tokens into rows by y; attach description tokens to the row above
    num = [i for i, l in enumerate(pred) if LABELS[l] in NUMERIC_LI]
    rows = []
    for i in sorted(num, key=lambda i: yc(words[i])):
        if rows and abs(yc(words[i]) - rows[-1]["y"]) <= 0.6 * words[i]["h"]: rows[-1]["idx"].append(i)
        else: rows.append({"y": yc(words[i]), "idx": [i], "desc": []})
    for i in by["LI_DESC"]:
        cand = [r for r in rows if r["y"] <= yc(words[i]) + 0.6 * words[i]["h"]]
        (cand[-1] if cand else (rows[0] if rows else None)) and (cand[-1] if cand else rows[0])["desc"].append(i)
    field = {"LI_QTY": "qty", "LI_NET_PRICE": "net_price", "LI_NET_WORTH": "net_worth", "LI_GROSS": "gross"}
    for r in rows:
        it = {"desc": join_tokens(words, r["desc"]), "qty": None, "net_price": None, "net_worth": None, "vat": None, "gross": None}
        best = {}
        for i in r["idx"]:
            lab = LABELS[pred[i]]
            if lab == "LI_VAT": it["vat"] = re.sub(r"\s", "", words[i]["text"]); continue
            if lab not in best or pr(i) > pr(best[lab]): best[lab] = i
        for lab, i in best.items(): it[field[lab]] = parse_amount(words[i]["text"])
        it["conf"] = _conf(words, probs, r["idx"] + r["desc"]); it["src"] = [words[i]["id"] for i in r["idx"] + r["desc"]]
        rec["items"].append(it)
    return rec


# =========================== OCR + layout-rules baseline ===========================
def rules_extract(doc_id, ocr):
    """No learning: keywords + the page's own column header positions."""
    W = ocr["words"]; pw = ocr["page_w"]; rec = new_record(doc_id); g = header_geometry(W, pw)
    pred = [L2I["O"]] * len(W)
    i = find(W, "no")
    if i is not None and i + 1 < len(W): pred[i + 1] = L2I["INVNO"]
    for k, w in enumerate(W):
        if DATE_RE.match(w["text"]): pred[k] = L2I["DATE"]; break
    for k in block_tokens(W, pw, g, "left"): pred[k] = L2I["SELLER"]
    for k in block_tokens(W, pw, g, "right"): pred[k] = L2I["CLIENT"]
    for k, w in enumerate(W):
        if w["text"].rstrip(":") == "Id" and k + 1 < len(W) and g["tax_y"] is not None and abs(yc(w) - g["tax_y"]) < 40:
            pred[k + 1] = L2I["CLIENT_TAX"] if w["x"] >= g["client_x"] - 0.02 * pw else L2I["SELLER_TAX"]
    ib = g["idx"]["iban"]
    if ib is not None and ib + 1 < len(W): pred[ib + 1] = L2I["IBAN"]
    # columns from the header line (right edges)
    desc_i = find(W, "Description")
    cols = {}
    if desc_i is not None:
        hy = yc(W[desc_i]); hdr = [w for w in W if abs(yc(w) - hy) < 0.8 * w["h"]]
        right = lambda w: w["x"] + w["w"]
        for w in hdr:
            t = w["text"]
            if t == "Qty": cols["LI_QTY"] = right(w)
            elif t == "price": cols["LI_NET_PRICE"] = right(w)
            elif t == "worth" and "LI_NET_WORTH" not in cols: cols["LI_NET_WORTH"] = right(w)
            elif t == "[%]": cols["LI_VAT"] = right(w)
            elif t == "Gross": cols["LI_GROSS"] = right(w)
    lo, hi = g["items_y"], g["summary_y"]
    if cols and lo is not None and hi is not None:
        hy2 = yc(W[desc_i]) + 1.5 * W[desc_i]["h"]
        for i, w in enumerate(W):
            if w["y"] < hy2 + 0.5 * w["h"] or w["y"] >= hi: continue
            t = w["text"]; xr = w["x"] / pw
            if is_amount(t) or re.fullmatch(r"\d+\s?%", t):
                lab = min(cols, key=lambda c: abs((w["x"] + w["w"]) - cols[c]))
                if re.fullmatch(r"\d+\s?%", t) and lab != "LI_VAT": continue
                if is_amount(t) and lab == "LI_VAT": continue
                if abs((w["x"] + w["w"]) - cols[lab]) < 0.06 * pw: pred[i] = L2I[lab]
            elif 0.125 <= xr < 0.375:
                pred[i] = L2I["LI_DESC"]
    tot = find(W, "Total", last=True)
    if tot is not None:
        am = [k for k in range(tot + 1, len(W)) if is_amount(W[k]["text"])]
        for k, lab in zip(am[:3], ("TOT_NET", "TOT_VAT", "TOT_GROSS")): pred[k] = L2I[lab]
    return decode_tags(doc_id, W, pred)
