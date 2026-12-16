"""Extracted-record schema, tagger-output decoding and the OCR+regex baseline."""
from __future__ import annotations
import re
from collections import defaultdict
from .labels import LABELS, L2I
from .textutil import is_amount, parse_amount, parse_date_tokens, clean_token


def text_lines(words):
    """Cluster OCR words into visual text lines by y-centre; returns lists of word indices."""
    order = sorted(range(len(words)), key=lambda i: words[i]["y"] + words[i]["h"] / 2)
    lines, cur = [], []
    for i in order:
        w = words[i]
        if cur:
            p = words[cur[-1]]
            if abs((w["y"] + w["h"] / 2) - (p["y"] + p["h"] / 2)) > 0.6 * max(w["h"], p["h"]):
                lines.append(cur); cur = []
        cur.append(i)
    if cur:
        lines.append(cur)
    return [sorted(l, key=lambda i: words[i]["x"]) for l in lines]


def new_record(doc_id):
    return {"doc_id": doc_id, "vendor": None, "recipient": None, "date": None, "invoice_id": None,
            "subtotal": None, "vat": None, "discount": None, "total": None, "lines": [],
            "conf": {}, "src": {}}


def _field_conf(words, probs, idxs):
    if not idxs:
        return {"tag": 0.0, "ocr": 0.0}
    return {"tag": float(min(probs[i] for i in idxs)) if probs is not None else 1.0,
            "ocr": float(min(words[i]["conf"] for i in idxs))}


def decode_tags(doc_id, words, pred, probs=None):
    """Turn per-word predicted label ids (+ max-probabilities) into a record."""
    rec = new_record(doc_id)
    pr = (lambda i: probs[i]) if probs is not None else (lambda i: 1.0)
    by = defaultdict(list)
    for i, l in enumerate(pred):
        by[LABELS[l]].append(i)

    def first_run(idxs):
        run = []
        for i in idxs:
            if run and i != run[-1] + 1 and i - run[-1] > 2:
                break
            run.append(i)
        return run

    for lab, key in (("VENDOR", "vendor"), ("RECIPIENT", "recipient")):
        run = first_run(by[lab])
        if run:
            rec[key] = " ".join(words[i]["text"] for i in run)
            rec["conf"][key] = _field_conf(words, probs, run); rec["src"][key] = [words[i]["id"] for i in run]
    if by["INVNO"]:
        i = max(by["INVNO"], key=pr)
        rec["invoice_id"] = words[i]["text"]; rec["conf"]["invoice_id"] = _field_conf(words, probs, [i]); rec["src"]["invoice_id"] = [words[i]["id"]]
    if by["DATE"]:
        run = first_run(by["DATE"])
        rec["date"] = parse_date_tokens([words[i]["text"] for i in run])
        rec["conf"]["date"] = _field_conf(words, probs, run); rec["src"]["date"] = [words[i]["id"] for i in run]

    def amt_field(lab, key, agg="best"):
        c = [(i, parse_amount(words[i]["text"])) for i in by[lab]]
        c = [(i, v) for i, v in c if v is not None]
        if not c:
            return
        if agg == "sum":
            rec[key] = sum(v for _, v in c)
            idxs = [i for i, _ in c]
        else:
            i, v = max(c, key=lambda t: pr(t[0]))
            rec[key] = abs(v) if key == "discount" else v
            idxs = [i]
        rec["conf"][key] = _field_conf(words, probs, idxs); rec["src"][key] = [words[i]["id"] for i in idxs]

    amt_field("SUBTOTAL", "subtotal"); amt_field("VAT", "vat", "sum")
    amt_field("DISCOUNT", "discount"); amt_field("TOTAL", "total")

    # ---- line items (reading order)
    rows, open_row, last_closed = [], None, None
    prev_label = None

    def mk():
        return {"desc_idx": [], "qty": None, "unit": None, "amount": None, "idx": []}

    for i, l in enumerate(pred):
        lab = LABELS[l]
        if not lab.startswith("LI_"):
            continue
        w = words[i]
        if lab == "LI_DESC":
            cont = (open_row is None and last_closed is not None and prev_label in ("LI_AMT", "LI_DESC_CONT")
                    and not w["text"][:1].isupper() and not w["text"][:1].isdigit())
            if cont:
                last_closed["desc_idx"].append(i); prev_label = "LI_DESC_CONT"; continue
            if open_row is None:
                open_row = mk(); rows.append(open_row)
            open_row["desc_idx"].append(i)
        else:
            if open_row is None:
                open_row = mk(); rows.append(open_row)
            open_row["idx"].append(i)
            if lab == "LI_QTY":
                v = re.sub(r"\D", "", w["text"]); open_row["qty"] = int(v) if v else None
            elif lab == "LI_UNIT":
                open_row["unit"] = parse_amount(w["text"])
            elif lab == "LI_AMT":
                open_row["amount"] = parse_amount(w["text"]); last_closed = open_row; open_row = None
        prev_label = lab
    for r in rows:
        if r["amount"] is None:
            continue
        idxs = r["desc_idx"] + r["idx"]
        rec["lines"].append({
            "desc": " ".join(words[i]["text"] for i in sorted(r["desc_idx"])).strip().rstrip(":,").strip(),
            "qty": r["qty"] if r["qty"] is not None else (1 if r["unit"] is None else None),
            "unit": r["unit"], "amount": r["amount"],
            "conf": _field_conf(words, probs, idxs), "src": [words[i]["id"] for i in idxs]})
    return rec


# ===================== OCR + regex baseline =====================
_A = r"(-?\d[\d.,'’]*[.,]\d{2})"
_ROW_T = re.compile(r"^(?P<d>.+?)\s+(?P<q>\d+)\s+" + _A + r"\s+" + _A + r"$")
_ROW_P = re.compile(r"^(?P<d>.+?):\s*(?P<q>\d+)\s*[×xX*]\s*(?:EUR\s*)?" + _A + r"\s*(?:EUR)?\s*=\s*(?:EUR\s*)?" + _A)
_ROW_P1 = re.compile(r"^For\s+(?P<d>.+?),\s+we\s+invoice\s+(?:EUR\s+)?" + _A)


def regex_extract(doc_id, ocr):
    words = ocr["words"]
    rec = new_record(doc_id)
    L = text_lines(words)
    T = [" ".join(words[i]["text"] for i in ln) for ln in L]
    for t in T:
        m = re.search(r"INV-\d{4}-\d{4}", t)
        if m:
            rec["invoice_id"] = m.group(0); break
    for t in T:
        m = re.search(r"Date:\s*(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", t)
        if m:
            rec["date"] = parse_date_tokens(list(m.groups())); break
    for k, t in enumerate(T):
        m = re.search(r"^(.*?)\s+(?:Invoice|Credit Note)\s+No\b", t)
        if m and m.group(1).strip():
            rec["vendor"] = m.group(1).strip(); break
    for k, t in enumerate(T):
        if t.lower().startswith("bill to") and k + 1 < len(T):
            rec["recipient"] = T[k + 1].strip(); break
    # line items
    table_layout = any(t.lower().startswith("description") for t in T)
    start = next((k for k, t in enumerate(T) if t.lower().startswith("description")), None)
    if start is None:
        start = next((k for k, t in enumerate(T) if t.startswith("For the services")), 0)
    last_item = start
    buf = []
    for k in range(start + 1, len(T)):
        t = T[k]
        m = _ROW_T.match(t) if table_layout else (_ROW_P.match(t) or _ROW_P1.match(t))
        if m:
            g = m.groupdict()
            if _ROW_P1.match(t) and not table_layout:
                rec["lines"].append({"desc": g["d"], "qty": 1, "unit": None, "amount": parse_amount(m.group(2)), "conf": {"tag": 1.0, "ocr": 1.0}, "src": []})
            else:
                desc = (" ".join(buf) + " " if (buf and not table_layout) else "") + g["d"]
                rec["lines"].append({"desc": desc.strip(), "qty": int(g["q"]), "unit": parse_amount(m.group(3)), "amount": parse_amount(m.group(4)), "conf": {"tag": 1.0, "ocr": 1.0}, "src": []})
            buf = []; last_item = k
        elif table_layout and rec["lines"] and k == last_item + 1 and not re.search(r"\d[.,]\d{2}", t) and "subtotal" not in t.lower() and not re.match(r"(Net prices|All prices|Plus|VAT|Statutory|The )", t):
            rec["lines"][-1]["desc"] += " " + t; last_item = k
        elif not table_layout and k > start and not re.search(r"(subtotal|statutory|vat|less|discount|total|rebate)", t, re.I):
            buf.append(t)
        if re.search(r"subtotal", t, re.I) and not m:
            break
    summ = T[last_item + 1:]
    def amts(t):
        return [parse_amount(w) for w in t.split() if is_amount(w)]
    for t in summ:
        a = amts(t)
        if not a:
            continue
        tl = t.lower()
        if "subtotal" in tl and rec["subtotal"] is None:
            rec["subtotal"] = a[0]
        elif re.search(r"\btotal\b", tl) and "subtotal" not in tl:
            rec["total"] = a[-1]
        elif re.search(r"(discount|rebate|adjustment|less)", tl):
            rec["discount"] = abs(a[0] if len(a) == 1 else a[-1]) if not (len(a) > 1) else abs(a[-1])
        elif "vat" in tl:
            rec["vat"] = (rec["vat"] or 0) + a[0]
    for k in ("vendor", "recipient", "invoice_id", "date", "subtotal", "vat", "discount", "total"):
        if rec[k] is not None:
            rec["conf"][k] = {"tag": 1.0, "ocr": 1.0}
    return rec
