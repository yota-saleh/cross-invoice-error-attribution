"""Question scoring, aggregation and risk-coverage utilities."""
from __future__ import annotations
import numpy as np
from collections import defaultdict
from .textutil import norm_text, parse_amount

import re
from rapidfuzz import fuzz


def alnum_(x): return re.sub(r"[^A-Z0-9]", "", str(x).upper())


def seller_match(a: str, g: str) -> bool:
    """Seller names are matched leniently (OCR noise, abbreviations): token-set fuzzy ratio >= 85 on normalised strings."""
    na, ng = norm_text(a), norm_text(g)
    return bool(na) and bool(ng) and (na == ng or fuzz.token_set_ratio(na, ng) >= 85)


STRATA = lambda n: "n<5" if n < 5 else ("n=5" if n == 5 else "n>5")


def answer_ok(q, res) -> bool:
    gold = q["answer"]
    if gold == "ABSTAIN":
        return bool(res["abstain"])
    if res["abstain"] or res["answer"] is None:
        return False
    a, at = res["answer"], q["answer_type"]
    try:
        if at == "idset": return sorted(alnum_(x) for x in a) == sorted(alnum_(x) for x in gold)
        if at == "text": return norm_text(str(a)) == norm_text(str(gold))
        if at == "seller": return seller_match(str(a), str(gold))
        if at == "yesno": return str(a).lower() == gold
        if at in ("money", "count"): return int(a) == int(gold)
        if at == "date": return str(a) == gold
    except Exception:
        return False
    return a == gold


def evidence_prf(q, res):
    g, p = set(q["evidence"]), set(res.get("evidence") or [])
    if not g:
        return None
    tp = len(g & p)
    pr = tp / len(p) if p else 0.0; rc = tp / len(g)
    return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0), g == p


def score(q, res):
    ok = answer_ok(q, res)
    row = {"qid": q["qid"], "type": q["type"], "intent": q["intent"], "answerable": q["answerable"],
           "abstain": bool(res["abstain"]), "answer_ok": ok, "n_evidence": q.get("n_evidence", 0)}
    if q["answerable"]:
        e = evidence_prf(q, res)
        pr, rc, f1, ex = e if e else (0.0, 0.0, 0.0, False)
        row.update(ev_precision=pr, ev_recall=rc, ev_f1=f1, ev_exact=bool(ex) and not res["abstain"],
                   primary=bool(ok and ex and not res["abstain"]),
                   right_answer_wrong_evidence=bool(ok and not (ex and not res["abstain"])))
        if q["answer_type"] == "money":
            row["money_q"] = True; row["within5"] = False
            if not res["abstain"] and res["answer"] is not None:
                try:
                    row["abs_err"] = abs(int(res["answer"]) - int(q["answer"]))
                    row["within5"] = bool(row["abs_err"] <= 0.05 * abs(int(q["answer"])))
                except Exception: pass
    else:
        row.update(correct_abstention=bool(res["abstain"]))
    return row


def sum_decomposition(q, res, gold_vals: dict, pred_vals: dict):
    """Exact split of the error of a returned sum:
    returned sum - gold sum = wrong values on shared records + extra records - omitted records.
    A selected record whose value is missing contributes 0, exactly as SQL SUM ignores NULL."""
    G, P = set(q["evidence"]), set(res.get("evidence") or [])
    pv = lambda i: pred_vals.get(i) or 0
    gv = lambda i: gold_vals.get(i) or 0
    wrong = sum(pv(i) - gv(i) for i in (G & P))
    extra = sum(pv(i) for i in (P - G))
    omitted = sum(gv(i) for i in (G - P))
    total = wrong + extra - omitted
    actual = int(res["answer"]) - int(q["answer"])
    return {"wrong_values": wrong, "extra_records": extra, "omitted_records": -omitted,
            "total_signed_error": total, "identity_ok": total == actual}


def summarize(rows, by=None):
    """Aggregate per-question rows. by: key function over rows."""
    def agg(rs):
        a = [r for r in rs if r["answerable"]]; u = [r for r in rs if not r["answerable"]]
        d = {"n": len(rs), "n_answerable": len(a), "n_unanswerable": len(u)}
        if a:
            d.update(answer_accuracy=np.mean([r["answer_ok"] for r in a]), primary_accuracy=np.mean([r["primary"] for r in a]),
                     ev_precision=np.mean([r["ev_precision"] for r in a]), ev_recall=np.mean([r["ev_recall"] for r in a]),
                     ev_f1=np.mean([r["ev_f1"] for r in a]), right_answer_wrong_evidence=np.mean([r["right_answer_wrong_evidence"] for r in a]),
                     abstain_rate_answerable=np.mean([r["abstain"] for r in a]))
            mq = [r for r in a if r.get("money_q")]
            if mq: d["money_within_5pct"] = float(np.mean([r["within5"] for r in mq])); d["n_money_questions"] = len(mq)
            ae = [r["abs_err"] for r in a if "abs_err" in r]
            if ae: d.update(mean_abs_err_eur=float(np.mean(ae)) / 100, median_abs_err_eur=float(np.median(ae)) / 100, n_money_answered=len(ae))
        if u:
            d["correct_abstention_rate"] = np.mean([r["correct_abstention"] for r in u])
        return d
    if by is None:
        return agg(rows)
    g = defaultdict(list)
    for r in rows: g[by(r)].append(r)
    return {k: agg(v) for k, v in sorted(g.items())}


def risk_coverage(rows_with_risk, covs=(1.0, 0.9, 0.8, 0.7, 0.5)):
    """rows_with_risk: list of (risk, is_wrong, answered).  Sort answered questions by risk ascending,
    answer the safest fraction `c`, report error rate among answered.  Returns dict + AURC."""
    ans = [(r, w) for r, w, a in rows_with_risk if a]
    ans.sort(key=lambda t: t[0])
    n = len(ans)
    wrong = np.array([w for _, w in ans], dtype=float)
    out = {}
    for c in covs:
        m = max(1, int(round(c * n)))
        out[f"selective_risk@{int(c * 100)}"] = float(wrong[:m].mean())
    cum = np.cumsum(wrong) / (np.arange(n) + 1)
    out["aurc"] = float(cum.mean())
    out["n_answered"] = n
    return out
