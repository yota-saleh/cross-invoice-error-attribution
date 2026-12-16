"""End-to-end structured pipeline and experiment conditions (Cruz & Castelli)."""
from __future__ import annotations
import json
from collections import defaultdict
import numpy as np

from .config import PROC, TOP_K
from .data import load_docs, doc_to_record
from .store import Collection
from .qa import parse, execute
from .risk import RiskModels
from .evaluate import score, summarize, risk_coverage, sum_decomposition, STRATA
from .inject import inject


def load_world(pred_name="tagger_layoutlmv3"):
    docs = load_docs(); pred = json.load(open(PROC / f"records_{pred_name}.json")); pred = {k: v for k, v in pred.items() if k in docs}
    gold = {d: doc_to_record(x) for d, x in docs.items()}
    folds = json.load(open(PROC / "folds.json"))
    return docs, pred, gold, folds


def guard_flag(col: Collection, p: dict) -> bool:
    """Omission guard: a period/seller query while some receipt has an unresolved date (or no seller identity)."""
    if p["intent"] not in ("filter", "aggregate", "compare") or not (p.get("periods") or p.get("sellers")): return False
    if p.get("periods") and col.db.execute("SELECT COUNT(*) FROM invoices WHERE date IS NULL").fetchone()[0] > 0: return True
    return False


def run_questions(col: Collection, T, intents, index=None, k=TOP_K, use_guard=False):
    out = []
    for q, (it, conf) in zip(T, intents):
        p = parse(q["question"], col, it); cand = retrieved = None
        if index is not None:
            retrieved = [d for d, _ in index.search(q["question"], k=k)]; cand = retrieved
        res = execute(col, p, cand)
        res["intent_pred"] = it; res["router_conf"] = conf; res["retrieved"] = retrieved; res["guard"] = guard_flag(col, p) if use_guard else False
        res["parse"] = {k_: v for k_, v in p.items() if k_ in ("inv_no", "op", "field", "threshold", "date")} | {"periods": [x["label"] for x in p["periods"]], "sellers": p["sellers"]}
        out.append(res)
    return out


def train_risk(docs, recs_pred, folds, seeds=(100, 101, 102), rate=0.3):
    pool = sorted({r["company"] for r in recs_pred.values() if r["company"]})
    rm = RiskModels(); allrecs, alldocs, owner = {}, {}, {}
    for d, r in recs_pred.items(): allrecs[d] = r; alldocs[d] = docs[d]; owner[d] = d
    for s in seeds:
        inj, _ = inject(recs_pred, rate, "mixed", s, pool)
        for d, r in inj.items(): key = f"{d}#{s}"; allrecs[key] = r; alldocs[key] = docs[d]; owner[key] = d
    for f in sorted(set(folds.values())):
        tr = [k for k, d in owner.items() if folds[d] != f]
        for kind in ("conf", "full"): rm.fit(f, kind, allrecs, alldocs, tr)
    return rm


def attach_risk(rows_res, recs, rm: RiskModels, folds):
    cache = {}
    def pe(d, kind):
        if (d, kind) not in cache: cache[(d, kind)] = rm.p_error(folds[d], kind, recs[d])
        return cache[(d, kind)]
    for res in rows_res:
        ev = res.get("evidence") or []
        for kind in ("conf", "full"):
            res[f"risk_{kind}"] = float(1 - np.prod([1 - pe(d, kind) for d in ev])) if ev else 0.0


def score_all(T, results, system, condition):
    rows = []
    for q, r in zip(T, results):
        row = score(q, r); row.update(system=system, condition=condition, evidence_size=STRATA(q.get("n_evidence", 0)),
                                       risk_conf=r.get("risk_conf"), risk_full=r.get("risk_full"), guard=r.get("guard", False)); rows.append(row)
    return rows


def selective(rows, risk_key, keep=None):
    pts = [(r[risk_key], int(not r["answer_ok"]) if r["answerable"] else int(not r["correct_abstention"]), not r["abstain"]) for r in rows if keep is None or r["qid"] in keep]
    return risk_coverage(pts)


def guard_eval(T, results):
    tp = fp = fn = tn = 0
    for q, r in zip(T, results):
        if q["intent"] not in ("filter", "aggregate", "compare") or not q["answerable"]: continue
        omitted = bool(set(q["evidence"]) - set(r.get("evidence") or [])); g = bool(r.get("guard"))
        tp += g and omitted; fp += g and not omitted; fn += (not g) and omitted; tn += (not g) and not omitted
    return {"warnings": int(tp + fp), "omissions": int(tp + fn), "caught": int(tp), "false_warnings": int(fp),
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None}


SUM_TYPES = ("aggregate:sum", "aggregate:sum_period")


def decomposition(T, results, gold_vals, pred_vals):
    """Decompose the monetary error of sum questions for which the system actually returned a sum.
    Abstentions, non-numeric outputs (e.g. invoice lists from the filter route) and outputs whose error
    does not satisfy the sum identity (e.g. a count or average returned for a sum question) are counted
    and excluded, so every decomposed row satisfies: returned - gold = wrong + extra - omitted."""
    comp = defaultdict(list)
    excl = {"abstained": 0, "non_numeric_output": 0, "not_a_sum": 0}
    for q, r in zip(T, results):
        if q["type"] not in SUM_TYPES or not q["answerable"]:
            continue
        if r["abstain"]:
            excl["abstained"] += 1; continue
        a = r.get("answer")
        if a is None or isinstance(a, (list, tuple, set, dict, str, bool)):
            excl["non_numeric_output"] += 1; continue
        d = sum_decomposition(q, r, gold_vals, pred_vals)
        if not d.pop("identity_ok"):
            excl["not_a_sum"] += 1; continue
        for k, v in d.items():
            comp[k].append(v)
    n = len(comp["total_signed_error"])
    out = {"n": n, **{f"n_excluded_{k}": v for k, v in excl.items()}}
    if n:
        out.update({f"mean_{k}_eur": float(np.mean(v)) / 100 for k, v in comp.items()})
        out.update({f"mean_abs_{k}_eur": float(np.mean(np.abs(v))) / 100 for k, v in comp.items()})
    return out


