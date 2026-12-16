"""End-to-end structured pipeline and experiment conditions."""
from __future__ import annotations
import gzip, json, time
from collections import defaultdict
import numpy as np

from .config import PROC, RESULTS, TOP_K
from .data import load_printed, load_ground_truth
from .validate import printed_to_record, validate
from .store import Collection
from .qa import Router, parse, execute
from .questions import build_test, build_router_train
from .retrieval import HybridIndex, record_chunks, ocr_chunks, load_cache, save_cache
from .risk import RiskModels, has_error
from .evaluate import score, summarize, risk_coverage, sum_decomposition, STRATA
from .inject import inject, KINDS


def load_world(pred_name="tagger_layoutlmv3"):
    P = load_printed()
    pred = json.load(open(PROC / f"records_{pred_name}.json"))
    gold = {d: printed_to_record(p) for d, p in P.items()}
    folds = json.load(open(PROC / "folds.json"))
    return P, pred, gold, folds


def guard_flag(col: Collection, p: dict) -> bool:
    """Omission guard: some invoice could plausibly belong to the query but has an unresolved vendor or date."""
    if p["intent"] not in ("filter", "aggregate", "compare", "validate") or (p["intent"] == "validate" and p["ids"]):
        return False
    cur = col.db.cursor()
    vs = p["vendors"][:2] if p["intent"] == "compare" else ([p["vendor"]] if p.get("vendor") else [])
    s, e = p.get("start"), p.get("end")
    q = "SELECT COUNT(*) FROM invoices WHERE "
    conds = []
    if vs:
        for v in vs:
            conds.append(("(vendor=? AND date IS NULL)", [v]))
        if s:
            conds.append(("(vendor IS NULL AND (date IS NULL OR (date>=? AND date<=?)))", [s, e]))
        else:
            conds.append(("(vendor IS NULL)", []))
    elif s:
        conds.append(("(date IS NULL)", []))
    for c, a in conds:
        if cur.execute(q + c, a).fetchone()[0] > 0:
            return True
    return False


def run_questions(col: Collection, T, intents, index: HybridIndex | None = None, k=TOP_K, use_guard=False):
    """Run questions through router->parser->executor.  If `index` is given the executor is restricted to the
    top-k retrieved invoices (S2+calc)."""
    out = []
    for q, (it, conf) in zip(T, intents):
        p = parse(q["question"], col, it)
        cand, retrieved = None, None
        if index is not None:
            retrieved = [d for d, _ in index.search(q["question"], k=k)]
            cand = retrieved
        res = execute(col, p, cand)
        res["intent_pred"] = it; res["router_conf"] = conf; res["retrieved"] = retrieved
        res["guard"] = guard_flag(col, p) if use_guard else False
        res["parse"] = {k_: v for k_, v in p.items() if k_ in ("ids", "vendor", "period", "op", "field", "threshold")}
        out.append(res)
    return out


def train_risk(P, recs_pred, folds, seeds=(100, 101, 102), rate=0.3):
    """Cross-fitted risk models.  Training data: natural OOF records + silent-corruption (mixed, 30%) copies."""
    pool = sorted({r["vendor"] for r in recs_pred.values() if r["vendor"]})
    rm = RiskModels()
    allrecs, allprinted, owner = {}, {}, {}
    for d, r in recs_pred.items():
        allrecs[d] = r; allprinted[d] = P[d]; owner[d] = d
    for s in seeds:
        inj, _ = inject(recs_pred, rate, "mixed", s, pool)
        for d, r in inj.items():
            key = f"{d}#{s}"; allrecs[key] = r; allprinted[key] = P[d]; owner[key] = d
    for f in sorted(set(folds.values())):
        tr = [k for k, d in owner.items() if folds[d] != f]
        for kind in ("conf", "full"):
            rm.fit(f, kind, allrecs, allprinted, tr)
    return rm


def attach_risk(rows_res, T, recs, rm: RiskModels, folds):
    """Question-level risk = P(any evidence invoice record is erroneous) = 1 - prod(1 - p_i)."""
    cache = {}
    def pe(d, kind):
        k = (d, kind)
        if k not in cache:
            cache[k] = rm.p_error(folds[d], kind, recs[d])
        return cache[k]
    for res in rows_res:
        ev = res.get("evidence") or []
        for kind in ("conf", "full"):
            res[f"risk_{kind}"] = float(1 - np.prod([1 - pe(d, kind) for d in ev])) if ev else 0.0


def score_all(T, results, system, condition):
    rows = []
    for q, r in zip(T, results):
        row = score(q, r); row.update(system=system, condition=condition, evidence_size=STRATA(q.get("n_evidence", 0)),
                                       risk_conf=r.get("risk_conf"), risk_full=r.get("risk_full"), guard=r.get("guard", False))
        rows.append(row)
    return rows


def selective(rows, risk_key, keep=None):
    """Selective risk.  `keep` (set of qids) restricts the pool, e.g. to questions the gold-record system S0
    answers correctly, so the remaining errors are attributable to extraction/corruption, not to the router."""
    pts = [(r[risk_key], int(not r["answer_ok"]) if r["answerable"] else int(not r["correct_abstention"]), not r["abstain"])
           for r in rows if keep is None or r["qid"] in keep]
    return risk_coverage(pts)


def guard_eval(T, results):
    """Omission warnings vs real omissions (gold evidence not covered by the answer's evidence)."""
    tp = fp = fn = tn = 0
    for q, r in zip(T, results):
        if q["intent"] not in ("filter", "aggregate", "compare") or not q["answerable"]:
            continue
        omitted = bool(set(q["evidence"]) - set(r.get("evidence") or []))
        g = bool(r.get("guard"))
        tp += g and omitted; fp += g and not omitted; fn += (not g) and omitted; tn += (not g) and not omitted
    prec = tp / (tp + fp) if tp + fp else None; rec = tp / (tp + fn) if tp + fn else None
    return {"warnings": int(tp + fp), "omissions": int(tp + fn), "caught": int(tp), "false_warnings": int(fp), "precision": prec, "recall": rec}


SUM_TYPES = ("aggregate:sum",)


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


