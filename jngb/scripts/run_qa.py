"""Experiments 2-5: router, retrieval ablation, structured systems (S0, S2+calc, S3, S3-conf, S4),
error propagation, validation analysis and the controlled corruption sweep."""
import gzip, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jngbrag.config import PROC, RESULTS
from jngbrag.pipeline import *
from jngbrag.validate import validate
from jngbrag.risk import has_error
from jngbrag.retrieval import HybridIndex, record_chunks, ocr_chunks, load_cache, save_cache
from jngbrag.records import text_lines
from jngbrag.labels import load_ocr
from jngbrag.inject import KINDS

PRED = sys.argv[1] if len(sys.argv) > 1 else "tagger_layoutlmv3"
RATES, SEEDS = [0.05, 0.10, 0.20, 0.30], [0, 1, 2]
PRED_DIR = RESULTS / "predictions"; PRED_DIR.mkdir(parents=True, exist_ok=True)
log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
t_start = time.time()
load_cache()
P, pred, gold, folds = load_world(PRED)
ids = sorted(P)
T = build_test(P); Rtrain = build_router_train(P)
json.dump(T, open(PROC / "questions_test.json", "w"), indent=1); json.dump(Rtrain, open(PROC / "questions_router_train.json", "w"), indent=1)
V = sorted({p.vendor for p in P.values()}); Rc = sorted({p.recipient for p in P.values()})
log(f"{len(T)} test questions ({sum(q['answerable'] for q in T)} answerable); {len(Rtrain)} router-training questions")

# ---------------- router ----------------
router = Router("dense", V, Rc).fit(Rtrain)
intents = router.predict_many([q["question"] for q in T])
acc = np.mean([i[0] == q["intent"] for i, q in zip(intents, T)])
conf = Counter((q["intent"], i[0]) for q, i in zip(T, intents))
router_report = {"accuracy_heldout_phrasings": float(acc), "confusion": {f"{a}->{b}": n for (a, b), n in sorted(conf.items())}}
log(f"router accuracy on held-out phrasings: {acc:.3f}")

gold_col, ext_col = Collection(gold, "gold"), Collection(pred, "extracted")
gold_totals = {d: r["total"] for d, r in gold.items()}
pool = sorted({r["vendor"] for r in pred.values() if r["vendor"]})

# ---------------- natural condition ----------------
t0 = time.time(); r0 = run_questions(gold_col, T, intents); t_s0 = time.time() - t0
t0 = time.time(); r3 = run_questions(ext_col, T, intents, use_guard=True); t_s3 = time.time() - t0
idx_rec = HybridIndex(record_chunks(pred))
t0 = time.time(); r2c = run_questions(ext_col, T, intents, index=idx_rec); t_s2c = time.time() - t0
log("training cross-fitted risk models")
rm = train_risk(P, pred, folds)
import joblib
from jngbrag.config import CKPT, EMBED_MODEL
CKPT.mkdir(exist_ok=True)
joblib.dump({f"fold{k[0]}_{k[1]}": m for k, m in rm.models.items()}, CKPT / "risk_models_gradient_boosting.joblib")
joblib.dump({"classifier": router.clf, "classes": list(router.clf.classes_), "embedding_model": EMBED_MODEL, "note": "logistic regression over bge-small embeddings of entity-masked questions"}, CKPT / "router_logreg.joblib")
attach_risk(r3, T, pred, rm, folds)
rows = {"S0": score_all(T, r0, "S0", "natural"), "S2+calc": score_all(T, r2c, "S2+calc", "natural"), "S3": score_all(T, r3, "S3", "natural")}
natural = {s: {"overall": summarize(rw), "by_intent": summarize(rw, lambda r: r["intent"]), "by_type": summarize(rw, lambda r: r["type"]),
               "by_evidence_size": summarize([r for r in rw if r["answerable"]], lambda r: r["evidence_size"])} for s, rw in rows.items()}
s0_ok = {r["qid"] for r in rows["S0"] if r["answer_ok"]}
router_ok = {q["qid"] for q, i in zip(T, intents) if i[0] == q["intent"]}
natural["S3-conf"] = {"selective": selective(rows["S3"], "risk_conf", s0_ok), "selective_all_questions": selective(rows["S3"], "risk_conf")}
natural["S4"] = {"selective": selective(rows["S3"], "risk_full", s0_ok), "selective_all_questions": selective(rows["S3"], "risk_full")}
natural["router_correct_subset"] = {s: {"n": len([r for r in rw if r["qid"] in router_ok]), **{k: v for k, v in summarize([r for r in rw if r["qid"] in router_ok]).items() if k in ("n_answerable", "answer_accuracy", "primary_accuracy")}} for s, rw in rows.items()}
natural["s0_correct_pool_size"] = len(s0_ok)
natural["S3"]["omission_guard"] = guard_eval(T, r3)
natural["S3"]["error_decomposition_sum_questions"] = decomposition(T, r3, gold_totals, {d: r["total"] for d, r in pred.items()})
natural["S2+calc"]["error_decomposition_sum_questions"] = decomposition(T, r2c, gold_totals, {d: r["total"] for d, r in pred.items()})
natural["latency_seconds_per_question"] = {"S0": t_s0 / len(T), "S3": t_s3 / len(T), "S2+calc": t_s2c / len(T)}
log(f"natural: " + ", ".join(f"{s} primary={natural[s]['overall']['primary_accuracy']:.3f}" for s in ("S0", "S2+calc", "S3")))

with gzip.open(PRED_DIR / "natural_structured.jsonl.gz", "wt") as f:
    for sysname, rs in (("S0", r0), ("S2+calc", r2c), ("S3", r3)):
        for q, r in zip(T, rs):
            f.write(json.dumps({"system": sysname, "qid": q["qid"], "question": q["question"], "gold_answer": q["answer"], "gold_evidence": q["evidence"],
                                "pred_answer": r["answer"], "pred_evidence": r["evidence"], "abstain": r["abstain"], "reason": r["reason"],
                                "intent_pred": r["intent_pred"], "retrieved": r["retrieved"], "risk_conf": r.get("risk_conf"), "risk_full": r.get("risk_full"),
                                "omission_guard": r.get("guard")}) + "\n")

# ---------------- retrieval ablation (invoice-level recall of gold evidence) ----------------
def retr_eval(index, modes=("bm25", "dense", "hybrid")):
    out = {}
    for m in modes:
        rec5, comp, rec1, n1 = [], [], [], 0
        for q in T:
            if not q["answerable"] or not q["evidence"]: continue
            got = [d for d, _ in index.search(q["question"], k=5, mode=m)]
            g = set(q["evidence"]); rec5.append(len(g & set(got)) / len(g)); comp.append(g <= set(got))
            if q["intent"] == "lookup": rec1.append(q["evidence"][0] == (got[0] if got else None))
        out[m] = {"recall@5": float(np.mean(rec5)), "complete_evidence_rate@5": float(np.mean(comp)),
                  "lookup_recall@1": float(np.mean(rec1)) if rec1 else None}
    return out
ocr_text = {d: [" ".join(w["text"] for w in [load_ocr(d)["words"][i] for i in ln]) for ln in text_lines(load_ocr(d)["words"])] for d in ids}
idx_ocr = HybridIndex(ocr_chunks(ocr_text))
retrieval = {"S2_records": retr_eval(idx_rec), "S1_ocr_text": retr_eval(idx_ocr)}
# by evidence size stratum for the hybrid S2 index
strata = {}
for s_name in ("n<5", "n=5", "n>5"):
    qs = [q for q in T if q["answerable"] and q["evidence"] and q["intent"] in ("filter", "aggregate", "compare", "validate") and STRATA(q["n_evidence"]) == s_name]
    comp = [set(q["evidence"]) <= {d for d, _ in idx_rec.search(q["question"], k=5)} for q in qs]
    strata[s_name] = {"n_questions": len(qs), "complete_evidence_rate@5": float(np.mean(comp)) if comp else None}
retrieval["S2_hybrid_by_evidence_size"] = strata
log("retrieval: " + json.dumps({k: {m: round(v['recall@5'], 3) for m, v in d.items()} for k, d in retrieval.items() if k in ('S2_records', 'S1_ocr_text')}))

# ---------------- invoice-level validation analysis (RQ3) ----------------
def invoice_analysis(recs):
    y = np.array([has_error(recs[d], P[d]) for d in ids], dtype=int)
    printed_bad = np.array([P[d].meta["consistency"] != "correct" for d in ids])
    val_fail = np.array([not validate(recs[d])["consistent"] for d in ids])
    pc = np.array([rm.p_error(folds[d], "conf", recs[d]) for d in ids]); pf = np.array([rm.p_error(folds[d], "full", recs[d]) for d in ids])
    def det(p, mask=None):
        m = np.ones(len(ids), bool) if mask is None else mask
        if len(set(y[m])) < 2: return None
        return {"auroc": float(roc_auc_score(y[m], p[m])), "pr_auc": float(average_precision_score(y[m], p[m])), "n": int(m.sum()), "n_errors": int(y[m].sum())}
    tp = int((val_fail & printed_bad).sum()); fp = int((val_fail & ~printed_bad).sum()); fn = int((~val_fail & printed_bad).sum())
    return {"n_invoices": len(ids), "n_record_errors": int(y.sum()), "n_printed_inconsistent": int(printed_bad.sum()),
            "validation_flags_printed_inconsistency": {"precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None, "tp": tp, "fp": fp, "fn": fn},
            "error_detection_all": {"conf_only": det(pc), "validation_aware": det(pf)},
            "error_detection_printed_inconsistent_only": {"conf_only": det(pc, printed_bad), "validation_aware": det(pf, printed_bad)},
            "error_detection_printed_consistent_only": {"conf_only": det(pc, ~printed_bad), "validation_aware": det(pf, ~printed_bad)},
            "false_alarm_rate_on_correct_extraction_printed_inconsistent@p>0.5": {
                "conf_only": float(np.mean(pc[(y == 0) & printed_bad] > 0.5)) if ((y == 0) & printed_bad).any() else None,
                "validation_aware": float(np.mean(pf[(y == 0) & printed_bad] > 0.5)) if ((y == 0) & printed_bad).any() else None}}
validation = {"natural": invoice_analysis(pred)}
log("validation (natural): " + json.dumps(validation["natural"]["error_detection_all"]))

# ---------------- corruption sweep ----------------
sweep = []
gz = gzip.open(PRED_DIR / "sweep_S3.jsonl.gz", "wt")
conds = [(k, r, s) for k in KINDS + ["mixed"] for r in RATES for s in SEEDS]
for n, (kind, rate, seed) in enumerate(conds, 1):
    rc, info = inject(pred, rate, kind, seed, pool)
    col = Collection(rc, f"{kind}-{rate}-{seed}")
    res = run_questions(col, T, intents, use_guard=True); attach_risk(res, T, rc, rm, folds)
    rw = score_all(T, res, "S3", f"{kind}@{rate}#{seed}")
    entry = {"kind": kind, "rate": rate, "seed": seed, "realized_rate": len(info) / len(ids), "S3": summarize(rw),
             "S3_by_intent": summarize(rw, lambda r: r["intent"]),
             "S3-conf": selective(rw, "risk_conf", s0_ok), "S4": selective(rw, "risk_full", s0_ok),
             "S3-conf_all_questions": selective(rw, "risk_conf"), "S4_all_questions": selective(rw, "risk_full"),
             "omission_guard": guard_eval(T, res),
             "decomposition": decomposition(T, res, gold_totals, {d: r["total"] for d, r in rc.items()})}
    if seed == 0:
        idx_c = HybridIndex(record_chunks(rc))
        r2 = run_questions(col, T, intents, index=idx_c)
        entry["S2+calc"] = summarize(score_all(T, r2, "S2+calc", f"{kind}@{rate}#{seed}"))
        entry["S2+calc_by_intent"] = summarize(score_all(T, r2, "S2+calc", "x"), lambda r: r["intent"])
    if seed == 0 and kind in ("mixed", "amount"):
        entry["invoice_validation"] = invoice_analysis(rc)
    sweep.append(entry)
    for q, r in zip(T, res):
        gz.write(json.dumps({"cond": f"{kind}@{rate}#{seed}", "qid": q["qid"], "pred_answer": r["answer"], "pred_evidence": r["evidence"], "abstain": r["abstain"],
                             "risk_conf": r.get("risk_conf"), "risk_full": r.get("risk_full"), "omission_guard": r.get("guard")}) + "\n")
    if n % 6 == 0: log(f"sweep {n}/{len(conds)}")
gz.close()
# zero-corruption reference
json.dump({"router": router_report, "natural": natural, "retrieval": retrieval, "validation": validation, "sweep": sweep,
           "runtime_seconds": time.time() - t_start}, open(RESULTS / "qa_results.json", "w"), indent=1, default=float)
save_cache(); log("done; wrote results/qa_results.json")
