"""Experiment 6: top-k RAG baselines with a local LLM (Qwen2.5-1.5B-Instruct, CPU, greedy).
S1 = OCR-text chunks, S2 = extracted-record chunks.  Run on a stratified subset because CPU generation is slow;
S0 / S2+calc / S3 are re-scored on the SAME subset for a like-for-like table."""
import json, random, sys, time, gzip
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jngbrag.config import PROC, RESULTS
from jngbrag.pipeline import *
from jngbrag.retrieval import HybridIndex, record_chunks, ocr_chunks, load_cache, save_cache
from jngbrag.records import text_lines
from jngbrag.labels import load_ocr
from jngbrag.qa import Router, parse
from jngbrag import llm, rag

N_SUB = int(sys.argv[1]) if len(sys.argv) > 1 else 120
log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
load_cache()
P, pred, gold, folds = load_world("tagger_layoutlmv3"); ids = sorted(P)
T = json.load(open(PROC / "questions_test.json")); Rtrain = json.load(open(PROC / "questions_router_train.json"))
V = sorted({p.vendor for p in P.values()}); Rc = sorted({p.recipient for p in P.values()})
router = Router("dense", V, Rc).fit(Rtrain); intents_all = router.predict_many([q["question"] for q in T])

# stratified subset: proportional by question type, at least 2 per type
rng = random.Random(2026); by = defaultdict(list)
for i, q in enumerate(T): by[q["type"] if q["answerable"] else "unanswerable"].append(i)
sub = []
for k, v in by.items():
    n = max(2, round(N_SUB * len(v) / len(T))); sub += rng.sample(v, min(n, len(v)))
sub = sorted(sub); Ts = [T[i] for i in sub]; intents = [intents_all[i] for i in sub]
log(f"subset: {len(Ts)} questions")

ext_col, gold_col = Collection(pred, "extracted"), Collection(gold, "gold")
idx_rec = HybridIndex(record_chunks(pred))
ocr_text = {}
for d in ids:
    o = load_ocr(d); ls = [" ".join(o["words"][i]["text"] for i in ln) for ln in text_lines(o["words"])]
    ocr_text[d] = [l for l in ls if not l.startswith(("Bank:", "Payment terms", "Thank you"))]
idx_ocr = HybridIndex(ocr_chunks(ocr_text))

def run_llm(name, index, ctx_fn):
    out, lat, ptoks = [], [], []
    for n, (q, (it, conf)) in enumerate(zip(Ts, intents), 1):
        p = parse(q["question"], ext_col, it); at = rag.expected_type(p)
        top = [d for d, _ in index.search(q["question"], k=5)]
        text, meta = llm.generate(rag.SYSTEM, rag.build_prompt("\n".join(ctx_fn(d) for d in top), q["question"], at), max_new_tokens=256)
        res = rag.parse_output(text, at); res.update(reason=None, retrieved=top, intent_pred=it, guard=False)
        out.append(res); lat.append(meta["seconds"]); ptoks.append(meta["prompt_tokens"])
        if n % 10 == 0: log(f"{name} {n}/{len(Ts)}  mean {np.mean(lat):.1f}s/q  mean prompt {np.mean(ptoks):.0f} tok")
    return out, {"mean_seconds_per_question": float(np.mean(lat)), "p95_seconds": float(np.percentile(lat, 95)), "mean_prompt_tokens": float(np.mean(ptoks))}

results = {}
for name, index, ctx in (("S2", idx_rec, lambda d: rag.record_context(pred[d])), ("S1", idx_ocr, lambda d: f"[{d}] " + " / ".join(ocr_text[d]))):
    res, lat = run_llm(name, index, ctx)
    rows = score_all(Ts, res, name, "natural")
    cited = float(np.mean([bool(r["evidence"]) for r, q in zip(res, Ts) if q["answerable"] and not r["abstain"]])) if res else 0.0
    results[name] = {"overall": summarize(rows), "by_intent": summarize(rows, lambda r: r["intent"]), "citation_rate_when_answering": cited,
                     "parse_abstain_rate": float(np.mean([r["abstain"] for r in res])), "latency": lat}
    with gzip.open(RESULTS / "predictions" / f"natural_{name}_llm_subset.jsonl.gz", "wt") as f:
        for q, r in zip(Ts, res):
            f.write(json.dumps({"system": name, "qid": q["qid"], "question": q["question"], "gold_answer": q["answer"], "gold_evidence": q["evidence"],
                                "pred_answer": r["answer"], "pred_evidence": r["evidence"], "abstain": r["abstain"], "retrieved": r["retrieved"], "raw_output": r["raw"]}) + "\n")
# same-subset structured systems
r0 = run_questions(gold_col, Ts, intents); r3 = run_questions(ext_col, Ts, intents); r2c = run_questions(ext_col, Ts, intents, index=idx_rec)
for name, res in (("S0", r0), ("S2+calc", r2c), ("S3", r3)):
    rows = score_all(Ts, res, name, "natural"); results[name] = {"overall": summarize(rows), "by_intent": summarize(rows, lambda r: r["intent"])}
results["_subset"] = {"n": len(Ts), "qids": [q["qid"] for q in Ts]}
json.dump(results, open(RESULTS / "llm_baselines.json", "w"), indent=1, default=float); save_cache()
log("done: " + ", ".join(f"{k} primary={v['overall']['primary_accuracy']:.3f}" for k, v in results.items() if k != "_subset"))
