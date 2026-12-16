"""Ablation: does the top-k baseline (S2+calc) improve when chunk text contains month/quarter/year words?"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jngbrag.config import PROC, RESULTS
from jngbrag.pipeline import *
from jngbrag.retrieval import HybridIndex, record_chunks, enrich_dates, load_cache, save_cache
from jngbrag.qa import Router
load_cache()
P, pred, gold, folds = load_world("tagger_layoutlmv3")
T = json.load(open(PROC / "questions_test.json")); Rtrain = json.load(open(PROC / "questions_router_train.json"))
V = sorted({p.vendor for p in P.values()}); Rc = sorted({p.recipient for p in P.values()})
router = Router("dense", V, Rc).fit(Rtrain); intents = router.predict_many([q["question"] for q in T]); col = Collection(pred, "extracted")
out = {}
for name, chunks in (("iso_dates_only (main tables)", record_chunks(pred)), ("with_month_quarter_year_words", enrich_dates(record_chunks(pred)))):
    idx = HybridIndex(chunks); res = run_questions(col, T, intents, index=idx); rows = score_all(T, res, "S2+calc", name)
    rec = {m: [] for m in ("bm25", "dense", "hybrid")}; comp = {m: [] for m in rec}
    for q in T:
        if not q["answerable"] or not q["evidence"]: continue
        for m in rec:
            got = {d for d, _ in idx.search(q["question"], k=5, mode=m)}; g = set(q["evidence"]); rec[m].append(len(g & got) / len(g)); comp[m].append(g <= got)
    out[name] = {"S2+calc": summarize(rows), "by_evidence_size": summarize([r for r in rows if r["answerable"]], lambda r: r["evidence_size"]),
                 "by_intent": summarize(rows, lambda r: r["intent"]), "recall@5": {m: float(np.mean(v)) for m, v in rec.items()}, "complete_evidence@5": {m: float(np.mean(v)) for m, v in comp.items()}}
    print(name, {k: round(float(v), 3) for k, v in out[name]["S2+calc"].items() if k in ("answer_accuracy", "primary_accuracy")}, {k: round(v, 3) for k, v in out[name]["recall@5"].items()}, {k: round(float(v["primary_accuracy"]), 3) for k, v in out[name]["by_evidence_size"].items()})
json.dump(out, open(RESULTS / "date_text_ablation.json", "w"), indent=1, default=float); save_cache()
