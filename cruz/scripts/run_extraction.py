"""Experiment 1 (Cruz & Castelli): OCR+rules vs tagger (hand features) vs tagger (frozen LayoutLMv3 + hand).
Protocol: 5-fold cross-fitting over the usable receipts (the dataset has no official split)."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cruzrag.config import PROC, RESULTS, CKPT, N_FOLDS
from cruzrag.data import load_docs
from cruzrag.labels import make_labels, load_ocr, LABELS
from cruzrag.records import decode_tags, rules_extract
from cruzrag.evalx import eval_records, FIELDS
from cruzrag import tagger as T

torch.set_num_threads(4); RESULTS.mkdir(exist_ok=True); CKPT.mkdir(exist_ok=True)
D = load_docs(); ids = sorted(D); OCR = {d: load_ocr(d) for d in ids}
labels = {d: make_labels(d, D[d], OCR[d]) for d in ids}
folds = T.make_folds(D); json.dump(folds, open(PROC / "folds.json", "w"), indent=1)
log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
summ = lambda e: {f: e[f]["exact_match"] for f in FIELDS} | {f + "~": e[f]["fuzzy_match"] for f in ("company", "address", "invoice_number")}

def run_variant(use_ll, seed):
    recs = {}
    for f in range(N_FOLDS):
        tr = [d for d in ids if folds[d] != f]; te = [d for d in ids if folds[d] == f]; t0 = time.time()
        m = T.train_head(tr, labels, use_layoutlm=use_ll, seed=seed)
        tag = f"{'ll' if use_ll else 'hand'}_s{seed}_f{f}"
        torch.save({"state": m.state_dict(), "use_layoutlm": use_ll, "labels": LABELS, "train_ids": tr}, CKPT / f"tagger_{tag}.pt")
        for d in te:
            pred, conf, _ = T.predict(m, d, use_ll); recs[d] = decode_tags(d, OCR[d]["words"], pred, conf)
        log(f"  {tag} trained+predicted in {time.time() - t0:.0f}s")
    return recs

out = {"cross_fitted": {}}
rules = {d: rules_extract(d, OCR[d]) for d in ids}; ceiling = {d: decode_tags(d, OCR[d]["words"], labels[d]) for d in ids}
json.dump(rules, open(PROC / "records_rules.json", "w")); json.dump(ceiling, open(PROC / "records_ceiling.json", "w"))
for nm, R in (("ocr_layout_rules", rules), ("label_ceiling_given_ocr", ceiling)):
    out["cross_fitted"][nm] = {"seeds": [{k: v for k, v in eval_records(R, D).items() if k != "_rows"}]}
ORDER = [(True, "tagger_layoutlmv3", 0), (True, "tagger_layoutlmv3", 1), (False, "tagger_hand", 0)]
for nm in ("tagger_layoutlmv3", "tagger_hand"): out["cross_fitted"][nm] = {"seeds": []}
for use_ll, nm, seed in ORDER:
    cache = PROC / f"ext_{nm}_s{seed}.json"
    if cache.exists(): R = json.load(open(cache)); log(f"{nm} seed {seed}: cached")
    else:
        log(f"{nm} seed {seed}"); R = run_variant(use_ll, seed); json.dump(R, open(cache, "w"))
    e = eval_records(R, D); out["cross_fitted"][nm]["seeds"].append({k: v for k, v in e.items() if k != "_rows"})
    if seed == 0:
        json.dump(R, open(PROC / f"records_{nm}.json", "w")); json.dump(e["_rows"], open(RESULTS / f"extraction_per_document_{nm}.json", "w"))
json.dump(out, open(RESULTS / "extraction_metrics.json", "w"), indent=1, default=float)
print("\n=== EXTRACTION cross-fitted (exact match; item F1) ===")
for nm, v in out["cross_fitted"].items():
    S = [summ(s) for s in v["seeds"]]; print(f"{nm:26s}", {k: f"{np.mean([s[k] for s in S]):.3f}" for k in S[0]})
