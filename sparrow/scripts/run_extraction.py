"""Experiment 1 (Sparrow): OCR+layout rules vs tagger (hand features) vs tagger (frozen LayoutLMv3 + hand).
Primary protocol: 5-fold cross-fitting over the 493 usable invoices.  Secondary view: head trained on the official
train split (417) and scored on the official validation (50) and test (26) splits."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sparrowrag.config import PROC, RESULTS, CKPT, N_FOLDS
from sparrowrag.data import load_docs
from sparrowrag.labels import make_labels, load_ocr, LABELS
from sparrowrag.records import decode_tags, rules_extract
from sparrowrag.evalx import eval_records, FIELDS
from sparrowrag import tagger as T

torch.set_num_threads(4); RESULTS.mkdir(exist_ok=True); CKPT.mkdir(exist_ok=True)
D = load_docs(); ids = sorted(D); OCR = {d: load_ocr(d) for d in ids}
labels = {d: make_labels(d, D[d], OCR[d])[0] for d in ids}
folds = T.make_folds(D); json.dump(folds, open(PROC / "folds.json", "w"), indent=1)
log = lambda s: print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)
summ = lambda e: {f: e[f]["exact_match"] for f in FIELDS} | {"item_f1": e["line_items"]["f1"]}
sub = lambda R, split: ({k: R[k] for k in R if D[k].split == split}, {k: D[k] for k in D if D[k].split == split})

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

out = {"cross_fitted": {}, "official_split": {}}
rules = {d: rules_extract(d, OCR[d]) for d in ids}; ceiling = {d: decode_tags(d, OCR[d]["words"], labels[d]) for d in ids}
json.dump(rules, open(PROC / "records_rules.json", "w")); json.dump(ceiling, open(PROC / "records_ceiling.json", "w"))
for nm, R in (("ocr_layout_rules", rules), ("label_ceiling_given_ocr", ceiling)):
    out["cross_fitted"][nm] = {"seeds": [{k: v for k, v in eval_records(R, D).items() if k != "_rows"}]}
    for sp in ("validation", "test"):
        r_, d_ = sub(R, sp); out["official_split"].setdefault(sp, {})[nm] = {k: v for k, v in eval_records(r_, d_).items() if k != "_rows"}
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
# official split view: train on the official train split only, score validation + test (frozen LayoutLMv3 + hand head, seed 0)
tr = [d for d in ids if D[d].split == "train"]; t0 = time.time()
m = T.train_head(tr, labels, use_layoutlm=True, seed=0); torch.save({"state": m.state_dict(), "train_ids": tr, "labels": LABELS}, CKPT / "tagger_ll_official_train_split.pt")
R = {d: decode_tags(d, OCR[d]["words"], *T.predict(m, d, True)[:2]) for d in ids if D[d].split != "train"}
for sp in ("validation", "test"):
    r_, d_ = sub(R, sp); out["official_split"][sp]["tagger_layoutlmv3_official_train"] = {k: v for k, v in eval_records(r_, d_).items() if k != "_rows"}
log(f"official-split head trained in {time.time() - t0:.0f}s")
json.dump(out, open(RESULTS / "extraction_metrics.json", "w"), indent=1, default=float)
print("\n=== EXTRACTION cross-fitted (exact match; item F1) ===")
for nm, v in out["cross_fitted"].items():
    S = [summ(s) for s in v["seeds"]]; print(f"{nm:26s}", {k: f"{np.mean([s[k] for s in S]):.3f}" for k in S[0]})
print("\n=== OFFICIAL TEST (26 docs) ===")
for nm, v in out["official_split"]["test"].items(): print(f"{nm:34s}", {k: round(x, 3) for k, x in summ(v).items()})
