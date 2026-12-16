"""Experiment 1: extraction.  OCR+regex vs. tagger (hand features) vs. tagger (LayoutLMv3 + hand).
Cross-fitted (5 folds, 2 seeds).  Writes OOF records for the primary seed (0) used downstream."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jngbrag.config import PROC, RESULTS, CKPT, N_FOLDS
from jngbrag.data import load_printed, load_ground_truth
from jngbrag.labels import make_labels, load_ocr, LABELS
from jngbrag.records import decode_tags, regex_extract
from jngbrag.evalx import eval_records, FIELDS
from jngbrag import tagger as T

torch.set_num_threads(4)
RESULTS.mkdir(exist_ok=True); CKPT.mkdir(exist_ok=True)
P = load_printed(); GT = load_ground_truth(); ids = sorted(P)
OCR = {d: load_ocr(d) for d in ids}
labels = {d: make_labels(d, P[d], GT[d], OCR[d])[0] for d in ids}
folds = T.make_folds(P); json.dump(folds, open(PROC / "folds.json", "w"), indent=1)
log = lambda s: print(s, flush=True)

def run_variant(use_ll, seed):
    recs, probs_all = {}, {}
    for f in range(N_FOLDS):
        tr = [d for d in ids if folds[d] != f]; te = [d for d in ids if folds[d] == f]
        t0 = time.time()
        m = T.train_head(tr, labels, use_layoutlm=use_ll, seed=seed)
        tag = f"{'ll' if use_ll else 'hand'}_s{seed}_f{f}"
        torch.save({"state": m.state_dict(), "use_layoutlm": use_ll, "labels": LABELS, "train_ids": tr}, CKPT / f"tagger_{tag}.pt")
        for d in te:
            pred, conf, pr = T.predict(m, d, use_ll)
            recs[d] = T.decode_tags(d, OCR[d]["words"], pred, conf) if hasattr(T, "decode_tags") else decode_tags(d, OCR[d]["words"], pred, conf)
            probs_all[d] = pr.max(-1).tolist()
        log(f"  {tag} trained+predicted in {time.time() - t0:.0f}s")
    return recs

out = {}
# baselines
rx = {d: regex_extract(d, OCR[d]) for d in ids}
oracle = {d: decode_tags(d, OCR[d]["words"], labels[d]) for d in ids}
for name, R in (("ocr_regex", rx), ("label_ceiling_given_ocr", oracle)):
    e = eval_records(R, P); out[name] = {k: v for k, v in e.items() if k != "_rows"}
json.dump(rx, open(PROC / "records_regex.json", "w")); json.dump(oracle, open(PROC / "records_ceiling.json", "w"))
ORDER = [(True, "tagger_layoutlmv3", 0), (True, "tagger_layoutlmv3", 1),
         (False, "tagger_hand", 0), (False, "tagger_hand", 1)]
for nm in ("tagger_layoutlmv3", "tagger_hand"):
    out[nm] = {"seeds": []}
for use_ll, nm, seed in ORDER:
    cache = PROC / f"ext_{nm}_s{seed}.json"
    if cache.exists():
        R = json.load(open(cache)); log(f"{nm} seed {seed}: loaded cached records")
    else:
        log(f"{nm} seed {seed}")
        R = run_variant(use_ll, seed)
        json.dump(R, open(cache, "w"))
    e = eval_records(R, P); out[nm]["seeds"].append({k: v for k, v in e.items() if k != "_rows"})
    if seed == 0:
        json.dump(R, open(PROC / f"records_{nm}.json", "w"))
        json.dump(e["_rows"], open(RESULTS / f"extraction_per_document_{nm}.json", "w"))
json.dump(out, open(RESULTS / "extraction_metrics.json", "w"), indent=1, default=float)

def summarize(x):
    return {f: x[f]["exact_match"] for f in FIELDS} | {"line_f1": x["line_items"]["f1"]}
print("\n=== EXTRACTION (exact match per field; line-item F1) ===")
for nm in ("ocr_regex", "label_ceiling_given_ocr"):
    print(nm, {k: round(v, 3) for k, v in summarize(out[nm]).items()})
for nm in ("tagger_hand", "tagger_layoutlmv3"):
    S = [summarize(s) for s in out[nm]["seeds"]]
    print(nm, {k: f"{np.mean([s[k] for s in S]):.3f}±{np.std([s[k] for s in S]):.3f}" for k in S[0]})
