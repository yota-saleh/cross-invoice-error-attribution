"""Cluster bootstrap (resampling vendors) for the headline natural-condition metrics.
Questions that share a vendor are not independent, so vendors are the resampling unit.
All questions live in ONE 200-invoice collection, so these intervals are still optimistic
about generalisation to other collections."""
import gzip, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jngbrag.config import PROC, RESULTS
from jngbrag.data import load_printed
from jngbrag.evaluate import score

P = load_printed(); T = {q["qid"]: q for q in json.load(open(PROC / "questions_test.json"))}
cluster = {}
for qid, q in T.items():
    cluster[qid] = q.get("vendor") or (P[q["evidence"][0]].vendor if q["evidence"] else "none")
pred = defaultdict(dict)
with gzip.open(RESULTS / "predictions" / "natural_structured.jsonl.gz", "rt") as f:
    for line in f:
        r = json.loads(line); pred[r["system"]][r["qid"]] = {"answer": r["pred_answer"], "evidence": r["pred_evidence"], "abstain": r["abstain"]}
rows = {s: {qid: score(T[qid], res) for qid, res in d.items()} for s, d in pred.items()}
qids = sorted(T); by_cl = defaultdict(list)
for qid in qids: by_cl[cluster[qid]].append(qid)
cl = sorted(by_cl); rng = np.random.default_rng(0)
def metric(system, sel, key):
    a = [rows[system][q] for q in sel if rows[system][q]["answerable"]]
    return float(np.mean([r[key] for r in a])) if a else np.nan
out = {"n_clusters": len(cl), "n_questions": len(qids), "n_resamples": 2000, "resampling_unit": "vendor cluster", "metrics": {}}
boots = defaultdict(list)
for _ in range(2000):
    pick = rng.choice(len(cl), len(cl), replace=True); sel = [q for i in pick for q in by_cl[cl[i]]]
    for s in rows:
        for key in ("primary", "answer_ok"):
            boots[(s, key)].append(metric(s, sel, key))
    boots[("S3-S2+calc", "primary")].append(metric("S3", sel, "primary") - metric("S2+calc", sel, "primary"))
    boots[("S0-S3", "primary")].append(metric("S0", sel, "primary") - metric("S3", sel, "primary"))
for (s, key), v in boots.items():
    v = np.array(v); out["metrics"][f"{s}:{key}"] = {"point": (metric(s, qids, key) if s in rows else (metric("S3", qids, key) - metric("S2+calc", qids, key) if s == "S3-S2+calc" else metric("S0", qids, key) - metric("S3", qids, key))),
                                                    "ci95_low": float(np.nanpercentile(v, 2.5)), "ci95_high": float(np.nanpercentile(v, 97.5))}
json.dump(out, open(RESULTS / "bootstrap_ci.json", "w"), indent=1)
md = f"### Table 11. Cluster-bootstrap 95% intervals (resampling the {len(cl)} vendor clusters, 2000 resamples; one 200-invoice collection)\n\n| Quantity | Point | 95% CI |\n|---|---|---|\n"
for k, v in out["metrics"].items(): md += f"| {k} | {v['point']:.3f} | [{v['ci95_low']:.3f}, {v['ci95_high']:.3f}] |\n"
(RESULTS / "tables").mkdir(exist_ok=True); (RESULTS / "tables" / "table11_bootstrap.md").write_text(md); print(md)
