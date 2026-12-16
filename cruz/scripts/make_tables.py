"""Build markdown/CSV tables and figures from the measured result files (no numbers are typed by hand)."""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cruzrag.config import RESULTS
from cruzrag.evalx import FIELDS

TAB = RESULTS / "tables"; FIG = RESULTS / "figures"; TAB.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
qa = json.load(open(RESULTS / "qa_results.json")); ext = json.load(open(RESULTS / "extraction_metrics.json"))
llm = json.load(open(RESULTS / "llm_baselines.json")) if (RESULTS / "llm_baselines.json").exists() else None
f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
ms = lambda xs: f"{np.mean(xs):.3f} ± {np.std(xs):.3f}"
md = lambda hdr, rows: "| " + " | ".join(hdr) + " |\n|" + "|".join("---" for _ in hdr) + "|\n" + "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows) + "\n"
def save(name, text, rows=None, hdr=None):
    (TAB / f"{name}.md").write_text(text)
    if rows is not None:
        (TAB / f"{name}.csv").write_text(",".join(hdr) + "\n" + "\n".join(",".join(str(c).replace(",", ";") for c in r) for r in rows) + "\n")

# ---- Table 1: extraction ----
cf = ext["cross_fitted"]; FZ = ("company", "address", "invoice_number")
hdr = ["Extractor"] + FIELDS + [f + " (fuzzy>=88)" for f in FZ]
def ext_row(name, seeds):
    r = [name]
    for f in FIELDS: r.append(ms([s_[f]["exact_match"] for s_ in seeds]) if len(seeds) > 1 else f3(seeds[0][f]["exact_match"]))
    for f in FZ: r.append(ms([s_[f]["fuzzy_match"] for s_ in seeds]) if len(seeds) > 1 else f3(seeds[0][f]["fuzzy_match"]))
    return r
rows = [ext_row("OCR + rules", cf["ocr_layout_rules"]["seeds"] if "ocr_layout_rules" in cf else cf["ocr_rules"]["seeds"]),
        ext_row(f"Tagger, hand features only ({len(cf['tagger_hand']['seeds'])} seed)", cf["tagger_hand"]["seeds"]),
        ext_row(f"Tagger, frozen LayoutLMv3 + hand ({len(cf['tagger_layoutlmv3']['seeds'])} seeds)", cf["tagger_layoutlmv3"]["seeds"]),
        ext_row("Ceiling: weak labels decoded from the same OCR", cf["label_ceiling_given_ocr"]["seeds"])]
n_rec = qa["validation"]["n_gold_records"]
txt = f"### Table 1. Extraction on {n_rec} usable receipts/invoices (exact match per field, whole collection incl. fields absent in gold), 5-fold cross-fitted\n\n" + md(hdr, rows)
pr = []
for nm, key in (("OCR + rules", "ocr_layout_rules" if "ocr_layout_rules" in cf else "ocr_rules"), ("Tagger LayoutLMv3", "tagger_layoutlmv3"), ("Ceiling", "label_ceiling_given_ocr")):
    sd = cf[key]["seeds"][0]; pr.append([nm] + [f3(sd[f]["exact_match_when_gold_present"]) + f" (n={sd[f]['n_gold_present']})" for f in FIELDS])
txt += "\nExact match restricted to receipts where the gold field is present (seed 0):\n\n" + md(["Extractor"] + FIELDS, pr)
save("table1_extraction", txt, rows, hdr)

# ---- Table 2: router and retrieval ----
r = qa["router"]; rt = qa["retrieval"]
rows = []
for idx, nm in (("S2_records", "extracted-record chunks (S2 index)"), ("S1_ocr_text", "OCR-text chunks (S1 index)")):
    for m in ("bm25", "dense", "hybrid"):
        v = rt[idx][m]; rows.append([nm, m, f3(v["recall@5"]), f3(v["complete_evidence_rate@5"]), f3(v["lookup_recall@1"])])
hdr = ["Index", "Retriever", "Recall@5 (invoices)", "Complete-evidence rate@5", "Lookup Recall@1"]
txt = f"### Table 2. Retrieval ablation (k=5 distinct invoices)\n\nIntent router accuracy on held-out phrasings: **{r['accuracy_heldout_phrasings']:.3f}**\n\n" + md(hdr, rows)
st = rt["S2_hybrid_by_evidence_size"]
txt += "\nComplete-evidence rate@5 of the hybrid S2 index by number of invoices the answer needs:\n\n" + md(["Stratum", "n questions", "complete-evidence rate@5"], [[k, v["n_questions"], f3(v["complete_evidence_rate@5"])] for k, v in st.items()])
save("table2_retrieval_router", txt, rows, hdr)

# ---- Table 3: natural QA, all questions ----
nat = qa["natural"]
keys = ["answer_accuracy", "primary_accuracy", "ev_precision", "ev_recall", "right_answer_wrong_evidence", "money_within_5pct", "mean_abs_err_eur", "correct_abstention_rate"]
hdr = ["System", "n answerable"] + ["answer acc", "answer+evidence acc (primary)", "evidence precision", "evidence recall", "right answer / wrong evidence", "money answers within 5%", "mean abs error (EUR)", "correct abstention"]
rows = [[s, nat[s]["overall"]["n_answerable"]] + [f3(nat[s]["overall"].get(k)) for k in keys] for s in ("S0", "S2+calc", "S3")]
sel = lambda s: nat[s]["selective"]
txt = f"### Table 3. Natural condition, all {nat['S0']['overall']['n']} test questions (structured systems)\n\n" + md(hdr, rows)
rows = [[c, f3(sel("S3-conf")[f"selective_risk@{c}"]), f3(sel("S4")[f"selective_risk@{c}"])] for c in (100, 90, 80, 70, 50)]
txt += "\nSelective risk (error rate among answered questions) at matched coverage, natural condition:\n\n" + md(["coverage %", "S3-conf (confidence only)", "S4 (validation-aware)"], rows)
txt += f"\nAURC (lower is better): S3-conf {sel('S3-conf')['aurc']:.4f}, S4 {sel('S4')['aurc']:.4f}. Pool = the {nat['s0_correct_pool_size']} questions that the gold-record system S0 answers correctly, so remaining errors are attributable to extraction, not to the intent router.\n"
rc = nat["router_correct_subset"]
txt += "\nOnly questions whose intent the router classified correctly (isolates extraction/retrieval from routing errors):\n\n" + md(["System", "n questions", "n answerable", "answer acc", "primary acc"], [[s, rc[s]["n"], rc[s]["n_answerable"], f3(rc[s]["answer_accuracy"]), f3(rc[s]["primary_accuracy"])] for s in ("S0", "S2+calc", "S3")])
save("table3_natural_qa", txt)

# ---- Table 4: LLM baselines on subset ----
if llm:
    sysorder = [s for s in ("S1", "S2", "S2+calc", "S3", "S0") if s in llm]
    hdr = ["System", "n answerable", "answer acc", "answer+evidence acc (primary)", "evidence precision", "evidence recall", "mean abs error (EUR)", "s/question"]
    rows = []
    for s in sysorder:
        o = llm[s]["overall"]
        rows.append([s, o["n_answerable"], f3(o.get("answer_accuracy")), f3(o.get("primary_accuracy")), f3(o.get("ev_precision")), f3(o.get("ev_recall")), f3(o.get("mean_abs_err_eur")),
                     f3(llm[s].get("latency", {}).get("mean_seconds_per_question")) if s in ("S1", "S2") else "<0.01"])
    txt = f"### Table 4. Top-k RAG with a local LLM vs structured systems, stratified subset of {llm['_subset']['n']} questions\n\n" + md(hdr, rows)
    txt += "\nS1/S2: Qwen2.5-1.5B-Instruct (CPU, greedy) over the top-5 retrieved invoices. Citation rate when answering: " + \
           ", ".join(f"{s} {llm[s]['citation_rate_when_answering']:.3f}" for s in ("S1", "S2")) + "\n"
    save("table4_llm_baselines", txt, rows, hdr)

# ---- Table 5: by intent and evidence-size stratum (RQ2) ----
hdr = ["Intent", "n answerable"] + ["S2+calc primary", "S3 primary", "S2+calc answer acc", "S3 answer acc"]
rows = []
for it in ("lookup", "filter", "aggregate", "compare"):
    a, b = nat["S2+calc"]["by_intent"][it], nat["S3"]["by_intent"][it]
    rows.append([it, b["n_answerable"], f3(a.get("primary_accuracy")), f3(b.get("primary_accuracy")), f3(a.get("answer_accuracy")), f3(b.get("answer_accuracy"))])
txt = "### Table 5. Record selection by top-k retrieval vs complete SQL search (same router, parser, validator, calculator)\n\n" + md(hdr, rows)
rows = []
for s_name in ("n<5", "n=5", "n>5"):
    a, b = nat["S2+calc"]["by_evidence_size"].get(s_name), nat["S3"]["by_evidence_size"].get(s_name)
    if a and b: rows.append([s_name, b["n_answerable"], f3(a["primary_accuracy"]), f3(b["primary_accuracy"])])
txt += "\nBy number of invoices the correct answer requires (k = 5):\n\n" + md(["invoices needed", "n answerable", "S2+calc primary", "S3 primary"], rows)
save("table5_topk_vs_sql", txt)

# ---- sweep aggregation ----
G = defaultdict(list)
for e in qa["sweep"]: G[(e["kind"], e["rate"])].append(e)
kinds = list(dict.fromkeys(e["kind"] for e in qa["sweep"])); rates = sorted({e["rate"] for e in qa["sweep"]})
nat_primary = nat["S3"]["overall"]["primary_accuracy"]
hdr = ["Error type"] + [f"{int(r * 100)}%" for r in rates]
rows = [[k] + [ms([e["S3"]["primary_accuracy"] for e in G[(k, r)]]) for r in rates] for k in kinds]
txt = f"### Table 6. S3 answer+evidence accuracy under controlled corruption (mean ± sd over 3 paired corruption seeds; natural extraction = {nat_primary:.3f})\n\n" + md(hdr, rows)
rows = [[k] + [f3(G[(k, r)][0]["S2+calc"]["primary_accuracy"]) for r in rates] for k in kinds]
txt += "\nS2+calc (top-k, seed 0 only):\n\n" + md(hdr, rows)
rows = [[k] + [ms([e["realized_rate"] for e in G[(k, r)]]) for r in rates] for k in kinds]
txt += "\nRealized fraction of invoices actually corrupted (some corruptions cannot apply, e.g. dropping a row from a one-line invoice):\n\n" + md(hdr, rows)
save("table6_corruption_sweep", txt)

# ---- Table 7: error decomposition at 20% (genuine sums only) ----
hdr = ["Condition", "n sums decomposed", "excluded: non-numeric output", "excluded: not a sum", "abstained",
       "mean |wrong values| (EUR)", "mean |extra records| (EUR)", "mean |omitted records| (EUR)", "mean |total error| (EUR)"]
def _t7row(label, ds):
    m = lambda key: np.mean([d.get(key, 0) for d in ds])
    return [label, f"{m('n'):.1f}" if len(ds) > 1 else int(m('n')), f"{m('n_excluded_non_numeric_output'):.1f}",
            f"{m('n_excluded_not_a_sum'):.1f}", f"{m('n_excluded_abstained'):.1f}",
            f"{m('mean_abs_wrong_values_eur'):,.0f}", f"{m('mean_abs_extra_records_eur'):,.0f}",
            f"{m('mean_abs_omitted_records_eur'):,.0f}", f"{m('mean_abs_total_signed_error_eur'):,.0f}"]
rows = []
for k in kinds:
    ds = [e["decomposition"] for e in G[(k, 0.2)] if e["decomposition"].get("n")]
    if ds: rows.append(_t7row(k + " (20%, mean of seeds)", ds))
n = nat["S3"]["error_decomposition_sum_questions"]
if n.get("n"): rows.insert(0, _t7row("natural (no injection)", [n]))
save("table7_error_decomposition", "### Table 7. Sum questions for which S3 returned a sum: returned - gold = wrong values on shared records + extra records - omitted records (missing selected values count as 0; identity checked per question)\n\n" + md(hdr, rows), rows, hdr)

# ---- Table 8: selective answering, matched coverage ----
hdr = ["Error type @20%", "coverage %", "S3-conf selective risk", "S4 selective risk"]
rows = []
for k in kinds:
    for c in (90, 70):
        rows.append([k, c, ms([e["S3-conf"][f"selective_risk@{c}"] for e in G[(k, 0.2)]]), ms([e["S4"][f"selective_risk@{c}"] for e in G[(k, 0.2)]])])
aurc = [[k, ms([e["S3-conf"]["aurc"] for e in G[(k, 0.2)]]), ms([e["S4"]["aurc"] for e in G[(k, 0.2)]])] for k in kinds]
save("table8_selective_answering", "### Table 8. Selective answering at matched coverage (corruption rate 20%; mean ± sd over 3 seeds)\n\n" + md(hdr, rows) +
     "\nAURC (lower is better):\n\n" + md(["Error type @20%", "S3-conf", "S4"], aurc))

# ---- Table 9: invoice-level validation (RQ3) ----
va = qa["validation"]["natural"]
hdr = ["Condition", "n invoices with record errors", "AUROC conf-only", "AUROC validation-aware", "PR-AUC conf-only", "PR-AUC validation-aware"]
rows = []
def vrow(name, v):
    d = v["error_detection_all"]
    rows.append([name, v["n_record_errors"]] + (["n/a"] * 4 if d["conf_only"] is None else [f3(d["conf_only"]["auroc"]), f3(d["validation_aware"]["auroc"]), f3(d["conf_only"]["pr_auc"]), f3(d["validation_aware"]["pr_auc"])]))
vrow("natural", va)
for e in qa["sweep"]:
    if e["seed"] == 0 and e["rate"] == 0.2 and "invoice_validation" in e: vrow(f"{e['kind']}@20%", e["invoice_validation"])
gd = qa["validation"]["gold_label_diagnoses"]; ng = qa["validation"]["n_gold_records"]
txt = "### Table 9. Detecting extraction errors at invoice level (cross-fitted risk models)\n\n" + md(hdr, rows)
v = va["validation_fail_as_error_detector"]
txt += f"\nValidation failure as a detector of a wrong record (natural extraction): precision {f3(v['precision'])}, recall {f3(v['recall'])} (tp {v['tp']}, fp {v['fp']}, fn {v['fn']}).\n"
txt += f"\nAccounting checks applied to the GOLD labels themselves ({ng} invoices): " + ", ".join(f"{k} {n}" for k, n in sorted(gd.items(), key=lambda t: -t[1])) + ". Invoices that fail on gold are label noise or genuinely inconsistent invoices; the dataset provides no flag to tell which.\n"
save("table9_validation", txt)

# ---- Table 10: omission guard ----
hdr = ["Condition", "omissions", "warnings", "caught", "false warnings", "precision", "recall"]
rows = []
g = nat["S3"]["omission_guard"]; rows.append(["natural", g["omissions"], g["warnings"], g["caught"], g["false_warnings"], f3(g["precision"]), f3(g["recall"])])
for k in ("date_blank", "date_shift", "seller_swap", "id_blank", "nif_error"):
    for r_ in (0.05, 0.2):
        gs = [e["omission_guard"] for e in G[(k, r_)]]
        pr = [x["precision"] for x in gs if x["precision"] is not None]; rc = [x["recall"] for x in gs if x["recall"] is not None]
        rows.append([f"{k}@{int(r_ * 100)}%", f"{np.mean([x['omissions'] for x in gs]):.1f}", f"{np.mean([x['warnings'] for x in gs]):.1f}", f"{np.mean([x['caught'] for x in gs]):.1f}",
                     f"{np.mean([x['false_warnings'] for x in gs]):.1f}", f3(np.mean(pr)) if pr else "n/a", f3(np.mean(rc)) if rc else "n/a"])
save("table10_omission_guard", "### Table 10. Omission guard (filter/aggregate/compare questions; mean over seeds for injected conditions)\n\n" + md(hdr, rows))


# ---- Table 12: date-vocabulary ablation for the top-k baseline ----
if (RESULTS / "date_text_ablation.json").exists():
    ab = json.load(open(RESULTS / "date_text_ablation.json")); hdr = ["Chunk text", "S2+calc answer acc", "S2+calc primary", "BM25 Recall@5", "hybrid Recall@5", "primary n<5", "primary n=5", "primary n>5"]
    rows = []
    for k, v in ab.items():
        st = v["by_evidence_size"]; rows.append([k, f3(v["S2+calc"]["answer_accuracy"]), f3(v["S2+calc"]["primary_accuracy"]), f3(v["recall@5"]["bm25"]), f3(v["recall@5"]["hybrid"])] + [f3(st[x]["primary_accuracy"]) if x in st else "n/a" for x in ("n<5", "n=5", "n>5")])
    save("table12_date_text_ablation", "### Table 12. Ablation: adding month / quarter / year words to the record chunks (removes the vocabulary gap with questions such as 'March 2015')\n\n" + md(hdr, rows) + f"\nFor reference, S3 (SQL over all records) scores {nat['S3']['overall']['primary_accuracy']:.3f} primary in the main (ISO-date) setting; its retrieval does not depend on chunk text.\n")

# ---- Figures ----
col = {"amount": "#1b6ca8", "seller_swap": "#d1495b", "date_shift": "#edae49", "row_drop": "#66a182", "date_blank": "#8d6cab", "id_blank": "#555555", "nif_error": "#2a9d8f", "mixed": "#000000"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for k in kinds:
    ys = [np.mean([e["S3"]["primary_accuracy"] for e in G[(k, r)]]) for r in rates]
    ax[0].plot([0] + [100 * r for r in rates], [nat_primary] + ys, marker="o", label=k, color=col.get(k), lw=2 if k == "mixed" else 1.4)
    if "S2+calc" in G[(k, rates[0])][0]:
        ax[1].plot([0] + [100 * r for r in rates], [nat["S2+calc"]["overall"]["primary_accuracy"]] + [G[(k, r)][0]["S2+calc"]["primary_accuracy"] for r in rates], marker="o", color=col.get(k), lw=2 if k == "mixed" else 1.4)
ax[0].set_title("S3 (SQL over all records)"); ax[1].set_title("S2+calc (top-5 retrieval, same calculator)")
for a in ax: a.set_xlabel("share of invoices corrupted (%)"); a.grid(alpha=.3)
ax[0].set_ylabel("answer + evidence accuracy"); ax[0].legend(fontsize=7, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "fig1_accuracy_vs_corruption.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 4))
for k in ("mixed", "amount", "row_drop"):
    for pol, ls in (("S3-conf", "--"), ("S4", "-")):
        ys = [np.mean([e[pol][f"selective_risk@{c}"] for e in G[(k, 0.2)]]) for c in (100, 90, 80, 70, 50)]
        ax.plot([100, 90, 80, 70, 50], ys, ls=ls, marker="o", color=col[k], label=f"{k} / {pol}")
ax.set_xlabel("coverage (% of questions answered)"); ax.set_ylabel("error rate among answered"); ax.invert_xaxis(); ax.grid(alpha=.3)
ax.set_title("Selective answering at 20% corruption"); ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(FIG / "fig2_risk_coverage.png", dpi=160); plt.close(fig)
print("tables:", sorted(p.name for p in TAB.glob("*.md"))); print("figures:", sorted(p.name for p in FIG.glob("*.png")))
