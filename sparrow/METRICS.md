# Evaluation metrics (definitions as implemented)

All code: `src/jngbrag/evaluate.py`, `src/jngbrag/evalx.py`, `src/jngbrag/pipeline.py` (decomposition, guard), `src/jngbrag/risk.py`.
Gold = the dataset's Donut labels, normalised (money and quantities as integer hundredths). Sparrow has no separate 'printed vs correct' value.

## Extraction (per invoice, 493 invoices, 5-fold cross-fitted)
* **Exact match** per field (`invoice_no, date, seller, client, seller_tax_id, client_tax_id, iban, net_total, vat_total, gross_total`): predicted value equals gold. Money is compared as integer cents. Names are compared after removing accents/case/punctuation. A field printed as "absent" (e.g. no VAT line when prices include VAT) is correct only if the extractor also returns nothing.
* **Item F1**: one-to-one greedy matching; a predicted item matches a gold item if net worth, gross, quantity and net price are equal and the description has fuzzy ratio >= 80. P = TP/#predicted, R = TP/#gold.

## Question answering (534 test questions, 484 answerable, 50 unanswerable)
Every question has a gold answer and gold **evidence IDs** = the invoices that must be used to establish the answer.
* **Answer accuracy** = answerable questions with a correct answer / answerable questions. Money and counts must match exactly (cents); ID sets must match exactly; text answers after normalisation.
* **Answer-and-evidence accuracy (PRIMARY)** = answerable questions with a correct answer **and** a returned evidence set exactly equal to gold evidence / answerable questions.
* **Evidence precision / recall / F1** = overlap of returned and gold evidence IDs (an abstention scores 0).
* **Right answer / wrong evidence** = share of answerable questions that are answer-correct but not evidence-exact (e.g. EUR 1,000 from invoices A, B, D when the gold is A, B, C).
* **Mean / median absolute monetary error** over answered money questions, in EUR.
* **Correct abstention rate** on unanswerable questions (missing invoice, unknown vendor, empty period).
* **Complete-evidence rate@k** = share of questions whose gold evidence is a subset of the top-k retrieved invoices; **Recall@k** = fraction of gold evidence retrieved; k counts *distinct invoices*.
* **Sum-question error decomposition** (RQ1): signed error of a sum-of-printed-totals answer = (wrong values on shared records) + (amounts of extra records) - (gold amounts of omitted records).

## Selective answering and validation (RQ3)
* **Risk models**: gradient boosting, trained cross-fitted by invoice fold. *S3-conf* uses confidence features only; *S4* adds accounting-check outcomes (C1 qty x net price = net worth; C2 net worth x (1+VAT%) = gross; C3 sum of item net = net total; C4 sum of item gross = gross total; C5 net + VAT = gross total; C6 VAT = rate x net) and the localisation diagnosis. Target: the extracted record differs from printed gold (seller/client compared with fuzzy ratio >= 88; IBAN excluded).
* **Question risk** = 1 - prod(1 - p_i) over the evidence invoices.
* **Selective risk @ coverage c** = error rate among the safest fraction c of answered questions; **AURC** = mean of the cumulative error curve (lower is better). Errors are counted only on the questions the gold-record system S0 answers correctly, so errors caused by the intent router are excluded ("extraction-attributable").
* **Error detection AUROC / PR-AUC** at invoice level; **validation as detector of printed inconsistencies** (precision/recall against the dataset's `consistency` flag).
* **Omission guard**: a warning is raised for period queries when some invoice has an unresolved date; scored against real omissions (gold evidence missing from the answer's evidence).

## Statistics
* Cluster bootstrap (2000 resamples) over invoice-year clusters (no vendor repeats exist) for the headline natural-condition numbers (`results/tables/table11_bootstrap.md`).
* Corruption sweeps: mean ± sd over 3 paired corruption seeds (nested design: the 5% set of corrupted invoices is a subset of the 10% set, etc.).
* Extraction: LayoutLMv3 tagger mean ± sd over 2 training seeds; hand-feature tagger 1 seed. The 26-invoice official test split is reported separately and is too small for firm conclusions.
