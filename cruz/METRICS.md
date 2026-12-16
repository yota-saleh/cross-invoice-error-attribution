# Evaluation metrics (definitions as implemented)

All code: `src/jngbrag/evaluate.py`, `src/jngbrag/evalx.py`, `src/jngbrag/pipeline.py` (decomposition, guard), `src/jngbrag/risk.py`.
Gold = the dataset's annotation files, normalised (money in integer cents, dates ISO, tax ids as digits). Receipts have no separate 'printed vs correct' value.

## Extraction (per invoice, 724 receipts, 5-fold cross-fitted)
* **Exact match** per field (`company, address, date, total, iva, invoice_number, nif_seller, nif_buyer`); company/address compared after accent/case/punctuation normalisation, invoice numbers after removing non-alphanumerics, and a fuzzy variant (ratio >= 88) is also reported: predicted value equals gold. Money is compared as integer cents. Names are compared after removing accents/case/punctuation. A field printed as "absent" (e.g. no VAT line when prices include VAT) is correct only if the extractor also returns nothing.
* Receipts have no line items, so there is no item metric. P = TP/#predicted, R = TP/#gold.

## Question answering (500 test questions, 450 answerable, 50 unanswerable)
Every question has a gold answer and gold **evidence IDs** = the invoices that must be used to establish the answer.
* **Answer accuracy** = answerable questions with a correct answer / answerable questions. Money and counts must match exactly (cents); ID sets must match exactly; text answers after normalisation.
* **Answer-and-evidence accuracy (PRIMARY)** = answerable questions with a correct answer **and** a returned evidence set exactly equal to gold evidence / answerable questions.
* **Evidence precision / recall / F1** = overlap of returned and gold evidence IDs (an abstention scores 0).
* **Right answer / wrong evidence** = share of answerable questions that are answer-correct but not evidence-exact (e.g. EUR 1,000 from invoices A, B, D when the gold is A, B, C).
* **Money answers within 5%**: share of money questions answered within 5% relative error (an abstention counts as a miss). Exact match is unforgiving for sums over dozens of OCR'd receipts, so both are reported.
* **Mean / median absolute monetary error** over answered money questions, in EUR.
* **Correct abstention rate** on unanswerable questions (missing invoice, unknown vendor, empty period).
* **Complete-evidence rate@k** = share of questions whose gold evidence is a subset of the top-k retrieved invoices; **Recall@k** = fraction of gold evidence retrieved; k counts *distinct invoices*.
* **Sum-question error decomposition** (RQ1): signed error of a sum-of-printed-totals answer = (wrong values on shared records) + (amounts of extra records) - (gold amounts of omitted records).

## Selective answering and validation (RQ3)
* **Risk models**: gradient boosting, trained cross-fitted by invoice fold. *S3-conf* uses confidence features only; *S4* adds accounting-check outcomes (V1/V2 Portuguese NIF mod-11 check digit of seller/buyer; V3 VAT amount <= 18.71% of total; V4 date in 2017-2021; V5 0 < total <= EUR 5,000) and the localisation diagnosis. Target: the extracted record differs from printed gold (total or date wrong, or seller identity wrong, i.e. NIF different AND company fuzzy ratio < 88; invoice number, address and VAT noise excluded because ~89% of OCR records would otherwise count as wrong).
* **Question risk** = 1 - prod(1 - p_i) over the evidence invoices.
* **Selective risk @ coverage c** = error rate among the safest fraction c of answered questions; **AURC** = mean of the cumulative error curve (lower is better). Errors are counted only on the questions the gold-record system S0 answers correctly, so errors caused by the intent router are excluded ("extraction-attributable").
* **Error detection AUROC / PR-AUC** at invoice level; **validation as detector of printed inconsistencies** (precision/recall against the dataset's `consistency` flag).
* **Omission guard**: a warning is raised for period queries when some receipt has an unresolved date; scored against real omissions (gold evidence missing from the answer's evidence).

## Statistics
* Cluster bootstrap (2000 resamples) over seller clusters of the evidence invoices for the headline natural-condition numbers (`results/tables/table11_bootstrap.md`).
* Corruption sweeps: mean ± sd over 3 paired corruption seeds (nested design: the 5% set of corrupted invoices is a subset of the 10% set, etc.).
* Extraction: LayoutLMv3 tagger mean ± sd over 2 training seeds; hand-feature tagger 1 seed. Folds are random (not seller-grouped): receipts of the same seller share a layout, so each tagger has usually seen the seller (deployment on known vendors).
