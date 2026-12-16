# Evaluation metrics (definitions as implemented)

All code: `src/jngbrag/evaluate.py`, `src/jngbrag/evalx.py`, `src/jngbrag/pipeline.py` (decomposition, guard), `src/jngbrag/risk.py`.
Gold = **printed gold**: what is actually printed on the page (gross prices for "VAT included", the injected wrong subtotal/total, no unit price when it is not printed).

## Extraction (per invoice, 200 invoices, 5-fold cross-fitted)
* **Exact match** per field (`invoice_id, vendor, recipient, date, subtotal, vat, discount, total`): predicted value equals gold. Money is compared as integer cents. Names are compared after removing accents/case/punctuation. A field printed as "absent" (e.g. no VAT line when prices include VAT) is correct only if the extractor also returns nothing.
* **Line-item F1**: one-to-one greedy matching; a predicted row matches a gold row if amount and quantity are equal, the description has fuzzy ratio >= 85 and (when printed) the unit price is equal. P = TP/#predicted, R = TP/#gold.

## Question answering (562 test questions, 502 answerable, 60 unanswerable)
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
* **Risk models**: gradient boosting, trained cross-fitted by invoice fold. *S3-conf* uses confidence features only; *S4* adds accounting-check outcomes (C1 qty x unit price; C2 sum of lines vs subtotal; C3 subtotal + VAT - discount vs total; C3b lines + VAT - discount vs total) and the localisation diagnosis. Target: the extracted record differs from printed gold (names compared at the entity-resolution threshold, ratio >= 88).
* **Question risk** = 1 - prod(1 - p_i) over the evidence invoices.
* **Selective risk @ coverage c** = error rate among the safest fraction c of answered questions; **AURC** = mean of the cumulative error curve (lower is better). Errors are counted only on the questions the gold-record system S0 answers correctly, so errors caused by the intent router are excluded ("extraction-attributable").
* **Error detection AUROC / PR-AUC** at invoice level; **validation as detector of printed inconsistencies** (precision/recall against the dataset's `consistency` flag).
* **Omission guard**: a warning is raised when an invoice could belong to the query but has an unresolved vendor/date; scored against real omissions (gold evidence missing from the answer's evidence).

## Statistics
* Cluster bootstrap (2000 resamples) over the 33 vendor clusters for the headline natural-condition numbers (`results/tables/table11_bootstrap.md`).
* Corruption sweeps: mean ± sd over 3 paired corruption seeds (nested design: the 5% set of corrupted invoices is a subset of the 10% set, etc.).
* Extraction: mean ± sd over 2 tagger training seeds.
