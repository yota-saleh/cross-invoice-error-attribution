# Final results: JNGB InvoiceBenchmark

These tables are the output of the final run used in the paper (December 2026), after the corrected error decomposition and the 256-token language-model budget. They are copied unchanged from `results/tables/`, which `scripts/make_tables.py` regenerates from the JSON files in `results/`.

Note: the table numbers here are the pipeline's own numbering and differ from the table numbers in the paper.

### Table 1. Extraction (exact match per field; one-to-one line-item F1), 200 invoices, 5-fold cross-fitted

| Extractor | invoice_id | vendor | recipient | date | subtotal | vat | discount | total | line-item F1 |
|---|---|---|---|---|---|---|---|---|---|
| OCR + regex | 1.000 | 0.955 | 0.940 | 1.000 | 1.000 | 0.995 | 1.000 | 0.995 | 0.949 |
| Tagger, hand features only (2 seeds) | 1.000 ± 0.000 | 0.930 ± 0.010 | 0.938 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.972 ± 0.002 |
| Tagger, frozen LayoutLMv3 + hand (2 seeds) | 1.000 ± 0.000 | 0.955 ± 0.000 | 0.938 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 | 0.974 ± 0.001 |
| Ceiling: weak labels decoded from the same OCR | 1.000 | 0.955 | 0.940 | 1.000 | 1.000 | 0.995 | 1.000 | 0.995 | 0.972 |

### Table 2. Retrieval ablation (k=5 distinct invoices)

Intent router accuracy on held-out phrasings: **0.932**

| Index | Retriever | Recall@5 (invoices) | Complete-evidence rate@5 | Lookup Recall@1 |
|---|---|---|---|---|
| extracted-record chunks (S2 index) | bm25 | 0.756 | 0.598 | 0.826 |
| extracted-record chunks (S2 index) | dense | 0.498 | 0.345 | 0.080 |
| extracted-record chunks (S2 index) | hybrid | 0.711 | 0.554 | 0.442 |
| OCR-text chunks (S1 index) | bm25 | 0.836 | 0.697 | 0.964 |
| OCR-text chunks (S1 index) | dense | 0.481 | 0.309 | 0.058 |
| OCR-text chunks (S1 index) | hybrid | 0.801 | 0.651 | 0.696 |

Complete-evidence rate@5 of the hybrid S2 index by number of invoices the answer needs:

| Stratum | n questions | complete-evidence rate@5 |
|---|---|---|
| n<5 | 228 | 0.671 |
| n=5 | 20 | 0.750 |
| n>5 | 116 | 0.000 |

### Table 3. Natural condition, all 562 test questions (structured systems)

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | right answer / wrong evidence | mean abs error (EUR) | correct abstention |
|---|---|---|---|---|---|---|---|---|
| S0 | 502 | 0.946 | 0.946 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| S2+calc | 502 | 0.576 | 0.524 | 0.829 | 0.695 | 0.052 | 34246.189 | 1.000 |
| S3 | 502 | 0.934 | 0.934 | 1.000 | 1.000 | 0.000 | 761.907 | 1.000 |

Selective risk (error rate among answered questions) at matched coverage, natural condition:

| coverage % | S3-conf (confidence only) | S4 (validation-aware) |
|---|---|---|
| 100 | 0.013 | 0.013 |
| 90 | 0.012 | 0.012 |
| 80 | 0.011 | 0.011 |
| 70 | 0.012 | 0.012 |
| 50 | 0.013 | 0.008 |

AURC (lower is better): S3-conf 0.0079, S4 0.0069. Pool = the 535 questions that the gold-record system S0 answers correctly, so remaining errors are attributable to extraction, not to the intent router.

Only questions whose intent the router classified correctly (isolates extraction/retrieval from routing errors):

| System | n questions | n answerable | answer acc | primary acc |
|---|---|---|---|---|
| S0 | 524 | 475 | 1.000 | 1.000 |
| S2+calc | 524 | 475 | 0.608 | 0.554 |
| S3 | 524 | 475 | 0.987 | 0.987 |

### Table 4. Top-k RAG with a local LLM vs structured systems, stratified subset of 100 questions

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | mean abs error (EUR) | s/question |
|---|---|---|---|---|---|---|---|
| S1 | 89 | 0.292 | 0.056 | 0.545 | 0.658 | 183779.726 | 98.232 |
| S2 | 89 | 0.360 | 0.180 | 0.647 | 0.609 | 212399.557 | 86.313 |
| S2+calc | 89 | 0.517 | 0.449 | 0.831 | 0.674 | 33989.621 | <0.01 |
| S3 | 89 | 0.933 | 0.933 | 1.000 | 1.000 | 0.000 | <0.01 |
| S0 | 89 | 0.944 | 0.944 | 1.000 | 1.000 | 0.000 | <0.01 |

S1/S2: Qwen2.5-1.5B-Instruct (CPU, greedy) over the top-5 retrieved invoices. Citation rate when answering: S1 0.976, S2 0.989

### Table 5. Record selection by top-k retrieval vs complete SQL search (same router, parser, validator, calculator)

| Intent | n answerable | S2+calc primary | S3 primary | S2+calc answer acc | S3 answer acc |
|---|---|---|---|---|---|
| lookup | 138 | 0.790 | 0.993 | 0.790 | 0.993 |
| filter | 100 | 0.370 | 1.000 | 0.370 | 1.000 |
| aggregate | 150 | 0.447 | 0.807 | 0.493 | 0.807 |
| compare | 50 | 0.020 | 0.960 | 0.360 | 0.960 |
| validate | 64 | 0.766 | 0.984 | 0.797 | 0.984 |

By number of invoices the correct answer requires (k = 5):

| invoices needed | n answerable | S2+calc primary | S3 primary |
|---|---|---|---|
| n<5 | 366 | 0.683 | 0.943 |
| n=5 | 20 | 0.650 | 0.900 |
| n>5 | 116 | 0.000 | 0.914 |

### Table 6. S3 answer+evidence accuracy under controlled corruption (mean ± sd over 3 paired corruption seeds; natural extraction = 0.934)

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.917 ± 0.010 | 0.906 ± 0.013 | 0.878 ± 0.014 | 0.853 ± 0.007 |
| vendor_swap | 0.752 ± 0.041 | 0.670 ± 0.075 | 0.562 ± 0.008 | 0.505 ± 0.007 |
| date_shift | 0.866 ± 0.017 | 0.819 ± 0.033 | 0.739 ± 0.009 | 0.663 ± 0.025 |
| row_drop | 0.922 ± 0.003 | 0.917 ± 0.007 | 0.901 ± 0.009 | 0.884 ± 0.006 |
| date_blank | 0.813 ± 0.033 | 0.767 ± 0.048 | 0.659 ± 0.013 | 0.576 ± 0.016 |
| vendor_blank | 0.814 ± 0.030 | 0.765 ± 0.050 | 0.651 ± 0.012 | 0.574 ± 0.011 |
| mixed | 0.830 ± 0.041 | 0.792 ± 0.054 | 0.696 ± 0.031 | 0.606 ± 0.044 |

S2+calc (top-k, seed 0 only):

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.498 | 0.492 | 0.482 | 0.464 |
| vendor_swap | 0.438 | 0.392 | 0.337 | 0.305 |
| date_shift | 0.502 | 0.494 | 0.468 | 0.442 |
| row_drop | 0.502 | 0.494 | 0.492 | 0.490 |
| date_blank | 0.478 | 0.474 | 0.440 | 0.396 |
| vendor_blank | 0.452 | 0.426 | 0.376 | 0.349 |
| mixed | 0.474 | 0.442 | 0.416 | 0.388 |

Realized fraction of invoices actually corrupted (some corruptions cannot apply, e.g. dropping a row from a one-line invoice):

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.058 ± 0.010 | 0.100 ± 0.025 | 0.198 ± 0.015 | 0.300 ± 0.020 |
| vendor_swap | 0.058 ± 0.010 | 0.100 ± 0.025 | 0.198 ± 0.015 | 0.300 ± 0.020 |
| date_shift | 0.058 ± 0.010 | 0.100 ± 0.025 | 0.198 ± 0.015 | 0.300 ± 0.020 |
| row_drop | 0.048 ± 0.010 | 0.080 ± 0.025 | 0.170 ± 0.011 | 0.255 ± 0.015 |
| date_blank | 0.058 ± 0.010 | 0.100 ± 0.025 | 0.198 ± 0.015 | 0.300 ± 0.020 |
| vendor_blank | 0.058 ± 0.010 | 0.100 ± 0.025 | 0.198 ± 0.015 | 0.300 ± 0.020 |
| mixed | 0.057 ± 0.008 | 0.098 ± 0.024 | 0.197 ± 0.013 | 0.298 ± 0.018 |

### Table 7. Sum questions for which S3 returned a sum: returned - gold = wrong values on shared records + extra records - omitted records (missing selected values count as 0; identity checked per question)

| Condition | n sums decomposed | excluded: non-numeric output | excluded: not a sum | abstained | mean |wrong values| (EUR) | mean |extra records| (EUR) | mean |omitted records| (EUR) | mean |total error| (EUR) |
|---|---|---|---|---|---|---|---|---|
| natural (no injection) | 33 | 27.0 | 0.0 | 0.0 | 0 | 0 | 0 | 0 |
| amount (20%, mean of seeds) | 33.0 | 27.0 | 0.0 | 0.0 | 179 | 0 | 0 | 179 |
| vendor_swap (20%, mean of seeds) | 32.0 | 26.0 | 0.0 | 2.0 | 0 | 114,928 | 89,109 | 163,551 |
| date_shift (20%, mean of seeds) | 32.0 | 26.7 | 0.0 | 1.3 | 0 | 5,413 | 41,057 | 45,137 |
| row_drop (20%, mean of seeds) | 33.0 | 27.0 | 0.0 | 0.0 | 0 | 0 | 0 | 0 |
| date_blank (20%, mean of seeds) | 32.0 | 26.0 | 0.0 | 2.0 | 0 | 0 | 89,109 | 89,109 |
| vendor_blank (20%, mean of seeds) | 32.0 | 26.0 | 0.0 | 2.0 | 0 | 0 | 89,109 | 89,109 |
| mixed (20%, mean of seeds) | 32.7 | 26.7 | 0.0 | 0.7 | 5 | 19,994 | 61,933 | 80,839 |

### Table 8. Selective answering at matched coverage (corruption rate 20%; mean ± sd over 3 seeds)

| Error type @20% | coverage % | S3-conf selective risk | S4 selective risk |
|---|---|---|---|
| amount | 90 | 0.069 ± 0.018 | 0.076 ± 0.013 |
| amount | 70 | 0.065 ± 0.020 | 0.051 ± 0.014 |
| vendor_swap | 90 | 0.271 ± 0.011 | 0.263 ± 0.003 |
| vendor_swap | 70 | 0.215 ± 0.006 | 0.223 ± 0.007 |
| date_shift | 90 | 0.155 ± 0.010 | 0.160 ± 0.010 |
| date_shift | 70 | 0.146 ± 0.007 | 0.140 ± 0.009 |
| row_drop | 90 | 0.046 ± 0.011 | 0.051 ± 0.010 |
| row_drop | 70 | 0.043 ± 0.010 | 0.036 ± 0.015 |
| date_blank | 90 | 0.203 ± 0.014 | 0.205 ± 0.016 |
| date_blank | 70 | 0.190 ± 0.014 | 0.194 ± 0.014 |
| vendor_blank | 90 | 0.193 ± 0.009 | 0.190 ± 0.011 |
| vendor_blank | 70 | 0.177 ± 0.008 | 0.184 ± 0.011 |
| mixed | 90 | 0.181 ± 0.022 | 0.177 ± 0.022 |
| mixed | 70 | 0.144 ± 0.011 | 0.149 ± 0.003 |

AURC (lower is better):

| Error type @20% | S3-conf | S4 |
|---|---|---|
| amount | 0.051 ± 0.012 | 0.036 ± 0.009 |
| vendor_swap | 0.148 ± 0.007 | 0.153 ± 0.002 |
| date_shift | 0.109 ± 0.014 | 0.111 ± 0.014 |
| row_drop | 0.037 ± 0.008 | 0.021 ± 0.006 |
| date_blank | 0.134 ± 0.015 | 0.137 ± 0.017 |
| vendor_blank | 0.124 ± 0.012 | 0.129 ± 0.013 |
| mixed | 0.110 ± 0.013 | 0.107 ± 0.008 |

### Table 9. Detecting extraction errors at invoice level (cross-fitted risk models)

| Condition | n record errors | AUROC conf-only | AUROC validation-aware | PR-AUC conf-only | PR-AUC validation-aware |
|---|---|---|---|---|---|
| natural | 23 | 0.818 | 0.922 | 0.567 | 0.728 |
| amount@20% | 53 | 0.623 | 0.883 | 0.490 | 0.814 |
| mixed@20% | 53 | 0.739 | 0.883 | 0.660 | 0.827 |

Validation as a detector of the inconsistencies PRINTED on the invoice (natural extraction): precision 0.952, recall 1.000 (tp 80, fp 4, fn 0).

Mixed corruption @20%: AUROC within subsets, separating printed inconsistency from reading errors:

| Subset | n | n errors | AUROC conf-only | AUROC validation-aware |
|---|---|---|---|---|
| printed-inconsistent invoices only | 80 | 24 | 0.679 | 0.862 |
| printed-consistent invoices only | 120 | 29 | 0.785 | 0.900 |

False-alarm rate (risk > 0.5) on correctly read but printed-inconsistent invoices: conf-only 0.089, validation-aware 0.107

### Table 10. Omission guard (filter/aggregate/compare questions; mean over seeds for injected conditions)

| Condition | omissions | warnings | caught | false warnings | precision | recall |
|---|---|---|---|---|---|---|
| natural | 0 | 0 | 0 | 0 | n/a | n/a |
| date_blank@5% | 64.0 | 115.0 | 64.0 | 51.0 | 0.544 | 1.000 |
| date_blank@20% | 148.0 | 217.3 | 148.0 | 69.3 | 0.681 | 1.000 |
| vendor_blank@5% | 57.0 | 243.3 | 57.0 | 186.3 | 0.235 | 1.000 |
| vendor_blank@20% | 134.0 | 250.0 | 134.0 | 116.0 | 0.536 | 1.000 |
| vendor_swap@5% | 56.7 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| vendor_swap@20% | 133.7 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| date_shift@5% | 25.3 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| date_shift@20% | 75.0 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |

### Table 11. Cluster-bootstrap 95% intervals (resampling the 33 vendor clusters, 2000 resamples; one 200-invoice collection)

| Quantity | Point | 95% CI |
|---|---|---|
| S0:primary | 0.946 | [0.926, 0.965] |
| S0:answer_ok | 0.946 | [0.926, 0.965] |
| S2+calc:primary | 0.524 | [0.453, 0.601] |
| S2+calc:answer_ok | 0.576 | [0.503, 0.655] |
| S3:primary | 0.934 | [0.912, 0.955] |
| S3:answer_ok | 0.934 | [0.912, 0.955] |
| S3-S2+calc:primary | 0.410 | [0.328, 0.485] |
| S0-S3:primary | 0.012 | [0.002, 0.026] |

### Table 12. Ablation: adding month / quarter / year words to the record chunks (removes the vocabulary gap with questions such as 'March 2026')

| Chunk text | S2+calc answer acc | S2+calc primary | BM25 Recall@5 | hybrid Recall@5 | primary n<5 | primary n=5 | primary n>5 |
|---|---|---|---|---|---|---|---|
| iso_dates_only (main tables) | 0.576 | 0.524 | 0.756 | 0.711 | 0.683 | 0.650 | 0.000 |
| with_month_quarter_year_words | 0.614 | 0.562 | 0.867 | 0.755 | 0.735 | 0.650 | 0.000 |

For reference, S3 (SQL over all records) scores 0.934 primary in the main (ISO-date) setting; its retrieval does not depend on chunk text.
