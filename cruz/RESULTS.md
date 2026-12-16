# Final results: Cruz & Castelli

These tables are the output of the final run used in the paper (December 2026), after the corrected error decomposition and the 256-token language-model budget. They are copied unchanged from `results/tables/`, which `scripts/make_tables.py` regenerates from the JSON files in `results/`.

Note: the table numbers here are the pipeline's own numbering and differ from the table numbers in the paper.

### Table 1. Extraction on 724 usable receipts/invoices (exact match per field, whole collection incl. fields absent in gold), 5-fold cross-fitted

| Extractor | company | address | date | total | iva | invoice_number | nif_seller | nif_buyer | company (fuzzy>=88) | address (fuzzy>=88) | invoice_number (fuzzy>=88) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OCR + rules | 0.354 | 0.062 | 0.700 | 0.477 | 0.138 | 0.199 | 0.541 | 0.359 | 0.529 | 0.249 | 0.267 |
| Tagger, hand features only (1 seed) | 0.256 | 0.065 | 0.876 | 0.801 | 0.631 | 0.258 | 0.663 | 0.818 | 0.352 | 0.323 | 0.409 |
| Tagger, frozen LayoutLMv3 + hand (2 seeds) | 0.369 ± 0.010 | 0.084 ± 0.001 | 0.874 ± 0.001 | 0.872 ± 0.000 | 0.760 ± 0.001 | 0.265 ± 0.002 | 0.731 ± 0.001 | 0.855 ± 0.006 | 0.497 ± 0.008 | 0.399 ± 0.006 | 0.412 ± 0.008 |
| Ceiling: weak labels decoded from the same OCR | 0.575 | 0.117 | 0.890 | 0.941 | 0.855 | 0.307 | 0.805 | 0.917 | 0.732 | 0.496 | 0.493 |

Exact match restricted to receipts where the gold field is present (seed 0):

| Extractor | company | address | date | total | iva | invoice_number | nif_seller | nif_buyer |
|---|---|---|---|---|---|---|---|---|
| OCR + rules | 0.373 (n=687) | 0.039 (n=700) | 0.700 (n=724) | 0.477 (n=724) | 0.000 (n=622) | 0.186 (n=706) | 0.538 (n=692) | 0.320 (n=618) |
| Tagger LayoutLMv3 | 0.370 (n=687) | 0.060 (n=700) | 0.876 (n=724) | 0.872 (n=724) | 0.725 (n=622) | 0.254 (n=706) | 0.718 (n=692) | 0.856 (n=618) |
| Ceiling | 0.552 (n=687) | 0.087 (n=700) | 0.890 (n=724) | 0.941 (n=724) | 0.831 (n=622) | 0.289 (n=706) | 0.796 (n=692) | 0.903 (n=618) |

### Table 2. Retrieval ablation (k=5 distinct invoices)

Intent router accuracy on held-out phrasings: **0.836**

| Index | Retriever | Recall@5 (invoices) | Complete-evidence rate@5 | Lookup Recall@1 |
|---|---|---|---|---|
| extracted-record chunks (S2 index) | bm25 | 0.523 | 0.407 | 0.472 |
| extracted-record chunks (S2 index) | dense | 0.388 | 0.282 | 0.104 |
| extracted-record chunks (S2 index) | hybrid | 0.501 | 0.380 | 0.288 |
| OCR-text chunks (S1 index) | bm25 | 0.481 | 0.384 | 0.344 |
| OCR-text chunks (S1 index) | dense | 0.266 | 0.178 | 0.040 |
| OCR-text chunks (S1 index) | hybrid | 0.421 | 0.327 | 0.112 |

Complete-evidence rate@5 of the hybrid S2 index by number of invoices the answer needs:

| Stratum | n questions | complete-evidence rate@5 |
|---|---|---|
| n<5 | 216 | 0.449 |
| n=5 | 18 | 0.056 |
| n>5 | 91 | 0.000 |

### Table 3. Natural condition, all 500 test questions (structured systems)

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | right answer / wrong evidence | money answers within 5% | mean abs error (EUR) | correct abstention |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 450 | 0.776 | 0.749 | 0.860 | 0.856 | 0.027 | 0.749 | 0.509 | 0.860 |
| S2+calc | 450 | 0.193 | 0.142 | 0.407 | 0.291 | 0.051 | 0.251 | 297.191 | 0.680 |
| S3 | 450 | 0.253 | 0.196 | 0.511 | 0.521 | 0.058 | 0.321 | 271.136 | 0.680 |

Selective risk (error rate among answered questions) at matched coverage, natural condition:

| coverage % | S3-conf (confidence only) | S4 (validation-aware) |
|---|---|---|
| 100 | 0.551 | 0.551 |
| 90 | 0.521 | 0.517 |
| 80 | 0.476 | 0.476 |
| 70 | 0.433 | 0.445 |
| 50 | 0.256 | 0.256 |

AURC (lower is better): S3-conf 0.2946, S4 0.2919. Pool = the 392 questions that the gold-record system S0 answers correctly, so remaining errors are attributable to extraction, not to the intent router.

Only questions whose intent the router classified correctly (isolates extraction/retrieval from routing errors):

| System | n questions | n answerable | answer acc | primary acc |
|---|---|---|---|---|
| S0 | 418 | 380 | 0.918 | 0.887 |
| S2+calc | 418 | 380 | 0.229 | 0.168 |
| S3 | 418 | 380 | 0.300 | 0.232 |

### Table 4. Top-k RAG with a local LLM vs structured systems, stratified subset of 49 questions

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | mean abs error (EUR) | s/question |
|---|---|---|---|---|---|---|---|
| S1 | 44 | 0.205 | 0.000 | 0.083 | 0.141 | 414.581 | 147.695 |
| S2 | 44 | 0.227 | 0.045 | 0.383 | 0.366 | 551.341 | 45.078 |
| S2+calc | 44 | 0.182 | 0.136 | 0.413 | 0.263 | 996.650 | <0.01 |
| S3 | 44 | 0.341 | 0.227 | 0.531 | 0.510 | 68.285 | <0.01 |
| S0 | 44 | 0.705 | 0.705 | 0.854 | 0.855 | 0.000 | <0.01 |

S1/S2: Qwen2.5-1.5B-Instruct (CPU, greedy) over the top-5 retrieved invoices. Citation rate when answering: S1 0.795, S2 1.000

### Table 5. Record selection by top-k retrieval vs complete SQL search (same router, parser, validator, calculator)

| Intent | n answerable | S2+calc primary | S3 primary | S2+calc answer acc | S3 answer acc |
|---|---|---|---|---|---|
| lookup | 125 | 0.224 | 0.320 | 0.232 | 0.320 |
| filter | 90 | 0.011 | 0.011 | 0.011 | 0.011 |
| aggregate | 190 | 0.184 | 0.221 | 0.232 | 0.300 |
| compare | 45 | 0.000 | 0.111 | 0.289 | 0.356 |

By number of invoices the correct answer requires (k = 5):

| invoices needed | n answerable | S2+calc primary | S3 primary |
|---|---|---|---|
| n<5 | 341 | 0.188 | 0.246 |
| n=5 | 18 | 0.000 | 0.111 |
| n>5 | 91 | 0.000 | 0.022 |

### Table 6. S3 answer+evidence accuracy under controlled corruption (mean ± sd over 3 paired corruption seeds; natural extraction = 0.196)

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.193 ± 0.003 | 0.186 ± 0.003 | 0.170 ± 0.006 | 0.165 ± 0.005 |
| date_shift | 0.186 ± 0.001 | 0.170 ± 0.006 | 0.146 ± 0.010 | 0.135 ± 0.010 |
| date_blank | 0.181 ± 0.001 | 0.164 ± 0.009 | 0.139 ± 0.013 | 0.129 ± 0.013 |
| seller_swap | 0.180 ± 0.004 | 0.158 ± 0.007 | 0.134 ± 0.015 | 0.122 ± 0.012 |
| nif_error | 0.179 ± 0.001 | 0.154 ± 0.014 | 0.126 ± 0.011 | 0.116 ± 0.013 |
| id_blank | 0.194 ± 0.003 | 0.193 ± 0.002 | 0.185 ± 0.001 | 0.181 ± 0.001 |
| mixed | 0.187 ± 0.000 | 0.173 ± 0.004 | 0.151 ± 0.005 | 0.142 ± 0.003 |

S2+calc (top-k, seed 0 only):

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.142 | 0.133 | 0.127 | 0.124 |
| date_shift | 0.138 | 0.122 | 0.113 | 0.107 |
| date_blank | 0.136 | 0.118 | 0.102 | 0.098 |
| seller_swap | 0.131 | 0.102 | 0.091 | 0.093 |
| nif_error | 0.131 | 0.098 | 0.091 | 0.084 |
| id_blank | 0.147 | 0.140 | 0.142 | 0.138 |
| mixed | 0.138 | 0.129 | 0.122 | 0.124 |

Realized fraction of invoices actually corrupted (some corruptions cannot apply, e.g. dropping a row from a one-line invoice):

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.040 ± 0.002 | 0.091 ± 0.010 | 0.190 ± 0.008 | 0.289 ± 0.002 |
| date_shift | 0.037 ± 0.001 | 0.084 ± 0.010 | 0.180 ± 0.008 | 0.276 ± 0.006 |
| date_blank | 0.037 ± 0.001 | 0.084 ± 0.010 | 0.180 ± 0.008 | 0.276 ± 0.006 |
| seller_swap | 0.035 ± 0.002 | 0.083 ± 0.009 | 0.176 ± 0.005 | 0.264 ± 0.004 |
| nif_error | 0.033 ± 0.002 | 0.075 ± 0.007 | 0.163 ± 0.005 | 0.247 ± 0.002 |
| id_blank | 0.034 ± 0.006 | 0.080 ± 0.007 | 0.169 ± 0.004 | 0.261 ± 0.005 |
| mixed | 0.036 ± 0.002 | 0.087 ± 0.009 | 0.177 ± 0.007 | 0.268 ± 0.002 |

### Table 7. Sum questions for which S3 returned a sum: returned - gold = wrong values on shared records + extra records - omitted records (missing selected values count as 0; identity checked per question)

| Condition | n sums decomposed | excluded: non-numeric output | excluded: not a sum | abstained | mean |wrong values| (EUR) | mean |extra records| (EUR) | mean |omitted records| (EUR) | mean |total error| (EUR) |
|---|---|---|---|---|---|---|---|---|
| natural (no injection) | 23 | 10.0 | 0.0 | 22.0 | 27 | 820 | 159 | 923 |
| amount (20%, mean of seeds) | 23.0 | 10.0 | 0.0 | 22.0 | 38 | 832 | 159 | 922 |
| date_shift (20%, mean of seeds) | 22.0 | 8.7 | 0.0 | 24.3 | 28 | 880 | 327 | 1,005 |
| date_blank (20%, mean of seeds) | 22.0 | 8.0 | 0.0 | 25.0 | 33 | 671 | 392 | 1,015 |
| seller_swap (20%, mean of seeds) | 23.3 | 8.3 | 0.0 | 23.3 | 27 | 964 | 158 | 1,066 |
| nif_error (20%, mean of seeds) | 22.0 | 8.0 | 0.0 | 25.0 | 29 | 859 | 168 | 968 |
| id_blank (20%, mean of seeds) | 23.0 | 10.0 | 0.0 | 22.0 | 27 | 820 | 159 | 923 |
| mixed (20%, mean of seeds) | 23.0 | 7.7 | 0.0 | 24.3 | 30 | 803 | 233 | 949 |

### Table 8. Selective answering at matched coverage (corruption rate 20%; mean ± sd over 3 seeds)

| Error type @20% | coverage % | S3-conf selective risk | S4 selective risk |
|---|---|---|---|
| amount | 90 | 0.580 ± 0.011 | 0.576 ± 0.011 |
| amount | 70 | 0.504 ± 0.013 | 0.512 ± 0.009 |
| date_shift | 90 | 0.592 ± 0.014 | 0.590 ± 0.015 |
| date_shift | 70 | 0.530 ± 0.025 | 0.526 ± 0.023 |
| date_blank | 90 | 0.596 ± 0.018 | 0.595 ± 0.020 |
| date_blank | 70 | 0.527 ± 0.035 | 0.525 ± 0.033 |
| seller_swap | 90 | 0.622 ± 0.029 | 0.622 ± 0.029 |
| seller_swap | 70 | 0.565 ± 0.036 | 0.559 ± 0.038 |
| nif_error | 90 | 0.616 ± 0.017 | 0.613 ± 0.015 |
| nif_error | 70 | 0.548 ± 0.019 | 0.550 ± 0.018 |
| id_blank | 90 | 0.530 ± 0.001 | 0.530 ± 0.001 |
| id_blank | 70 | 0.451 ± 0.001 | 0.460 ± 0.007 |
| mixed | 90 | 0.581 ± 0.002 | 0.581 ± 0.002 |
| mixed | 70 | 0.512 ± 0.002 | 0.512 ± 0.002 |

AURC (lower is better):

| Error type @20% | S3-conf | S4 |
|---|---|---|
| amount | 0.369 ± 0.021 | 0.373 ± 0.024 |
| date_shift | 0.393 ± 0.020 | 0.389 ± 0.030 |
| date_blank | 0.407 ± 0.025 | 0.402 ± 0.040 |
| seller_swap | 0.398 ± 0.030 | 0.394 ± 0.036 |
| nif_error | 0.453 ± 0.010 | 0.409 ± 0.023 |
| id_blank | 0.311 ± 0.006 | 0.311 ± 0.002 |
| mixed | 0.379 ± 0.006 | 0.363 ± 0.004 |

### Table 9. Detecting extraction errors at invoice level (cross-fitted risk models)

| Condition | n invoices with record errors | AUROC conf-only | AUROC validation-aware | PR-AUC conf-only | PR-AUC validation-aware |
|---|---|---|---|---|---|
| natural | 266 | 0.854 | 0.898 | 0.829 | 0.879 |
| amount@20% | 319 | 0.794 | 0.843 | 0.807 | 0.851 |
| mixed@20% | 322 | 0.835 | 0.885 | 0.844 | 0.888 |

Validation failure as a detector of a wrong record (natural extraction): precision 0.649, recall 0.271 (tp 72, fp 39, fn 194).

Accounting checks applied to the GOLD labels themselves (724 invoices): consistent 633, nif_invalid 55, unverifiable 26, vat_implausible 9, multiple_failures 1. Invoices that fail on gold are label noise or genuinely inconsistent invoices; the dataset provides no flag to tell which.

### Table 10. Omission guard (filter/aggregate/compare questions; mean over seeds for injected conditions)

| Condition | omissions | warnings | caught | false warnings | precision | recall |
|---|---|---|---|---|---|---|
| natural | 193 | 300 | 193 | 107 | 0.643 | 1.000 |
| date_blank@5% | 204.3 | 300.0 | 204.3 | 95.7 | 0.681 | 1.000 |
| date_blank@20% | 237.7 | 300.0 | 237.7 | 62.3 | 0.792 | 1.000 |
| date_shift@5% | 200.3 | 300.0 | 200.3 | 99.7 | 0.668 | 1.000 |
| date_shift@20% | 227.7 | 300.0 | 227.7 | 72.3 | 0.759 | 1.000 |
| seller_swap@5% | 198.7 | 300.0 | 198.7 | 101.3 | 0.662 | 1.000 |
| seller_swap@20% | 220.0 | 300.0 | 220.0 | 80.0 | 0.733 | 1.000 |
| id_blank@5% | 193.0 | 300.0 | 193.0 | 107.0 | 0.643 | 1.000 |
| id_blank@20% | 193.0 | 300.0 | 193.0 | 107.0 | 0.643 | 1.000 |
| nif_error@5% | 203.0 | 300.0 | 203.0 | 97.0 | 0.677 | 1.000 |
| nif_error@20% | 232.0 | 300.0 | 232.0 | 68.0 | 0.773 | 1.000 |

### Table 11. Cluster-bootstrap 95% intervals (resampling the 122 seller clusters, 2000 resamples; one 724-receipt collection)

| Quantity | Point | 95% CI |
|---|---|---|
| S0:primary | 0.749 | [0.700, 0.798] |
| S0:answer_ok | 0.776 | [0.731, 0.819] |
| S2+calc:primary | 0.142 | [0.100, 0.194] |
| S2+calc:answer_ok | 0.193 | [0.149, 0.244] |
| S3:primary | 0.196 | [0.141, 0.262] |
| S3:answer_ok | 0.253 | [0.198, 0.317] |
| S3-S2+calc:primary | 0.053 | [0.021, 0.091] |
| S0-S3:primary | 0.553 | [0.484, 0.619] |

### Table 12. Ablation: adding month / quarter / year words to the record chunks (removes the vocabulary gap with questions such as 'March 2015')

| Chunk text | S2+calc answer acc | S2+calc primary | BM25 Recall@5 | hybrid Recall@5 | primary n<5 | primary n=5 | primary n>5 |
|---|---|---|---|---|---|---|---|
| iso_dates_only (main tables) | 0.193 | 0.142 | 0.523 | 0.501 | 0.188 | 0.000 | 0.000 |
| with_month_quarter_year_words | 0.187 | 0.138 | 0.557 | 0.520 | 0.182 | 0.000 | 0.000 |

For reference, S3 (SQL over all records) scores 0.196 primary in the main (ISO-date) setting; its retrieval does not depend on chunk text.
