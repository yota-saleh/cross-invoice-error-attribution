# Final results: Sparrow (Katana ML)

These tables are the output of the final run used in the paper (December 2026), after the corrected error decomposition and the 256-token language-model budget. They are copied unchanged from `results/tables/`, which `scripts/make_tables.py` regenerates from the JSON files in `results/`.

Note: the table numbers here are the pipeline's own numbering and differ from the table numbers in the paper.

### Table 1. Extraction on 493 usable invoices (exact match per field; one-to-one item F1), 5-fold cross-fitted

| Extractor | invoice_no | date | seller | client | seller_tax_id | client_tax_id | iban | net_total | vat_total | gross_total | item F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| OCR + layout rules | 0.998 | 1.000 | 0.945 | 0.961 | 0.986 | 0.996 | 0.594 | 0.996 | 0.998 | 0.998 | 0.950 |
| Tagger, hand features only (1 seed) | 0.998 | 1.000 | 0.945 | 0.961 | 0.986 | 0.996 | 0.594 | 0.996 | 0.998 | 0.998 | 0.950 |
| Tagger, frozen LayoutLMv3 + hand (2 seeds) | 0.998 ± 0.000 | 1.000 ± 0.000 | 0.945 ± 0.000 | 0.961 ± 0.000 | 0.986 ± 0.000 | 0.996 ± 0.000 | 0.594 ± 0.000 | 0.995 ± 0.001 | 0.993 ± 0.005 | 0.997 ± 0.001 | 0.946 ± 0.000 |
| Ceiling: weak labels decoded from the same OCR | 0.998 | 1.000 | 0.945 | 0.961 | 0.986 | 0.996 | 0.594 | 1.000 | 1.000 | 0.998 | 0.980 |

Official split view (tagger trained on the 417 official train invoices only):

| Split | Extractor | invoice_no | date | seller | client | seller_tax_id | client_tax_id | iban | net_total | vat_total | gross_total | item F1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| official test split (26 invoices) | ocr_layout_rules | 1.000 | 1.000 | 0.923 | 0.962 | 0.962 | 1.000 | 0.654 | 1.000 | 1.000 | 0.962 | 0.991 |
| official test split (26 invoices) | label_ceiling_given_ocr | 1.000 | 1.000 | 0.923 | 0.962 | 0.962 | 1.000 | 0.654 | 1.000 | 1.000 | 0.962 | 1.000 |
| official test split (26 invoices) | tagger_layoutlmv3_official_train | 1.000 | 1.000 | 0.923 | 0.962 | 0.962 | 1.000 | 0.654 | 1.000 | 0.962 | 0.962 | 0.991 |
| official validation split (50 invoices) | ocr_layout_rules | 1.000 | 1.000 | 0.980 | 1.000 | 0.980 | 1.000 | 0.660 | 1.000 | 1.000 | 1.000 | 0.960 |
| official validation split (50 invoices) | label_ceiling_given_ocr | 1.000 | 1.000 | 0.980 | 1.000 | 0.980 | 1.000 | 0.660 | 1.000 | 1.000 | 1.000 | 0.992 |
| official validation split (50 invoices) | tagger_layoutlmv3_official_train | 1.000 | 1.000 | 0.980 | 1.000 | 0.980 | 1.000 | 0.660 | 1.000 | 1.000 | 1.000 | 0.960 |

### Table 2. Retrieval ablation (k=5 distinct invoices)

Intent router accuracy on held-out phrasings: **0.871**

| Index | Retriever | Recall@5 (invoices) | Complete-evidence rate@5 | Lookup Recall@1 |
|---|---|---|---|---|
| extracted-record chunks (S2 index) | bm25 | 0.315 | 0.285 | 0.750 |
| extracted-record chunks (S2 index) | dense | 0.204 | 0.085 | 0.062 |
| extracted-record chunks (S2 index) | hybrid | 0.371 | 0.262 | 0.549 |
| OCR-text chunks (S1 index) | bm25 | 0.318 | 0.298 | 0.910 |
| OCR-text chunks (S1 index) | dense | 0.047 | 0.025 | 0.014 |
| OCR-text chunks (S1 index) | hybrid | 0.261 | 0.209 | 0.500 |

Complete-evidence rate@5 of the hybrid S2 index by number of invoices the answer needs:

| Stratum | n questions | complete-evidence rate@5 |
|---|---|---|
| n<5 | 97 | 0.103 |
| n=5 | 23 | 0.000 |
| n>5 | 220 | 0.000 |

### Table 3. Natural condition, all 534 test questions (structured systems)

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | right answer / wrong evidence | mean abs error (USD) | correct abstention |
|---|---|---|---|---|---|---|---|---|
| S0 | 484 | 0.872 | 0.872 | 0.998 | 0.975 | 0.000 | 0.000 | 1.000 |
| S2+calc | 484 | 0.283 | 0.256 | 0.694 | 0.364 | 0.027 | 29507.580 | 1.000 |
| S3 | 484 | 0.853 | 0.853 | 0.998 | 0.974 | 0.000 | 7985.758 | 1.000 |

Selective risk (error rate among answered questions) at matched coverage, natural condition:

| coverage % | S3-conf (confidence only) | S4 (validation-aware) |
|---|---|---|
| 100 | 0.021 | 0.021 |
| 90 | 0.021 | 0.021 |
| 80 | 0.018 | 0.018 |
| 70 | 0.014 | 0.020 |
| 50 | 0.019 | 0.019 |

AURC (lower is better): S3-conf 0.0167, S4 0.0170. Pool = the 472 questions that the gold-record system S0 answers correctly, so remaining errors are attributable to extraction, not to the intent router.

Only questions whose intent the router classified correctly (isolates extraction/retrieval from routing errors):

| System | n questions | n answerable | answer acc | primary acc |
|---|---|---|---|---|
| S0 | 465 | 422 | 1.000 | 1.000 |
| S2+calc | 465 | 422 | 0.325 | 0.294 |
| S3 | 465 | 422 | 0.979 | 0.979 |

### Table 4. Top-k RAG with a local LLM vs structured systems, stratified subset of 64 questions

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | mean abs error (USD) | s/question |
|---|---|---|---|---|---|---|---|
| S1 | 58 | 0.069 | 0.017 | 0.218 | 0.223 | 19488.236 | 121.249 |
| S2 | 58 | 0.241 | 0.138 | 0.378 | 0.313 | 12056.662 | 89.723 |
| S2+calc | 58 | 0.293 | 0.276 | 0.672 | 0.355 | 10559.877 | <0.01 |
| S3 | 58 | 0.931 | 0.931 | 1.000 | 0.982 | 0.000 | <0.01 |
| S0 | 58 | 0.931 | 0.931 | 1.000 | 0.982 | 0.000 | <0.01 |

S1/S2: Qwen2.5-1.5B-Instruct (CPU, greedy) over the top-5 retrieved invoices. Citation rate when answering: S1 1.000, S2 1.000

### Table 5. Record selection by top-k retrieval vs complete SQL search (same router, parser, validator, calculator)

| Intent | n answerable | S2+calc primary | S3 primary | S2+calc answer acc | S3 answer acc |
|---|---|---|---|---|---|
| lookup | 144 | 0.799 | 0.972 | 0.799 | 0.972 |
| filter | 100 | 0.030 | 0.970 | 0.030 | 0.970 |
| aggregate | 190 | 0.032 | 0.779 | 0.089 | 0.779 |
| compare | 50 | 0.000 | 0.560 | 0.040 | 0.560 |

By number of invoices the correct answer requires (k = 5):

| invoices needed | n answerable | S2+calc primary | S3 primary |
|---|---|---|---|
| n<5 | 241 | 0.515 | 0.946 |
| n=5 | 23 | 0.000 | 0.957 |
| n>5 | 220 | 0.000 | 0.741 |

### Table 6. S3 answer+evidence accuracy under controlled corruption (mean ± sd over 3 paired corruption seeds; natural extraction = 0.853)

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.846 ± 0.006 | 0.835 ± 0.007 | 0.816 ± 0.014 | 0.801 ± 0.017 |
| date_shift | 0.625 ± 0.048 | 0.507 ± 0.057 | 0.393 ± 0.027 | 0.350 ± 0.015 |
| date_blank | 0.692 ± 0.028 | 0.592 ± 0.029 | 0.484 ± 0.020 | 0.416 ± 0.008 |
| row_drop | 0.852 ± 0.002 | 0.851 ± 0.002 | 0.848 ± 0.001 | 0.846 ± 0.001 |
| seller_swap | 0.853 ± 0.000 | 0.852 ± 0.002 | 0.850 ± 0.001 | 0.847 ± 0.003 |
| id_blank | 0.813 ± 0.013 | 0.760 ± 0.031 | 0.667 ± 0.014 | 0.618 ± 0.008 |
| mixed | 0.752 ± 0.031 | 0.668 ± 0.024 | 0.570 ± 0.013 | 0.473 ± 0.006 |

S2+calc (top-k, seed 0 only):

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.256 | 0.256 | 0.252 | 0.254 |
| date_shift | 0.258 | 0.258 | 0.252 | 0.242 |
| date_blank | 0.273 | 0.277 | 0.275 | 0.264 |
| row_drop | 0.264 | 0.244 | 0.246 | 0.256 |
| seller_swap | 0.258 | 0.252 | 0.260 | 0.258 |
| id_blank | 0.250 | 0.248 | 0.236 | 0.211 |
| mixed | 0.252 | 0.254 | 0.254 | 0.242 |

Realized fraction of invoices actually corrupted (some corruptions cannot apply, e.g. dropping a row from a one-line invoice):

| Error type | 5% | 10% | 20% | 30% |
|---|---|---|---|---|
| amount | 0.041 ± 0.009 | 0.087 ± 0.010 | 0.183 ± 0.007 | 0.297 ± 0.024 |
| date_shift | 0.041 ± 0.009 | 0.087 ± 0.010 | 0.183 ± 0.007 | 0.297 ± 0.024 |
| date_blank | 0.041 ± 0.009 | 0.087 ± 0.010 | 0.183 ± 0.007 | 0.297 ± 0.024 |
| row_drop | 0.037 ± 0.008 | 0.080 ± 0.008 | 0.164 ± 0.006 | 0.257 ± 0.020 |
| seller_swap | 0.041 ± 0.009 | 0.087 ± 0.010 | 0.183 ± 0.007 | 0.297 ± 0.024 |
| id_blank | 0.041 ± 0.009 | 0.087 ± 0.010 | 0.183 ± 0.007 | 0.297 ± 0.024 |
| mixed | 0.041 ± 0.009 | 0.087 ± 0.011 | 0.180 ± 0.010 | 0.291 ± 0.028 |

### Table 7. Sum questions for which S3 returned a sum: returned - gold = wrong values on shared records + extra records - omitted records (missing selected values count as 0; identity checked per question)

| Condition | n sums decomposed | excluded: non-numeric output | excluded: not a sum | abstained | mean |wrong values| (USD) | mean |extra records| (USD) | mean |omitted records| (USD) | mean |total error| (USD) |
|---|---|---|---|---|---|---|---|---|
| natural (no injection) | 25 | 20.0 | 0.0 | 0.0 | 56,880 | 0 | 0 | 56,880 |
| amount (20%, mean of seeds) | 25.0 | 20.0 | 0.0 | 0.0 | 57,420 | 0 | 0 | 57,420 |
| date_shift (20%, mean of seeds) | 25.0 | 20.0 | 0.0 | 0.0 | 37,920 | 13,692 | 35,078 | 77,071 |
| date_blank (20%, mean of seeds) | 25.0 | 20.0 | 0.0 | 0.0 | 37,920 | 0 | 35,739 | 73,659 |
| row_drop (20%, mean of seeds) | 25.0 | 20.0 | 0.0 | 0.0 | 56,880 | 0 | 0 | 56,880 |
| seller_swap (20%, mean of seeds) | 25.0 | 20.0 | 0.0 | 0.0 | 56,880 | 0 | 0 | 56,880 |
| id_blank (20%, mean of seeds) | 25.0 | 20.0 | 0.0 | 0.0 | 56,880 | 0 | 0 | 56,880 |
| mixed (20%, mean of seeds) | 25.0 | 20.0 | 0.0 | 0.0 | 56,883 | 503 | 3,026 | 60,289 |

### Table 8. Selective answering at matched coverage (corruption rate 20%; mean ± sd over 3 seeds)

| Error type @20% | coverage % | S3-conf selective risk | S4 selective risk |
|---|---|---|---|
| amount | 90 | 0.059 ± 0.017 | 0.053 ± 0.013 |
| amount | 70 | 0.033 ± 0.006 | 0.035 ± 0.007 |
| date_shift | 90 | 0.405 ± 0.026 | 0.412 ± 0.024 |
| date_shift | 70 | 0.359 ± 0.024 | 0.381 ± 0.020 |
| date_blank | 90 | 0.287 ± 0.019 | 0.289 ± 0.020 |
| date_blank | 70 | 0.261 ± 0.022 | 0.276 ± 0.021 |
| row_drop | 90 | 0.027 ± 0.001 | 0.026 ± 0.002 |
| row_drop | 70 | 0.021 ± 0.002 | 0.027 ± 0.003 |
| seller_swap | 90 | 0.025 ± 0.001 | 0.025 ± 0.001 |
| seller_swap | 70 | 0.019 ± 0.002 | 0.026 ± 0.002 |
| id_blank | 90 | 0.201 ± 0.016 | 0.196 ± 0.010 |
| id_blank | 70 | 0.121 ± 0.025 | 0.114 ± 0.025 |
| mixed | 90 | 0.217 ± 0.019 | 0.215 ± 0.021 |
| mixed | 70 | 0.160 ± 0.038 | 0.176 ± 0.046 |

AURC (lower is better):

| Error type @20% | S3-conf | S4 |
|---|---|---|
| amount | 0.038 ± 0.010 | 0.029 ± 0.003 |
| date_shift | 0.251 ± 0.019 | 0.263 ± 0.014 |
| date_blank | 0.193 ± 0.022 | 0.194 ± 0.015 |
| row_drop | 0.029 ± 0.003 | 0.022 ± 0.003 |
| seller_swap | 0.025 ± 0.004 | 0.024 ± 0.003 |
| id_blank | 0.075 ± 0.010 | 0.074 ± 0.010 |
| mixed | 0.128 ± 0.014 | 0.131 ± 0.026 |

### Table 9. Detecting extraction errors at invoice level (cross-fitted risk models)

| Condition | n invoices with record errors | AUROC conf-only | AUROC validation-aware | PR-AUC conf-only | PR-AUC validation-aware |
|---|---|---|---|---|---|
| natural | 82 | 0.518 | 0.523 | 0.251 | 0.325 |
| amount@20% | 157 | 0.479 | 0.779 | 0.349 | 0.787 |
| mixed@20% | 157 | 0.605 | 0.688 | 0.563 | 0.678 |

Validation failure as a detector of a wrong record (natural extraction): precision 1.000, recall 0.012 (tp 1, fp 0, fn 81).

Accounting checks applied to the GOLD labels themselves (493 invoices): consistent 433, unverifiable 36, item_missing_or_extra 11, item_amount_disagrees 11, net_total_disagrees 1, gross_total_disagrees 1. Invoices that fail on gold are label noise or genuinely inconsistent invoices; the dataset provides no flag to tell which.

### Table 10. Omission guard (filter/aggregate/compare questions; mean over seeds for injected conditions)

| Condition | omissions | warnings | caught | false warnings | precision | recall |
|---|---|---|---|---|---|---|
| natural | 23 | 0 | 0 | 0 | n/a | 0.000 |
| date_blank@5% | 120.7 | 320.0 | 119.7 | 200.3 | 0.374 | 0.992 |
| date_blank@20% | 230.0 | 320.0 | 229.0 | 91.0 | 0.716 | 0.996 |
| date_shift@5% | 108.7 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| date_shift@20% | 225.3 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| seller_swap@5% | 23.0 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| seller_swap@20% | 23.0 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| id_blank@5% | 24.0 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |
| id_blank@20% | 29.7 | 0.0 | 0.0 | 0.0 | n/a | 0.000 |

### Table 11. Cluster-bootstrap 95% intervals (resampling the 12 invoice-year clusters, 2000 resamples; one 493-invoice collection)

| Quantity | Point | 95% CI |
|---|---|---|
| S0:primary | 0.872 | [0.842, 0.899] |
| S0:answer_ok | 0.872 | [0.842, 0.899] |
| S2+calc:primary | 0.256 | [0.219, 0.291] |
| S2+calc:answer_ok | 0.283 | [0.250, 0.317] |
| S3:primary | 0.853 | [0.826, 0.883] |
| S3:answer_ok | 0.853 | [0.826, 0.883] |
| S3-S2+calc:primary | 0.597 | [0.564, 0.632] |
| S0-S3:primary | 0.019 | [0.000, 0.041] |

### Table 12. Ablation: adding month / quarter / year words to the record chunks (removes the vocabulary gap with questions such as 'March 2015')

| Chunk text | S2+calc answer acc | S2+calc primary | BM25 Recall@5 | hybrid Recall@5 | primary n<5 | primary n=5 | primary n>5 |
|---|---|---|---|---|---|---|---|
| iso_dates_only (main tables) | 0.283 | 0.256 | 0.315 | 0.371 | 0.515 | 0.000 | 0.000 |
| with_month_quarter_year_words | 0.457 | 0.403 | 0.674 | 0.602 | 0.747 | 0.652 | 0.000 |

For reference, S3 (SQL over all records) scores 0.853 primary in the main (ISO-date) setting; its retrieval does not depend on chunk text.
