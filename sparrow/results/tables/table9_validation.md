### Table 9. Detecting extraction errors at invoice level (cross-fitted risk models)

| Condition | n invoices with record errors | AUROC conf-only | AUROC validation-aware | PR-AUC conf-only | PR-AUC validation-aware |
|---|---|---|---|---|---|
| natural | 82 | 0.518 | 0.523 | 0.251 | 0.325 |
| amount@20% | 157 | 0.479 | 0.779 | 0.349 | 0.787 |
| mixed@20% | 157 | 0.605 | 0.688 | 0.563 | 0.678 |

Validation failure as a detector of a wrong record (natural extraction): precision 1.000, recall 0.012 (tp 1, fp 0, fn 81).

Accounting checks applied to the GOLD labels themselves (493 invoices): consistent 433, unverifiable 36, item_missing_or_extra 11, item_amount_disagrees 11, net_total_disagrees 1, gross_total_disagrees 1. Invoices that fail on gold are label noise or genuinely inconsistent invoices; the dataset provides no flag to tell which.
