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
