### Table 9. Detecting extraction errors at invoice level (cross-fitted risk models)

| Condition | n invoices with record errors | AUROC conf-only | AUROC validation-aware | PR-AUC conf-only | PR-AUC validation-aware |
|---|---|---|---|---|---|
| natural | 266 | 0.854 | 0.898 | 0.829 | 0.879 |
| amount@20% | 319 | 0.794 | 0.843 | 0.807 | 0.851 |
| mixed@20% | 322 | 0.835 | 0.885 | 0.844 | 0.888 |

Validation failure as a detector of a wrong record (natural extraction): precision 0.649, recall 0.271 (tp 72, fp 39, fn 194).

Accounting checks applied to the GOLD labels themselves (724 invoices): consistent 633, nif_invalid 55, unverifiable 26, vat_implausible 9, multiple_failures 1. Invoices that fail on gold are label noise or genuinely inconsistent invoices; the dataset provides no flag to tell which.
