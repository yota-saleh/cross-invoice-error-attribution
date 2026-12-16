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
