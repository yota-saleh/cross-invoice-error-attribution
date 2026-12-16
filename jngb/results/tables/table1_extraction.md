### Table 1. Extraction (exact match per field; one-to-one line-item F1), 200 invoices, 5-fold cross-fitted

| Extractor | invoice_id | vendor | recipient | date | subtotal | vat | discount | total | line-item F1 |
|---|---|---|---|---|---|---|---|---|---|
| OCR + regex | 1.000 | 0.955 | 0.940 | 1.000 | 1.000 | 0.995 | 1.000 | 0.995 | 0.949 |
| Tagger, hand features only (2 seeds) | 1.000 ± 0.000 | 0.930 ± 0.010 | 0.938 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.995 ± 0.000 | 0.972 ± 0.002 |
| Tagger, frozen LayoutLMv3 + hand (2 seeds) | 1.000 ± 0.000 | 0.955 ± 0.000 | 0.938 ± 0.002 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.000 | 0.974 ± 0.001 |
| Ceiling: weak labels decoded from the same OCR | 1.000 | 0.955 | 0.940 | 1.000 | 1.000 | 0.995 | 1.000 | 0.995 | 0.972 |
