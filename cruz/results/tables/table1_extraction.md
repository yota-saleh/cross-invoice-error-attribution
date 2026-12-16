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
