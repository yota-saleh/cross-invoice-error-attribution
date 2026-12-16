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
