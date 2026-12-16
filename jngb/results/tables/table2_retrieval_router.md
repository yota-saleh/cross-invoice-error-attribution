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
