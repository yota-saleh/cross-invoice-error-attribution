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
