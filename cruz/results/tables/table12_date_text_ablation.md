### Table 12. Ablation: adding month / quarter / year words to the record chunks (removes the vocabulary gap with questions such as 'March 2015')

| Chunk text | S2+calc answer acc | S2+calc primary | BM25 Recall@5 | hybrid Recall@5 | primary n<5 | primary n=5 | primary n>5 |
|---|---|---|---|---|---|---|---|
| iso_dates_only (main tables) | 0.193 | 0.142 | 0.523 | 0.501 | 0.188 | 0.000 | 0.000 |
| with_month_quarter_year_words | 0.187 | 0.138 | 0.557 | 0.520 | 0.182 | 0.000 | 0.000 |

For reference, S3 (SQL over all records) scores 0.196 primary in the main (ISO-date) setting; its retrieval does not depend on chunk text.
