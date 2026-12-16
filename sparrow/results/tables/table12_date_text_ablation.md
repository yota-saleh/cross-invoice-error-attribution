### Table 12. Ablation: adding month / quarter / year words to the record chunks (removes the vocabulary gap with questions such as 'March 2015')

| Chunk text | S2+calc answer acc | S2+calc primary | BM25 Recall@5 | hybrid Recall@5 | primary n<5 | primary n=5 | primary n>5 |
|---|---|---|---|---|---|---|---|
| iso_dates_only (main tables) | 0.283 | 0.256 | 0.315 | 0.371 | 0.515 | 0.000 | 0.000 |
| with_month_quarter_year_words | 0.457 | 0.403 | 0.674 | 0.602 | 0.747 | 0.652 | 0.000 |

For reference, S3 (SQL over all records) scores 0.853 primary in the main (ISO-date) setting; its retrieval does not depend on chunk text.
