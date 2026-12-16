### Table 12. Ablation: adding month / quarter / year words to the record chunks (removes the vocabulary gap with questions such as 'March 2026')

| Chunk text | S2+calc answer acc | S2+calc primary | BM25 Recall@5 | hybrid Recall@5 | primary n<5 | primary n=5 | primary n>5 |
|---|---|---|---|---|---|---|---|
| iso_dates_only (main tables) | 0.576 | 0.524 | 0.756 | 0.711 | 0.683 | 0.650 | 0.000 |
| with_month_quarter_year_words | 0.614 | 0.562 | 0.867 | 0.755 | 0.735 | 0.650 | 0.000 |

For reference, S3 (SQL over all records) scores 0.934 primary in the main (ISO-date) setting; its retrieval does not depend on chunk text.
