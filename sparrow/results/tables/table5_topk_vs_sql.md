### Table 5. Record selection by top-k retrieval vs complete SQL search (same router, parser, validator, calculator)

| Intent | n answerable | S2+calc primary | S3 primary | S2+calc answer acc | S3 answer acc |
|---|---|---|---|---|---|
| lookup | 144 | 0.799 | 0.972 | 0.799 | 0.972 |
| filter | 100 | 0.030 | 0.970 | 0.030 | 0.970 |
| aggregate | 190 | 0.032 | 0.779 | 0.089 | 0.779 |
| compare | 50 | 0.000 | 0.560 | 0.040 | 0.560 |

By number of invoices the correct answer requires (k = 5):

| invoices needed | n answerable | S2+calc primary | S3 primary |
|---|---|---|---|
| n<5 | 241 | 0.515 | 0.946 |
| n=5 | 23 | 0.000 | 0.957 |
| n>5 | 220 | 0.000 | 0.741 |
