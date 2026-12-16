### Table 5. Record selection by top-k retrieval vs complete SQL search (same router, parser, validator, calculator)

| Intent | n answerable | S2+calc primary | S3 primary | S2+calc answer acc | S3 answer acc |
|---|---|---|---|---|---|
| lookup | 125 | 0.224 | 0.320 | 0.232 | 0.320 |
| filter | 90 | 0.011 | 0.011 | 0.011 | 0.011 |
| aggregate | 190 | 0.184 | 0.221 | 0.232 | 0.300 |
| compare | 45 | 0.000 | 0.111 | 0.289 | 0.356 |

By number of invoices the correct answer requires (k = 5):

| invoices needed | n answerable | S2+calc primary | S3 primary |
|---|---|---|---|
| n<5 | 341 | 0.188 | 0.246 |
| n=5 | 18 | 0.000 | 0.111 |
| n>5 | 91 | 0.000 | 0.022 |
