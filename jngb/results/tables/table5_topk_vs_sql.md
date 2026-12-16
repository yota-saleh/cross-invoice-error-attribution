### Table 5. Record selection by top-k retrieval vs complete SQL search (same router, parser, validator, calculator)

| Intent | n answerable | S2+calc primary | S3 primary | S2+calc answer acc | S3 answer acc |
|---|---|---|---|---|---|
| lookup | 138 | 0.790 | 0.993 | 0.790 | 0.993 |
| filter | 100 | 0.370 | 1.000 | 0.370 | 1.000 |
| aggregate | 150 | 0.447 | 0.807 | 0.493 | 0.807 |
| compare | 50 | 0.020 | 0.960 | 0.360 | 0.960 |
| validate | 64 | 0.766 | 0.984 | 0.797 | 0.984 |

By number of invoices the correct answer requires (k = 5):

| invoices needed | n answerable | S2+calc primary | S3 primary |
|---|---|---|---|
| n<5 | 366 | 0.683 | 0.943 |
| n=5 | 20 | 0.650 | 0.900 |
| n>5 | 116 | 0.000 | 0.914 |
