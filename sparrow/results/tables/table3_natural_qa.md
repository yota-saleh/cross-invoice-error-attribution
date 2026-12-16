### Table 3. Natural condition, all 534 test questions (structured systems)

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | right answer / wrong evidence | mean abs error (USD) | correct abstention |
|---|---|---|---|---|---|---|---|---|
| S0 | 484 | 0.872 | 0.872 | 0.998 | 0.975 | 0.000 | 0.000 | 1.000 |
| S2+calc | 484 | 0.283 | 0.256 | 0.694 | 0.364 | 0.027 | 29507.580 | 1.000 |
| S3 | 484 | 0.853 | 0.853 | 0.998 | 0.974 | 0.000 | 7985.758 | 1.000 |

Selective risk (error rate among answered questions) at matched coverage, natural condition:

| coverage % | S3-conf (confidence only) | S4 (validation-aware) |
|---|---|---|
| 100 | 0.021 | 0.021 |
| 90 | 0.021 | 0.021 |
| 80 | 0.018 | 0.018 |
| 70 | 0.014 | 0.020 |
| 50 | 0.019 | 0.019 |

AURC (lower is better): S3-conf 0.0167, S4 0.0170. Pool = the 472 questions that the gold-record system S0 answers correctly, so remaining errors are attributable to extraction, not to the intent router.

Only questions whose intent the router classified correctly (isolates extraction/retrieval from routing errors):

| System | n questions | n answerable | answer acc | primary acc |
|---|---|---|---|---|
| S0 | 465 | 422 | 1.000 | 1.000 |
| S2+calc | 465 | 422 | 0.325 | 0.294 |
| S3 | 465 | 422 | 0.979 | 0.979 |
