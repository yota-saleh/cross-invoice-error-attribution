### Table 3. Natural condition, all 562 test questions (structured systems)

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | right answer / wrong evidence | mean abs error (EUR) | correct abstention |
|---|---|---|---|---|---|---|---|---|
| S0 | 502 | 0.946 | 0.946 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| S2+calc | 502 | 0.576 | 0.524 | 0.829 | 0.695 | 0.052 | 34246.189 | 1.000 |
| S3 | 502 | 0.934 | 0.934 | 1.000 | 1.000 | 0.000 | 761.907 | 1.000 |

Selective risk (error rate among answered questions) at matched coverage, natural condition:

| coverage % | S3-conf (confidence only) | S4 (validation-aware) |
|---|---|---|
| 100 | 0.013 | 0.013 |
| 90 | 0.012 | 0.012 |
| 80 | 0.011 | 0.011 |
| 70 | 0.012 | 0.012 |
| 50 | 0.013 | 0.008 |

AURC (lower is better): S3-conf 0.0079, S4 0.0069. Pool = the 535 questions that the gold-record system S0 answers correctly, so remaining errors are attributable to extraction, not to the intent router.

Only questions whose intent the router classified correctly (isolates extraction/retrieval from routing errors):

| System | n questions | n answerable | answer acc | primary acc |
|---|---|---|---|---|
| S0 | 524 | 475 | 1.000 | 1.000 |
| S2+calc | 524 | 475 | 0.608 | 0.554 |
| S3 | 524 | 475 | 0.987 | 0.987 |
