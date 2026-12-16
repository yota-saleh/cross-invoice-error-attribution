### Table 3. Natural condition, all 500 test questions (structured systems)

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | right answer / wrong evidence | money answers within 5% | mean abs error (EUR) | correct abstention |
|---|---|---|---|---|---|---|---|---|---|
| S0 | 450 | 0.776 | 0.749 | 0.860 | 0.856 | 0.027 | 0.749 | 0.509 | 0.860 |
| S2+calc | 450 | 0.193 | 0.142 | 0.407 | 0.291 | 0.051 | 0.251 | 297.191 | 0.680 |
| S3 | 450 | 0.253 | 0.196 | 0.511 | 0.521 | 0.058 | 0.321 | 271.136 | 0.680 |

Selective risk (error rate among answered questions) at matched coverage, natural condition:

| coverage % | S3-conf (confidence only) | S4 (validation-aware) |
|---|---|---|
| 100 | 0.551 | 0.551 |
| 90 | 0.521 | 0.517 |
| 80 | 0.476 | 0.476 |
| 70 | 0.433 | 0.445 |
| 50 | 0.256 | 0.256 |

AURC (lower is better): S3-conf 0.2946, S4 0.2919. Pool = the 392 questions that the gold-record system S0 answers correctly, so remaining errors are attributable to extraction, not to the intent router.

Only questions whose intent the router classified correctly (isolates extraction/retrieval from routing errors):

| System | n questions | n answerable | answer acc | primary acc |
|---|---|---|---|---|
| S0 | 418 | 380 | 0.918 | 0.887 |
| S2+calc | 418 | 380 | 0.229 | 0.168 |
| S3 | 418 | 380 | 0.300 | 0.232 |
