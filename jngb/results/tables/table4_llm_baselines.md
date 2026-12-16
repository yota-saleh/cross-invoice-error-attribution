### Table 4. Top-k RAG with a local LLM vs structured systems, stratified subset of 100 questions

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | mean abs error (EUR) | s/question |
|---|---|---|---|---|---|---|---|
| S1 | 89 | 0.292 | 0.056 | 0.545 | 0.658 | 183779.726 | 98.232 |
| S2 | 89 | 0.360 | 0.180 | 0.647 | 0.609 | 212399.557 | 86.313 |
| S2+calc | 89 | 0.517 | 0.449 | 0.831 | 0.674 | 33989.621 | <0.01 |
| S3 | 89 | 0.933 | 0.933 | 1.000 | 1.000 | 0.000 | <0.01 |
| S0 | 89 | 0.944 | 0.944 | 1.000 | 1.000 | 0.000 | <0.01 |

S1/S2: Qwen2.5-1.5B-Instruct (CPU, greedy) over the top-5 retrieved invoices. Citation rate when answering: S1 0.976, S2 0.989
