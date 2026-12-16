### Table 4. Top-k RAG with a local LLM vs structured systems, stratified subset of 49 questions

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | mean abs error (EUR) | s/question |
|---|---|---|---|---|---|---|---|
| S1 | 44 | 0.205 | 0.000 | 0.083 | 0.141 | 414.581 | 147.695 |
| S2 | 44 | 0.227 | 0.045 | 0.383 | 0.366 | 551.341 | 45.078 |
| S2+calc | 44 | 0.182 | 0.136 | 0.413 | 0.263 | 996.650 | <0.01 |
| S3 | 44 | 0.341 | 0.227 | 0.531 | 0.510 | 68.285 | <0.01 |
| S0 | 44 | 0.705 | 0.705 | 0.854 | 0.855 | 0.000 | <0.01 |

S1/S2: Qwen2.5-1.5B-Instruct (CPU, greedy) over the top-5 retrieved invoices. Citation rate when answering: S1 0.795, S2 1.000
