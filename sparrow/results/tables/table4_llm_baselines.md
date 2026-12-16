### Table 4. Top-k RAG with a local LLM vs structured systems, stratified subset of 64 questions

| System | n answerable | answer acc | answer+evidence acc (primary) | evidence precision | evidence recall | mean abs error (USD) | s/question |
|---|---|---|---|---|---|---|---|
| S1 | 58 | 0.069 | 0.017 | 0.218 | 0.223 | 19488.236 | 121.249 |
| S2 | 58 | 0.241 | 0.138 | 0.378 | 0.313 | 12056.662 | 89.723 |
| S2+calc | 58 | 0.293 | 0.276 | 0.672 | 0.355 | 10559.877 | <0.01 |
| S3 | 58 | 0.931 | 0.931 | 1.000 | 0.982 | 0.000 | <0.01 |
| S0 | 58 | 0.931 | 0.931 | 1.000 | 0.982 | 0.000 | <0.01 |

S1/S2: Qwen2.5-1.5B-Instruct (CPU, greedy) over the top-5 retrieved invoices. Citation rate when answering: S1 1.000, S2 1.000
