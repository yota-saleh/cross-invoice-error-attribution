# Error-aware hybrid RAG over invoices — Sparrow / KatanaML (dataset 2)

End-to-end, reproducible pipeline on the Sparrow invoice images: **OCR -> extraction -> accounting validation -> SQLite + hybrid retrieval -> intent router + SQL executor -> answers with evidence IDs -> evaluation**, plus a controlled error-injection study. Only `katanaml-org/invoices-donut-data-v1` is used here (dataset 1, JNGB InvoiceBenchmark, is a separate package).

* Results and honest limitations: **`RESULTS.md`** (read first). Metrics: **`METRICS.md`**. Dataset notes, audit findings, citation: **`DATASET.md`**.

## Layout
```
src/sparrowrag/  ocr.py labels.py records.py tagger.py validate.py store.py retrieval.py qa.py questions.py inject.py risk.py rag.py llm.py pipeline.py evaluate.py evalx.py data.py
scripts/         download_data.py run_extraction.py run_qa.py run_llm.py ablate_date_text.py bootstrap_ci.py make_tables.py run_all.sh
checkpoints/     tagger_{ll|hand}_s{seed}_f{fold}.pt  tagger_ll_official_train_split.pt  router_logreg.joblib  risk_models_gradient_boosting.joblib
data/processed/  questions_test.json (534) questions_router_train.json (746) folds.json records_*.json ocr/ ground_truth.json (labels as downloaded)
results/         tables/*.md|csv  figures/*.png  *.json  predictions/*.jsonl.gz
```
Raw images and the frozen LayoutLMv3 / bge-small / Qwen2.5 weights are **not** included; scripts download them from the Hugging Face Hub (`microsoft/layoutlmv3-base`, `BAAI/bge-small-en-v1.5`, `Qwen/Qwen2.5-1.5B-Instruct`).

## Reproduce (CPU, 4 cores; stages run sequentially)
```bash
bash scripts/run_all.sh
```
Approx. wall-clock on 4 cores: download+prepare ~3 min, OCR 2 min, features 3-4 min, extraction (5 folds x 3 runs + official-split head) ~35 min, QA + sweep ~5 min, LLM baselines (64 questions x 2 systems) ~40 min. Date-vocabulary ablation: `python scripts/ablate_date_text.py` (~1 min).

## Using the checkpoints
```python
import torch; from sparrowrag.tagger import Head
ck = torch.load("checkpoints/tagger_ll_s0_f0.pt", weights_only=False); m = Head(768 + 13); m.load_state_dict(ck["state"])   # ck["labels"], ck["train_ids"]
```
Fold `f` checkpoints were trained on invoices whose fold != f (`data/processed/folds.json`). `router_logreg.joblib`: logistic regression over bge-small embeddings of entity-masked questions.
