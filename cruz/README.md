# Error-aware hybrid RAG over invoices — Cruz & Castelli real receipts (dataset 3)

End-to-end, reproducible pipeline on 813 phone photographs of Portuguese receipts/invoices: **RapidOCR -> extraction -> validation (NIF check digits, plausibility) -> SQLite + seller entity resolution + hybrid retrieval -> intent router + SQL executor -> answers with evidence IDs -> evaluation**, plus a controlled error-injection study. Only the Cruz & Castelli dataset (Zenodo 6371710, CC-BY-4.0) is used here; datasets 1 (JNGB) and 2 (Sparrow) are separate packages.

* Results and honest limitations: **`RESULTS.md`** (read first). Metrics: **`METRICS.md`**. Dataset notes, audit, citation: **`DATASET.md`**.

## Layout
```
src/cruzrag/   ocr.py labels.py records.py tagger.py validate.py store.py retrieval.py qa.py questions.py inject.py risk.py rag.py llm.py pipeline.py evaluate.py evalx.py data.py
scripts/       download_data.py run_extraction.py run_qa.py run_llm.py ablate_date_text.py bootstrap_ci.py make_tables.py run_all.sh
checkpoints/   (download from the GitHub release, see the top-level README) tagger_{ll|hand}_s{seed}_f{fold}.pt  router_logreg.joblib  risk_models_gradient_boosting.joblib
data/processed questions_test.json (500)  questions_router_train.json (717)  folds.json  seller_clusters.json  records_*.json (extracted records)
results/       tables/*.md|csv  figures/*.png  *.json  predictions/*.jsonl.gz
```
Raw photographs, annotation files, OCR text and cached features are **not** included (real-document data; re-create with the scripts). Frozen LayoutLMv3 / bge-small / Qwen2.5 weights are downloaded from the Hugging Face Hub.

## Reproduce (CPU, 4 cores; stages run sequentially)
```bash
bash scripts/run_all.sh
```
Approx. wall-clock on 4 cores: download 1-2 min, OCR ~17 min, features ~7 min, extraction (5 folds x 3 runs) ~35 min, QA + sweep ~6 min, LLM baselines (49 questions x 2 systems) ~30 min.

## Using the checkpoints
```python
import torch; from cruzrag.tagger import Head
ck = torch.load("checkpoints/tagger_ll_s0_f0.pt", weights_only=False); m = Head(768 + 14); m.load_state_dict(ck["state"])   # ck["labels"], ck["train_ids"]
```
Fold `f` checkpoints were trained on documents whose fold != f (`data/processed/folds.json`).

## Privacy note
The extracted records and predictions contain seller and buyer tax numbers taken from a CC-BY-4.0 dataset of one company's receipts (buyer ids take only three values). Remove `nif_*` fields before any public release. Please credit: Cruz & Castelli (2022), doi/record https://zenodo.org/records/6371710.
