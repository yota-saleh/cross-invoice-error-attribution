# Error-aware hybrid RAG over invoices — JNGB InvoiceBenchmark (dataset 1)

End-to-end, reproducible pipeline: invoice **images -> OCR -> field/line-item extraction -> accounting validation -> SQLite + hybrid retrieval -> intent router + SQL executor -> answers with evidence IDs -> evaluation**, plus a controlled error-injection study. Only the dataset `jngb-labs/InvoiceBenchmark` (200 synthetic invoices, MIT) is used; other datasets are run separately.

* Results and honest limitations: **`RESULTS.md`** (read first). Metric definitions: **`METRICS.md`**. Dataset notes/citation: **`DATASET.md`**.

## Layout
```
src/jngbrag/   ocr.py  labels.py  records.py  tagger.py  validate.py  store.py  retrieval.py  qa.py
               questions.py  inject.py  risk.py  rag.py  llm.py  pipeline.py  evaluate.py  evalx.py  data.py
scripts/       download_data.py  run_extraction.py  run_qa.py  run_llm.py  ablate_date_text.py  bootstrap_ci.py  make_tables.py  run_all.sh
checkpoints/   (download from the GitHub release, see the top-level README) tagger_{ll|hand}_s{seed}_f{fold}.pt   (BiLSTM heads; ll = LayoutLMv3 features + hand, hand = hand features only)
               router_logreg.joblib  risk_models_gradient_boosting.joblib
data/processed questions_test.json (562)  questions_router_train.json (753)  folds.json  records_*.json (extracted records)  ocr/ (Tesseract output)
results/       tables/*.md|csv  figures/*.png  *.json  predictions/*.jsonl.gz (per-question predictions)
```
The raw dataset and the frozen LayoutLMv3 / bge-small / Qwen2.5 weights are **not** included: they are downloaded from the Hugging Face Hub by the scripts (`microsoft/layoutlmv3-base`, `BAAI/bge-small-en-v1.5`, `Qwen/Qwen2.5-1.5B-Instruct`).

## Reproduce (CPU, 4 cores; run the stages sequentially)
```bash
bash scripts/run_all.sh          # installs, downloads the dataset, runs every stage, builds tables/figures
```
Approximate wall-clock on 4 cores: OCR 35 s, features 1-2 min, extraction (2 seeds x 2 variants x 5 folds) ~25 min, QA + sweep ~6 min, LLM baselines (100 questions x 2 systems) ~65 min.
Seeds: folds and question generation are seeded (`config.py`, `questions.py`); results should reproduce up to floating-point/library-version differences (versions in `requirements.txt`).

## Using the checkpoints
```python
import torch; from jngbrag.tagger import Head
ck = torch.load("checkpoints/tagger_ll_s0_f0.pt"); m = Head(768 + 13); m.load_state_dict(ck["state"])   # ck["labels"] = label names
import joblib; router = joblib.load("checkpoints/router_logreg.joblib")   # LR over bge-small embeddings of entity-masked questions
```
Fold `f` checkpoints were trained on the invoices whose fold != f (ids in `ck["train_ids"]`).

## Not included / caveats
Per-question predictions for the sweep conditions contain S3 only (S2+calc sweep results are aggregated in `results/qa_results.json`). All numbers are specific to this synthetic dataset; see **Limitations** in `RESULTS.md`.
