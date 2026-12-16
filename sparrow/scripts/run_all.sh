#!/usr/bin/env bash
# Reproduce every Sparrow number in results/.  Run from the repository root; stages run SEQUENTIALLY (CPU, 4 cores).
set -euo pipefail
export PYTHONPATH=src OMP_THREAD_LIMIT=1
sudo apt-get install -y tesseract-ocr || apt-get install -y tesseract-ocr
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==$(grep ^torch== requirements.txt | cut -d= -f3 | sed 's/+cpu//')
pip install -r <(grep -v '^torch==' requirements.txt) pyarrow
python scripts/download_data.py                 # 1. dataset (~200 MB download -> 501 PNG pages)
python -m sparrowrag.ocr                        # 2. Tesseract OCR, split thousands groups merged       (~2 min)
python -m sparrowrag.tagger                     # 3. frozen LayoutLMv3-base features                    (~3-4 min)
python scripts/run_extraction.py                # 4. extraction: rules vs tagger, 5-fold + official split (~35 min)
python scripts/run_qa.py                        # 5. router, retrieval, S0/S2+calc/S3/S3-conf/S4, sweep  (~5 min)
python scripts/run_llm.py 60                    # 6. S1/S2 top-k RAG with Qwen2.5-1.5B on 64 questions   (~40 min)
python scripts/ablate_date_text.py              # 7. date-vocabulary ablation for the top-k baseline
python scripts/bootstrap_ci.py                  # 8. cluster-bootstrap intervals
python scripts/make_tables.py                   # 9. tables + figures from the measured JSON
