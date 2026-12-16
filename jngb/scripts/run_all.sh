#!/usr/bin/env bash
# Reproduce every number in results/.  Run from the repository root; stages run SEQUENTIALLY (CPU only, 4 cores).
set -euo pipefail
export PYTHONPATH=src OMP_THREAD_LIMIT=1
sudo apt-get install -y tesseract-ocr || apt-get install -y tesseract-ocr      # Tesseract 5.x
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==$(grep ^torch== requirements.txt | cut -d= -f3 | sed 's/+cpu//')
pip install -r <(grep -v '^torch==' requirements.txt)
python scripts/download_data.py                 # 1. dataset (~40 MB)
python -m jngbrag.ocr                           # 2. Tesseract OCR with word boxes / confidences      (~35 s)
python -m jngbrag.tagger                        # 3. frozen LayoutLMv3-base features                  (~1-2 min)
python scripts/run_extraction.py                # 4. extraction: regex vs tagger, 5-fold x 2 seeds   (~25 min on 4 cores)
python scripts/run_qa.py                        # 5. router, retrieval, S0/S2+calc/S3/S3-conf/S4, corruption sweep (~6 min)
python scripts/run_llm.py 100                   # 6. S1/S2 top-k RAG with Qwen2.5-1.5B on 100 questions (~1-1.5 h)
python scripts/ablate_date_text.py              # 7. date-vocabulary ablation for the top-k baseline
python scripts/bootstrap_ci.py                  # 8. cluster-bootstrap intervals
python scripts/make_tables.py                   # 9. tables + figures from the measured JSON
