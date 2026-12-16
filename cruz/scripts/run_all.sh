#!/usr/bin/env bash
# Reproduce every Cruz & Castelli number in results/.  Run from the repository root; stages run SEQUENTIALLY (CPU, 4 cores).
set -euo pipefail
export PYTHONPATH=src
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==$(grep ^torch== requirements.txt | cut -d= -f3 | sed 's/+cpu//')
pip install -r <(grep -v '^torch==' requirements.txt) requests
python scripts/download_data.py                 # 1. dataset (~410 MB)
python -m cruzrag.ocr                           # 2. RapidOCR on the phone photos -> word boxes           (~17 min)
python -m cruzrag.tagger                        # 3. frozen LayoutLMv3-base features                       (~7 min)
python scripts/run_extraction.py                # 4. extraction: rules vs tagger, 5-fold x 3 runs         (~35 min)
python scripts/run_qa.py                        # 5. router, retrieval, S0/S2+calc/S3/S3-conf/S4, sweep   (~6 min)
python scripts/run_llm.py 49                    # 6. S1/S2 top-k RAG with Qwen2.5-1.5B on 49 questions   (~30 min)
python scripts/ablate_date_text.py              # 7. date-vocabulary ablation for the top-k baseline
python scripts/bootstrap_ci.py                  # 8. cluster-bootstrap intervals
python scripts/make_tables.py                   # 9. tables + figures from the measured JSON
