# Dataset used: JNGB InvoiceBenchmark

* Link: https://huggingface.co/datasets/jngb-labs/InvoiceBenchmark  (MIT licence)
* Author: Jakob Neugebauer (jngb-labs), 2026. 200 **synthetic** invoices; PNG, PDF and Markdown renderings, ground-truth JSON, manifest, generator (`invoice_generator.py`).
* Controlled dimensions: VAT phrasing (4), discount phrasing (5), number format english/german/swiss (3), layout table/paragraph/mixed (3), consistency correct/subtotal_error/total_error (60/20/20%), edge cases (10%). EUR only; 32 vendors; 15 recipients; invoice dates 2026-01-01 .. 2026-04-15.
* Download: `python scripts/download_data.py` (the raw data is **not** redistributed in the ZIPs).
* Citation requested by the author:
  `Neugebauer, J. (2026). InvoiceBenchmark: A Controlled Corpus for Measuring LLM Invoice Processing Accuracy. https://www.jngb.online/notes/06-too-dangerous-to-release`

## What we derive from it
* **Printed gold** (`src/jngbrag/data.py`): what is really printed (see METRICS.md). Verified: running our validator on printed gold reproduces the dataset's `consistency` flag exactly (118 consistent + 2 unverifiable + 40 subtotal errors + 40 total errors, 0 mismatches).
* **Weak token labels** for the tagger, by aligning printed gold to OCR words; round-trip check against printed gold gives the "ceiling" row of Table 1.
* **Question benchmark** (`src/jngbrag/questions.py`): 562 held-out-phrasing test questions + 753 router-training questions, generated from printed gold; saved in `data/processed/questions_*.json`.
