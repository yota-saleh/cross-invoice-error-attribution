# Dataset used: Cruz & Castelli invoices and receipts (dataset 3)

* Record: https://zenodo.org/records/6371710 — *Dataset of invoices and receipts including annotation of relevant fields*, Francisco Cruz and Mauro Castelli, published 2022-03-21, **license CC-BY-4.0** (attribution required; cite the record above).
* Content (per the record): **813 images of invoices and receipts of a private company, in Portuguese**, plus one annotation file per image (seller name, seller address, seller tax id, buyer tax id, date, total amount, tax amount, document reference). Files: `1_Images.zip` (about 410 MB, 813 JPEGs) and `2_Annotations_Json.zip`.
* **Real documents, photographed with a phone**: portrait JPEGs of 2448x3264 to 3000x4000 px, no rotation tags; mostly small retail receipts (median total EUR 13.00, max EUR 544.96). **There are no line items.**
* Download: `python scripts/download_data.py` (raw data is **not** redistributed in the ZIPs). Buyer tax ids take only three distinct values (the documents belong to one or two buyers); they appear in the stored annotations/records and should be treated as sensitive in any further publication.

## What we derive from it (audit, measured)
* **Usable collection: 724 documents.** Dropped: unparsable date (12), no total (1), neither company nor seller NIF, and exact duplicates (same seller, invoice number, date, total). Dates were normalised from about eight formats (day-first); totals/VAT parsed from comma or dot decimals; tax ids reduced to digits.
* **Seller entity resolution** by tax id (and fuzzy company name when absent): **263 sellers**, 111 with >= 2 receipts, 28 with >= 5, 10 with >= 10 (largest: Pingo Doce, 54). Dates span 2017-08-15 to 2019-12-17 with 542 of 724 in 2019, so period questions are meaningful mainly for 2019 and for whole years.
* **Gold label quality**: 692 documents have a seller NIF, of which **56 fail the Portuguese mod-11 check digit** (annotation typos or non-standard numbers); 615 have a VAT amount, 687 a company, 706 an invoice number.
* **OCR is the dominant difficulty.** Tesseract (Portuguese) found only 26-48% of key fields in a 40-image test; **RapidOCR found 84%** and is used here (a deliberate change from the Tesseract used for datasets 1-2). OCR text lines are split into word boxes proportionally.
* **Question benchmark** (`data/processed/questions_test.json`): 500 test questions (450 answerable) + 717 router-training questions, generated from the annotations; invoice numbers are quoted in the question text.
