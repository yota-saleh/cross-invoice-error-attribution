# Dataset used: Sparrow / KatanaML invoices (dataset 2)

* Link: https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1 (card: MIT). 501 rows: train 425, validation 50, test 26 (the card says "500 documents").
* Origin (per the card): Kozłowski, M. & Weichbroth, P. (2021), *Samples of electronic invoices*, Mendeley Data V2, doi:10.17632/tnj49gpmtz.2 (https://data.mendeley.com/datasets/tnj49gpmtz). Mendeley describes the invoices as **auto-generated programmatically** (product data scraped from online marketplaces). Annotation/Donut preparation: Katana ML. **All invoices are synthetic.** The original Mendeley license was not checked; the card states MIT.
* Page images: 2481 x 3508 px, one invoice template (Seller/Client blocks, ITEMS table, SUMMARY table); amounts in USD with decimal commas and space thousands separators; dates MM/DD/YYYY (verified: the first field is never > 12); VAT always 10%.
* Download: `python scripts/download_data.py` (raw data is **not** redistributed in the ZIPs).

## Audit findings that shaped the study (measured)
* 500 labels are usable after normalising irregular records (10 flat records and 2 labels with a `None` wrapper repaired, 1 unusable record removed); **493** have an invoice number, date, seller, gross total and at least one item and form the collection (417/50/26 per official split).
* **No seller or client repeats** (500 distinct sellers) => vendor-level aggregation is impossible; cross-invoice questions use periods (month/quarter/year), amounts and rankings. Dates span 2011-2021 (about 4 invoices per month, 45-57 per year), so period questions need many more invoices than k = 5.
* Label arithmetic: net+VAT = gross holds for 492 of 493 gross totals checked; item-level sums fail on about 5% of labels (see Table 9 of RESULTS.md) -- Sparrow has no flag separating label noise from inconsistent invoices.
* IBANs and tax ids are long alphanumeric strings that Tesseract misreads often (IBAN exact match 0.594); no question uses IBANs.
