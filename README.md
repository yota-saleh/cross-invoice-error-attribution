# Where Cross-Invoice Answers Go Wrong

Code, data splits, predictions and result tables for the paper

> **Where Cross-Invoice Answers Go Wrong: Attributing Extraction Errors in Retrieval-Augmented Question Answering over Invoice Collections**
> Aya S. Saleh, Ahmed Ebada, Khaled Shaalan, Aya M. Al-Zoghby (submitted to the Journal of Intelligent Information Systems, 2026).

The study asks why a total computed over many invoices is wrong. An answer counts as correct only when its value **and** its exact set of supporting invoices are right, and the monetary error of every returned sum is split exactly into three parts: wrong values on correctly selected invoices, extra invoices that should not have been counted, and required invoices that were omitted.

![Pipeline overview](docs/pipeline_overview.png)

## What is in this repository

```
jngb/       JNGB InvoiceBenchmark, 200 synthetic EUR invoices (Tesseract OCR)
sparrow/    Sparrow invoices by Katana ML, 493 synthetic USD invoices (Tesseract OCR)
cruz/       Cruz & Castelli, 724 real phone photographs of Portuguese receipts (RapidOCR)
paper_figures/   make_fig1.py (pipeline flowchart) and make_figures.py (Figures 2 and 3, drawn from the result tables)
docs/       pipeline overview (Figure 1 of the paper; AI-generated with ChatGPT)
```

Each corpus folder is a self-contained pipeline with the same layout:

| Folder | Contents |
| --- | --- |
| `src/<corpus>rag/` | OCR, weak labels, LayoutLMv3 + BiLSTM tagger, accounting validation, SQLite store, hybrid retrieval, router and executor, corruption, risk models, evaluation |
| `scripts/` | `run_all.sh` (every stage in order), extraction, QA and corruption sweep, language-model baselines, date-word ablation, bootstrap, tables |
| `data/processed/` | test and router-training questions with gold evidence sets, cross-fitting folds, extracted records |
| `results/` | per-question predictions, JSON results, Markdown/CSV tables and figures of the final run |
| `logs/` | logs of the final run |
| `RESULTS.md`, `METRICS.md`, `DATASET.md` | final tables, metric definitions, dataset notes |

The raw datasets and the pretrained models (`microsoft/layoutlmv3-base`, `BAAI/bge-small-en-v1.5`, `Qwen/Qwen2.5-1.5B-Instruct`) are not redistributed; the scripts download them.

## Main results (answer-and-evidence accuracy, answerable test questions)

| Corpus | S0 gold-input reference | S3 SQL over all records | S2+calc top-5 retrieval | S3 − S2+calc |
| --- | --- | --- | --- | --- |
| JNGB | 0.946 | 0.934 | 0.524 | 0.410 |
| Sparrow | 0.872 | 0.853 | 0.256 | 0.597 |
| Cruz & Castelli | 0.749 | 0.196 | 0.142 | 0.053 |

Full tables with 95% cluster-bootstrap intervals are in each corpus's `RESULTS.md`.

## Reproducing

Python 3.12 and a CPU are enough (no GPU was used). From a corpus folder:

```bash
cd jngb            # or sparrow, cruz
bash scripts/run_all.sh
```

`run_all.sh` installs the pinned requirements, downloads the dataset, and runs OCR, feature extraction, cross-fitted extraction, the QA systems and corruption sweep, the language-model baselines, the date-word ablation, the bootstrap and the tables. Approximate run times on a 4-core CPU are given in each corpus README; the language-model baselines are the slowest step (about 45–150 s per question with a 256-token output budget).

To redraw Figures 2 and 3 of the paper from the result tables:

```bash
python paper_figures/make_figures.py
```

## Trained models

The trained tagger heads, intent routers and risk models are not stored in this repository. The driver scripts above train them from the original data and write them to each corpus's `checkpoints/` folder (`jngb/checkpoints/`, `sparrow/checkpoints/`, `cruz/checkpoints/`).

## Data protection

The Cruz & Castelli receipts contain Portuguese tax identification numbers (NIF). In this repository every NIF in the derived records, OCR text, questions and predictions has been replaced by a consistent pseudonym (for example `NIF_3fa21c90`) with `cruz/scripts/mask_tax_ids.py`. Running the pipeline from the original Zenodo data regenerates the unmasked files locally.

## Datasets and licences

* JNGB InvoiceBenchmark, Hugging Face `jngb-labs/InvoiceBenchmark`, MIT licence.
* Sparrow invoices, Hugging Face `katanaml-org/invoices-donut-data-v1`, MIT licence; derived from Kozłowski and Weichbroth, *Samples of electronic invoices*, Mendeley Data, doi:10.17632/tnj49gpmtz.2, CC BY 4.0.
* Cruz and Castelli, *Dataset of invoices and receipts including annotation of relevant fields*, Zenodo, doi:10.5281/zenodo.6371710, CC BY 4.0.

The code in this repository is released under the MIT licence (see `LICENSE`).

## Citation

If you use this code or the question benchmarks, please cite the paper (see `CITATION.cff`). The full reference will be added after publication.

## Figure 1

Figure 1 of the paper (`paper_figures/Figure1_pipeline_AI.png`, also `docs/pipeline_overview.png`) is a schematic generated with ChatGPT (OpenAI) and is labelled as AI-generated. A code-drawn version of the same pipeline (`paper_figures/Figure1_pipeline_drawn.*`) is produced by `paper_figures/make_fig1.py`.
