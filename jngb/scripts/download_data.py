"""Download the JNGB InvoiceBenchmark dataset (images, PDFs, markdown, ground truth, generator).
Source : https://huggingface.co/datasets/jngb-labs/InvoiceBenchmark   (MIT licence)
Author : Jakob Neugebauer (jngb-labs), 2026.  Please cite the dataset if you use it."""
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

target = Path(__file__).resolve().parents[1] / "data" / "raw"
snapshot_download(repo_id="jngb-labs/InvoiceBenchmark", repo_type="dataset", local_dir=str(target))
print("downloaded to", target)
n = len(list((target / "output" / "png").glob("*.png")))
assert n == 200, f"expected 200 PNG invoices, found {n}"
print("OK: 200 invoices")
