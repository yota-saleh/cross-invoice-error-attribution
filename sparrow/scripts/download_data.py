"""Download Sparrow / KatanaML invoices and prepare images + labels.
Source : https://huggingface.co/datasets/katanaml-org/invoices-donut-data-v1   (card: MIT; 500 invoices, splits 425/50/26 -> 501 rows)
Origin : Kozlowski & Weichbroth (2021), "Samples of electronic invoices", Mendeley Data V2, doi:10.17632/tnj49gpmtz.2
         (invoices generated programmatically by the original authors; annotation for Donut by the Katana ML team)."""
import glob, io, json
from pathlib import Path
import pandas as pd
from PIL import Image
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]; raw = root / "data" / "raw"; (raw / "images").mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id="katanaml-org/invoices-donut-data-v1", repo_type="dataset", local_dir=str(raw))
rows = []
for split in ("train", "validation", "test"):
    df = pd.read_parquet(glob.glob(str(raw / "data" / f"{split}-*.parquet"))[0])
    for i, r in df.iterrows():
        did = f"{split[:2]}{i:04d}"; img = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"); img.save(raw / "images" / f"{did}.png")
        rows.append({"doc_id": did, "split": split, "gt": json.loads(r["ground_truth"]), "size": img.size})
(root / "data" / "processed").mkdir(parents=True, exist_ok=True)
json.dump(rows, open(root / "data" / "processed" / "ground_truth.json", "w"))
assert len(rows) == 501, len(rows)
print("OK: 501 invoice images + labels ->", raw)
