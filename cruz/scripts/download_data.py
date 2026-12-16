"""Download the Cruz & Castelli dataset from Zenodo (CC-BY-4.0).
Record : https://zenodo.org/records/6371710  -- Francisco Cruz & Mauro Castelli, 2022-03-21
Files  : 1_Images.zip (~410 MB, 813 JPEG photographs), 2_Annotations_Json.zip (813 annotation files)."""
import io, zipfile
from pathlib import Path
import requests

root = Path(__file__).resolve().parents[1]; raw = root / "data" / "raw"; raw.mkdir(parents=True, exist_ok=True)
for name in ("2_Annotations_Json.zip", "1_Images.zip"):
    url = f"https://zenodo.org/api/records/6371710/files/{name}/content"
    print("downloading", url)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status(); buf = io.BytesIO()
        for chunk in r.iter_content(1 << 20): buf.write(chunk)
    zipfile.ZipFile(buf).extractall(raw)
n_img = len(list((raw / "1_Images").glob("*.jpg"))); n_ann = len(list((raw / "2_Annotations_Json").glob("*.txt")))
assert (n_img, n_ann) == (813, 813), (n_img, n_ann)
print("OK: 813 images + 813 annotations ->", raw)
