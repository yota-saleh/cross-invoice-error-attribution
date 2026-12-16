"""Stage 1: OCR with source tracking.

Runs Tesseract on each invoice PNG and stores every word with its bounding
box and OCR confidence.  Each word receives a stable id
``<doc_id>:p0:w<index>`` so that every extracted amount can be traced back to
its source location.
"""
from __future__ import annotations
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytesseract
from PIL import Image

from .config import RAW, OCR_DIR


def ocr_one(doc_id: str, psm: int = 6) -> dict:
    img = Image.open(RAW / "output" / "png" / f"{doc_id}.png").convert("L")
    W, H = img.size
    # crop to the non-white content region to speed up OCR; keep offsets
    bbox = Image.eval(img, lambda p: 255 if p < 245 else 0).getbbox() or (0, 0, W, H)
    pad = 20
    x0, y0 = max(0, bbox[0] - pad), max(0, bbox[1] - pad)
    x1, y1 = min(W, bbox[2] + pad), min(H, bbox[3] + pad)
    crop = img.crop((x0, y0, x1, y1))
    d = pytesseract.image_to_data(crop, config=f"--oem 1 --psm {psm}",
                                  output_type=pytesseract.Output.DICT)
    words = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        if not t or float(d["conf"][i]) < 0:
            continue
        words.append({
            "id": f"{doc_id}:p0:w{len(words)}",
            "text": t,
            "conf": float(d["conf"][i]) / 100.0,
            "x": d["left"][i] + x0, "y": d["top"][i] + y0,
            "w": d["width"][i], "h": d["height"][i],
            "block": d["block_num"][i], "par": d["par_num"][i], "line": d["line_num"][i],
        })
    return {"doc_id": doc_id, "page_w": W, "page_h": H, "words": words}


def _job(doc_id):
    out = OCR_DIR / f"{doc_id}.json"
    if out.exists():
        return doc_id
    r = ocr_one(doc_id)
    out.write_text(json.dumps(r))
    return doc_id


def run_all(workers: int = 4):
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in (RAW / "output" / "png").glob("*.png"))
    with ProcessPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(_job, ids), 1):
            if i % 25 == 0:
                print(f"OCR {i}/{len(ids)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    run_all()
