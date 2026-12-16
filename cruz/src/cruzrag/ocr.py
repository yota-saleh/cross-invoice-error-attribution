"""Stage 1: OCR with source tracking, using RapidOCR (PP-OCR detection + recognition, bundled ONNX models) on the
phone photographs.  Tesseract reached only 26-48% of the key fields on a 40-image sample versus 84% for RapidOCR.
RapidOCR returns text LINES; lines are split into words with boxes proportional to character positions."""
from __future__ import annotations
import json, sys, time
import cv2
from .config import IMG, OCR_DIR, OCR_WIDTH

_engine = None


def engine():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _engine = RapidOCR()
    return _engine


def ocr_one(doc_id: str) -> dict:
    img = cv2.imread(str(IMG / f"{doc_id}.jpg"))
    sc = OCR_WIDTH / img.shape[1]
    img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    H, W = img.shape[:2]
    res, _ = engine()(img)
    lines = []
    for box, text, score in (res or []):
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        text = text.strip()
        if text: lines.append({"text": text, "conf": float(score), "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys)})
    lines.sort(key=lambda l: ((l["y0"] + l["y1"]) / 2, l["x0"]))
    words = []
    for li, ln in enumerate(lines):
        n = len(ln["text"]); pos = 0
        for tok in ln["text"].split():
            s = ln["text"].find(tok, pos); pos = s + len(tok)
            x0 = ln["x0"] + (ln["x1"] - ln["x0"]) * s / n; x1 = ln["x0"] + (ln["x1"] - ln["x0"]) * (s + len(tok)) / n
            words.append({"id": f"{doc_id}:p0:w{len(words)}", "text": tok, "conf": ln["conf"], "x": float(x0), "y": float(ln["y0"]), "w": float(x1 - x0),
                          "h": float(ln["y1"] - ln["y0"]), "line": li})
    return {"doc_id": doc_id, "page_w": W, "page_h": H, "lines": [l["text"] for l in lines], "words": words}


def run_all():
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in IMG.glob("*.jpg")); t0 = time.time()
    for i, d in enumerate(ids, 1):
        out = OCR_DIR / f"{d}.json"
        if not out.exists(): out.write_text(json.dumps(ocr_one(d)))
        if i % 50 == 0: print(f"OCR {i}/{len(ids)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


if __name__ == "__main__":
    run_all()
