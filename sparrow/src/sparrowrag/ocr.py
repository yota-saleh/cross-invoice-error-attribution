"""Stage 1: Tesseract OCR with boxes + confidences; split thousands groups ('37' '153,67') are merged into one amount word."""
from __future__ import annotations
import json, re, sys
from concurrent.futures import ProcessPoolExecutor
import pytesseract
from PIL import Image
from .config import IMG, OCR_DIR


def merge_amount_words(words):
    out, i = [], 0
    while i < len(words):
        w = words[i]
        if i + 1 < len(words):
            n = words[i + 1]
            same_line = abs((w["y"] + w["h"] / 2) - (n["y"] + n["h"] / 2)) < 0.5 * max(w["h"], n["h"])
            gap = n["x"] - (w["x"] + w["w"])
            if same_line and gap < 1.2 * max(w["h"], 1) and re.fullmatch(r"\$?\d{1,3}", w["text"]) and re.fullmatch(r"\d{3}[.,]\d{2}", n["text"]):
                m = dict(w); m["text"] = w["text"] + " " + n["text"]; m["w"] = n["x"] + n["w"] - w["x"]; m["conf"] = min(w["conf"], n["conf"])
                out.append(m); i += 2; continue
        out.append(w); i += 1
    for k, w in enumerate(out):
        w["id"] = f"{w['id'].split(':')[0]}:p0:w{k}"
    return out


def ocr_one(doc_id: str, psm: int = 6) -> dict:
    img = Image.open(IMG / f"{doc_id}.png").convert("L")
    W, H = img.size
    bbox = Image.eval(img, lambda p: 255 if p < 245 else 0).getbbox() or (0, 0, W, H)
    x0, y0, x1, y1 = max(0, bbox[0] - 20), max(0, bbox[1] - 20), min(W, bbox[2] + 20), min(H, bbox[3] + 20)
    d = pytesseract.image_to_data(img.crop((x0, y0, x1, y1)), config=f"--oem 1 --psm {psm}", output_type=pytesseract.Output.DICT)
    words = []
    for i, t in enumerate(d["text"]):
        t = t.strip()
        if not t or float(d["conf"][i]) < 0:
            continue
        words.append({"id": f"{doc_id}:p0:w{len(words)}", "text": t, "conf": float(d["conf"][i]) / 100.0,
                      "x": d["left"][i] + x0, "y": d["top"][i] + y0, "w": d["width"][i], "h": d["height"][i]})
    return {"doc_id": doc_id, "page_w": W, "page_h": H, "words": merge_amount_words(words)}


def _job(doc_id):
    out = OCR_DIR / f"{doc_id}.json"
    if not out.exists():
        out.write_text(json.dumps(ocr_one(doc_id)))
    return doc_id


def run_all(workers: int = 4):
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    ids = sorted(p.stem for p in IMG.glob("*.png"))
    with ProcessPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(_job, ids), 1):
            if i % 50 == 0:
                print(f"OCR {i}/{len(ids)}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    run_all()
