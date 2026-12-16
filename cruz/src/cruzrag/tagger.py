"""Stage 2a: layout-aware tagger.

Frozen LayoutLMv3-base (text + 2-D layout + page image) produces a contextual
vector per OCR word; a small trainable BiLSTM head tags each word with a field
role.  Features are cached once; heads are trained per cross-validation fold so
every invoice is tagged by a model that never saw it (out-of-fold, OOF).
"""
from __future__ import annotations
import json, re, sys, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

from .config import IMG, PROC, CKPT, LAYOUTLM_MODEL, N_FOLDS, SEED
from .labels import LABELS, L2I, load_ocr, make_labels
from .textutil import parse_date
from .labels import AMT_SUB

FEAT_DIR = PROC / "features"


def hand_features(ocr: dict) -> np.ndarray:
    W, pw, ph = ocr["words"], ocr["page_w"], ocr["page_h"]
    f = []
    for w in W:
        t = w["text"]
        f.append([float(bool(AMT_SUB.search(t))), float(bool(re.search(r"\d", t))), float(t.isdigit()), float(t[:1].isupper()), float(":" in t),
                  float(parse_date(t) is not None), float(len(re.sub(r"\D", "", t)) >= 9), float(("\u20ac" in t) or t.upper().startswith("EUR")),
                  sum(c.isalpha() for c in t) / max(1, len(t)), w["x"] / pw, w["y"] / ph, w["w"] / pw, min(len(t), 30) / 30.0, w["conf"]])
    return np.array(f, dtype=np.float32)


def build_features(doc_ids=None):
    from transformers import AutoTokenizer, AutoModel, AutoImageProcessor
    from PIL import Image
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(LAYOUTLM_MODEL, add_prefix_space=True)
    ip = AutoImageProcessor.from_pretrained(LAYOUTLM_MODEL, apply_ocr=False)
    model = AutoModel.from_pretrained(LAYOUTLM_MODEL).eval()
    torch.set_num_threads(4)
    ids = doc_ids or sorted(p.stem for p in IMG.glob("*.jpg"))
    t0 = time.time()
    for n, d in enumerate(ids, 1):
        out = FEAT_DIR / f"{d}.npy"
        if out.exists():
            continue
        ocr = load_ocr(d); W = ocr["words"]
        words = [w["text"] for w in W]
        boxes = [[max(0, min(1000, int(1000 * w["x"] / ocr["page_w"]))), max(0, min(1000, int(1000 * w["y"] / ocr["page_h"]))),
                  max(0, min(1000, int(1000 * (w["x"] + w["w"]) / ocr["page_w"]))), max(0, min(1000, int(1000 * (w["y"] + w["h"]) / ocr["page_h"])))] for w in W]
        img = Image.open(IMG / f"{d}.jpg").convert("RGB")
        pv = ip(img, return_tensors="pt")["pixel_values"]
        enc = tok(words, boxes=boxes, truncation=True, max_length=512, stride=96, padding=False,
                  return_overflowing_tokens=True, return_tensors=None)
        feats = np.zeros((len(W), 768), dtype=np.float16); seen = np.zeros(len(W), bool)
        for b in range(len(enc["input_ids"])):
            ids_t = torch.tensor([enc["input_ids"][b]]); bb = torch.tensor([enc["bbox"][b]])
            am = torch.ones_like(ids_t)
            with torch.no_grad():
                h = model(input_ids=ids_t, bbox=bb, attention_mask=am, pixel_values=pv).last_hidden_state[0, :ids_t.shape[1]]
            wid = enc.word_ids(batch_index=b)
            for pos, wi in enumerate(wid):
                if wi is not None and not seen[wi] and (pos == 0 or wid[pos - 1] != wi):
                    feats[wi] = h[pos].numpy().astype(np.float16); seen[wi] = True
        np.save(out, feats)
        if n % 10 == 0:
            print(f"features {n}/{len(ids)}  {time.time() - t0:.0f}s", file=sys.stderr, flush=True)


class Head(nn.Module):
    def __init__(self, d_in, n_cls=len(LABELS), hid=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, 256), nn.GELU(), nn.Dropout(0.2))
        self.lstm = nn.LSTM(256, hid, num_layers=2, bidirectional=True, batch_first=True, dropout=0.2)
        self.out = nn.Linear(2 * hid, n_cls)

    def forward(self, x):
        return self.out(self.lstm(self.proj(x))[0])


def load_x(d, use_layoutlm=True):
    ocr = load_ocr(d)
    h = hand_features(ocr)
    if use_layoutlm:
        h = np.concatenate([np.load(FEAT_DIR / f"{d}.npy").astype(np.float32), h], axis=1)
    return h


def make_folds(docs, n=N_FOLDS, seed=SEED):
    """Random 5-fold split over the usable receipts.  Receipts of the same seller share a layout, so a fold's tagger
    has usually seen that seller (deployment on known vendors); documents never appear in their own training fold."""
    from sklearn.model_selection import KFold
    ids = sorted(docs); folds = {}
    for f, (_, te) in enumerate(KFold(n_splits=n, shuffle=True, random_state=seed).split(ids)):
        for i in te: folds[ids[i]] = f
    return folds


def train_head(train_ids, labels, use_layoutlm=True, epochs=25, seed=SEED, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    X = [torch.tensor(load_x(d, use_layoutlm)) for d in train_ids]
    Y = [torch.tensor(labels[d]) for d in train_ids]
    d_in = X[0].shape[1]
    model = Head(d_in)
    freq = np.bincount(np.concatenate([y.numpy() for y in Y]), minlength=len(LABELS)) + 1
    w = torch.tensor((freq.sum() / freq) ** 0.35, dtype=torch.float32); w = w / w.mean()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss(weight=w)
    bs = 8
    for ep in range(epochs):
        model.train(); perm = np.random.permutation(len(X)); tot = 0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            xb = nn.utils.rnn.pad_sequence([X[j] for j in idx], batch_first=True)
            yb = nn.utils.rnn.pad_sequence([Y[j] for j in idx], batch_first=True, padding_value=-100)
            lo = model(xb)
            loss = nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), yb.reshape(-1), weight=w, ignore_index=-100)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += loss.item()
        if log and (ep + 1) % 10 == 0:
            log(f"  epoch {ep + 1}/{epochs} loss {tot / max(1, len(X) // bs):.4f}")
    return model


@torch.no_grad()
def predict(model, d, use_layoutlm=True):
    model.eval()
    x = torch.tensor(load_x(d, use_layoutlm))[None]
    pr = torch.softmax(model(x)[0], -1)
    conf, pred = pr.max(-1)
    return pred.numpy(), conf.numpy(), pr.numpy()


if __name__ == "__main__":
    build_features()
