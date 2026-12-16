"""Stage 4b: hybrid retrieval = BM25 + dense (bge-small) fused by reciprocal rank fusion (RRF).
Retrieval units are chunks; results are collapsed to the top-k *distinct invoices*."""
from __future__ import annotations
import hashlib, json, re
import numpy as np
from rank_bm25 import BM25Okapi

from .config import PROC, EMBED_MODEL, TOP_K

_TOK = re.compile(r"inv-\d{4}-\d{4}|[a-z0-9]+")
_QPREFIX = "Represent this sentence for searching relevant passages: "
_embedder = None
_cache_path = PROC / "embed_cache.npz"
_cache: dict[str, np.ndarray] = {}


def tokenize(t: str):
    return _TOK.findall(t.lower())


def _model():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL, device="cpu")
    return _embedder


def embed(texts: list[str], prefix="") -> np.ndarray:
    """Embeddings with an on-disk-style memo keyed by text hash (identical chunks are embedded once)."""
    keys = [hashlib.md5((prefix + t).encode()).hexdigest() for t in texts]
    todo = [i for i, k in enumerate(keys) if k not in _cache]
    if todo:
        v = _model().encode([prefix + texts[i] for i in todo], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        for i, vec in zip(todo, v):
            _cache[keys[i]] = vec.astype(np.float32)
    return np.stack([_cache[k] for k in keys])


def save_cache():
    np.savez_compressed(_cache_path, keys=np.array(list(_cache)), vecs=np.stack(list(_cache.values())) if _cache else np.zeros((0, 384)))


def load_cache():
    if _cache_path.exists():
        z = np.load(_cache_path)
        for k, v in zip(z["keys"], z["vecs"]):
            _cache[str(k)] = v


def fmt_usd(c):
    if c is None:
        return "n/a"
    return f"{'-' if c < 0 else ''}${abs(c) // 100:,}.{abs(c) % 100:02d}"


def record_chunks(records: dict) -> list[dict]:
    """Structured chunks of extracted records (header, summary, one per item)."""
    ch = []
    for d, r in records.items():
        no = r["invoice_no"]
        ch.append({"doc_id": d, "text": f"Invoice {d}, number {no}. Date {r['date']}. Seller: {r['seller']}. Client: {r['client']}. Seller tax id {r['seller_tax_id']}."})
        ch.append({"doc_id": d, "text": f"Invoice {d}, number {no}. Date {r['date']}. Net total {fmt_usd(r['net_total'])}. VAT total {fmt_usd(r['vat_total'])}. Gross total {fmt_usd(r['gross_total'])}."})
        for i, it in enumerate(r["items"]):
            q = "n/a" if it["qty"] is None else f"{it['qty'] / 100:g}"
            ch.append({"doc_id": d, "text": f"Invoice {d}, number {no}, item {i + 1}: {it['desc']}; quantity {q}; net price {fmt_usd(it['net_price'])}; net worth {fmt_usd(it['net_worth'])}; gross {fmt_usd(it['gross'])}."})
    return ch


def ocr_chunks(ocr_text: dict, lines_per_chunk=5) -> list[dict]:
    ch = []
    for d, lines in ocr_text.items():
        for i in range(0, len(lines), lines_per_chunk):
            ch.append({"doc_id": d, "text": f"[{d}] " + " / ".join(lines[i:i + lines_per_chunk])})
    return ch


class HybridIndex:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
        self.vecs = embed([c["text"] for c in chunks])

    def search(self, query: str, k=TOP_K, pool=60, rrf_k=60, mode="hybrid"):
        """Returns list of (doc_id, score) for the top-k distinct invoices."""
        n = len(self.chunks)
        r_b = r_d = None
        if mode in ("hybrid", "bm25"):
            s = self.bm25.get_scores(tokenize(query)); r_b = np.argsort(-s)[:pool]
        if mode in ("hybrid", "dense"):
            q = embed([query], prefix=_QPREFIX)[0]; r_d = np.argsort(-(self.vecs @ q))[:pool]
        score = {}
        for rank_list in (r_b, r_d):
            if rank_list is None:
                continue
            for rank, ci in enumerate(rank_list):
                score[ci] = score.get(ci, 0.0) + 1.0 / (rrf_k + rank + 1)
        docs = {}
        for ci, sc in sorted(score.items(), key=lambda t: -t[1]):
            d = self.chunks[ci]["doc_id"]
            docs[d] = max(docs.get(d, 0.0), sc)
        ranked = sorted(docs.items(), key=lambda t: -t[1])
        return ranked[:k]


def enrich_dates(chunks: list[dict]) -> list[dict]:
    """Ablation: append natural-language period words (month, quarter, year) to every chunk that carries an ISO date,
    removing the vocabulary gap between 'March 2015' in questions and '2015-03-18' in chunks."""
    import calendar
    out = []
    for c in chunks:
        m = re.search(r"(\d{4})-(\d{2})-(\d{2})", c["text"])
        t = c["text"]
        if m and ("Date" in t):
            y, mo = int(m.group(1)), int(m.group(2))
            t += f" [{calendar.month_name[mo]} {y}; Q{(mo - 1) // 3 + 1} {y}; the {['first', 'second', 'third', 'fourth'][(mo - 1) // 3]} quarter of {y}; {y}]"
        out.append({"doc_id": c["doc_id"], "text": t})
    return out
