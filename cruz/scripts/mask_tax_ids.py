"""Make a public-release copy of the Cruz & Castelli derived data with tax identification numbers masked.

The original files are never changed. Every 9-digit Portuguese tax number (NIF) that appears in a NIF field
of the derived JSON files, or after a label such as "NIF", "NIPC", "NC" or "Contribuinte", is replaced wherever it occurs (records, OCR text, questions) by the same pseudonym everywhere, for example
"NIF_3fa21c90", so records that share a seller still share an identifier.

Usage (from the cruz_invoice_rag folder):
    python scripts/mask_tax_ids.py data/processed release/data_processed_masked
    python scripts/mask_tax_ids.py results/predictions release/predictions_masked

The second argument must not exist yet. A salt is read from the environment variable NIF_SALT; keep it
private so the pseudonyms cannot be reversed by hashing every possible NIF.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

NIF_RE = re.compile(r"(?:(?<=\\u[0-9a-fA-F]{4})|(?<![0-9A-Za-z]))(\d{3}[ .]?\d{3}[ .]?\d{3})(?![0-9A-Za-z])")
TAGGED_RE = re.compile(r"((?<![A-Za-z])(?:nif|nipc|nc|contribuinte|contrib)[\s.:=_\-nº°o]*)(\d{9})(?!\d)", re.IGNORECASE)
SALT = os.environ.get("NIF_SALT", "")


def nif_valid(digits: str) -> bool:
    """Portuguese NIF check digit (weights 9..2; check = 11 - S mod 11, or 0 if that is >= 10)."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    s = sum(int(d) * w for d, w in zip(digits[:8], range(9, 1, -1)))
    c = 11 - s % 11
    return int(digits[8]) == (0 if c >= 10 else c)


def pseudonym(digits: str) -> str:
    return "NIF_" + hashlib.sha256((SALT + digits).encode()).hexdigest()[:8]


def collect_nifs(obj, found: set) -> None:
    """Gather values of fields whose name contains 'nif' (gold or extracted, valid or not)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "nif" in str(k).lower() and isinstance(v, (str, int)):
                d = re.sub(r"\D", "", str(v))
                if len(d) == 9:
                    found.add(d)
            collect_nifs(v, found)
    elif isinstance(obj, list):
        for v in obj:
            collect_nifs(v, found)


def mask_text(text: str, known: set) -> str:
    def rep(m):
        d = re.sub(r"\D", "", m.group(1))
        return pseudonym(d) if d in known else m.group(0)
    text = TAGGED_RE.sub(lambda m: m.group(1) + pseudonym(m.group(2)), text)
    return NIF_RE.sub(rep, text)


def load_text(p: Path) -> str:
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            return f.read()
    return p.read_text(encoding="utf-8")


def save_text(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix == ".gz":
        with gzip.open(p, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        p.write_text(text, encoding="utf-8")


def main(src: Path, dst: Path) -> None:
    if dst.exists():
        sys.exit(f"{dst} already exists; choose a new folder")
    if not SALT:
        print("warning: NIF_SALT is not set; pseudonyms can be reversed by brute force", file=sys.stderr)
    text_suffixes = {".json", ".jsonl", ".gz", ".txt", ".csv", ".md"}
    files = [p for p in src.rglob("*") if p.is_file()]

    known: set = set()
    for p in files:
        if p.suffix == ".json":
            try:
                collect_nifs(json.loads(load_text(p)), known)
            except (json.JSONDecodeError, UnicodeDecodeError):
                pass

    n_masked = n_copied = 0
    for p in files:
        out = dst / p.relative_to(src)
        if p.suffix in text_suffixes and not p.name.endswith(".npz"):
            try:
                text = load_text(p)
            except UnicodeDecodeError:
                text = None
            if text is not None:
                save_text(out, mask_text(text, known))
                n_masked += 1
                continue
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, out)
        n_copied += 1

    leftover = 0
    for p in dst.rglob("*"):
        if p.is_file() and p.suffix in text_suffixes:
            try:
                leftover += sum(1 for m in NIF_RE.finditer(load_text(p))
                                if nif_valid(re.sub(r"\D", "", m.group(1))))
            except UnicodeDecodeError:
                pass
    print(f"{len(known)} NIF values found in fields; {n_masked} text files masked; {n_copied} files copied unchanged")
    print(f"other 9-digit numbers that pass the NIF check digit (review by hand; may be invoice references): {leftover}")
    print("Binary files (e.g. embed_cache.npz) were copied unchanged; leave them out of a public release.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
