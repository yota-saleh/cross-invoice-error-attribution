"""Parsing helpers for Sparrow: amounts with decimal comma / space thousands / optional '$', MM/DD/YYYY dates."""
from __future__ import annotations
import re, unicodedata
from datetime import date

AMT_RE = re.compile(r"^-?\$?\s?\d{1,3}(?: \d{3})*[.,]\d{2}$|^-?\$?\d+[.,]\d{2}$")
DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")


def clean_token(t: str) -> str:
    return t.strip().strip(";:()[]\"'").rstrip(".")


def is_amount(t: str) -> bool:
    return bool(AMT_RE.match(clean_token(t)))


def parse_amount(t) -> int | None:
    """Signed integer hundredths ('1 234,56' -> 123456; also used for quantities like '2,00' -> 200)."""
    if t is None:
        return None
    c = clean_token(str(t))
    if not AMT_RE.match(c):
        return None
    neg = c.startswith("-")
    d = re.sub(r"\D", "", c)
    return -int(d) if neg else int(d)


def parse_gold_amount(s) -> int | None:
    """Lenient parser for ground-truth strings such as '$37 153,67', '9,99', '$ 36946,22'."""
    s = re.sub(r"[^\d,.\-]", "", str(s or ""))
    if not s or s == "-":
        return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s:
        s = s.replace(",", ".")
    try:
        return round(float(s) * 100)
    except ValueError:
        return None


def parse_date(s: str) -> str | None:
    """MM/DD/YYYY -> ISO (verified on the dataset: the first field is never > 12)."""
    m = DATE_RE.match(clean_token(s or ""))
    if not m:
        return None
    mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9& ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()
