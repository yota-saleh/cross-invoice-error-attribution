"""Parsing helpers: amounts (comma or dot decimals, optional euro sign), many date formats, Portuguese NIF."""
from __future__ import annotations
import re, unicodedata
from datetime import date

AMT_RE = re.compile(r"^-?(?:€\s?)?\d{1,3}(?:[ .]\d{3})*[.,]\d{2}(?:\s?€)?$|^-?(?:€\s?)?\d+[.,]\d{2}(?:\s?€)?$")


def clean_token(t: str) -> str:
    return t.strip().strip(";:()[]\"'*").rstrip(".")


def is_amount(t: str) -> bool:
    return bool(AMT_RE.match(clean_token(t)))


def parse_amount(t) -> int | None:
    """Integer cents.  Accepts '12,99', '12.99', '1 234,56', '€12,99'."""
    if t is None: return None
    c = clean_token(str(t))
    if not AMT_RE.match(c): return None
    d = re.sub(r"[^\d]", "", c)
    return int(d) * (-1 if c.startswith("-") else 1)


def parse_gold_amount(s) -> int | None:
    s = re.sub(r"[^\d,.\-]", "", str(s or ""))
    if not s or s == "-": return None
    if "," in s and "." in s:
        s = s.replace(".", "").replace(",", ".") if s.rfind(",") > s.rfind(".") else s.replace(",", "")
    elif "," in s: s = s.replace(",", ".")
    try: return round(float(s) * 100)
    except ValueError: return None


_DATE_PATTERNS = [
    (re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"), "ymd"),
    (re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})"), "dmy"),
    (re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2})(?!\d)"), "dmy2"),
]


def parse_date(s: str) -> str | None:
    """Any of YYYY-MM-DD, DD/MM/YYYY, DD-MM-YYYY, DD.MM.YY ... -> ISO.  Day first (Portuguese convention)."""
    s = (s or "").strip()
    for rx, kind in _DATE_PATTERNS:
        m = rx.search(s)
        if not m: continue
        a, b, c = (int(x) for x in m.groups())
        y, mo, d = (a, b, c) if kind == "ymd" else (c, b, a)
        if kind == "dmy2": y += 2000
        try: return date(y, mo, d).isoformat()
        except ValueError: continue
    return None


def nif_digits(s) -> str:
    """Digits of a Portuguese tax number; strips a leading 'PT'."""
    s = re.sub(r"(?i)^\s*pt", "", str(s or ""))
    return re.sub(r"\D", "", s)


def nif_valid(s) -> bool | None:
    """Portuguese NIF mod-11 check digit. None if the string has no 9-digit number."""
    d = nif_digits(s)
    if len(d) != 9: return None
    total = sum(int(d[i]) * (9 - i) for i in range(8))
    chk = 11 - (total % 11)
    return int(d[8]) == (0 if chk >= 10 else chk)


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9& ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()
