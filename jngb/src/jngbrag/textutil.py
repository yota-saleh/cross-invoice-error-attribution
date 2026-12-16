"""Parsing helpers: amounts (any of the three number formats), dates, entity text."""
from __future__ import annotations
import re, unicodedata
from datetime import date

AMT_RE = re.compile(r"^[-−–—]?\d{1,3}(?:[.,'’‘`\s]\d{3})*[.,]\d{2}$|^[-−–—]?\d+[.,]\d{2}$")
_TRAIL = ".,;:)(\"]["
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}


def clean_token(t: str) -> str:
    """Strip surrounding punctuation that is not part of the amount itself."""
    t = t.strip().replace("’", "'").replace("‘", "'").replace("`", "'")
    lead_neg = t[:1] in "-−–—"
    core = t.lstrip("-−–—(").rstrip(_TRAIL + "%")
    return ("-" if lead_neg else "") + core


def is_amount(t: str) -> bool:
    return bool(AMT_RE.match(clean_token(t)))


def parse_amount(t: str) -> int | None:
    """Return signed integer cents.  Amounts always carry two decimals, so the
    separator style (1,234.56 / 1.234,56 / 1'234.56) does not change the digits."""
    c = clean_token(t)
    if not AMT_RE.match(c):
        return None
    neg = c.startswith("-")
    digits = re.sub(r"\D", "", c)
    return -int(digits) if neg else int(digits)


def parse_date_tokens(tokens: list[str]) -> str | None:
    """['15','April','2026'] -> '2026-04-15'."""
    if len(tokens) < 3:
        return None
    try:
        d = int(re.sub(r"\D", "", tokens[0]))
        m = MONTHS.get(re.sub(r"[^a-z]", "", tokens[1].lower()))
        y = int(re.sub(r"\D", "", tokens[2]))
        if m is None:
            return None
        return date(y, m, d).isoformat()
    except Exception:
        return None


def norm_text(s: str) -> str:
    """Accent-insensitive, case-insensitive, punctuation-light form for matching."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^a-z0-9& ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()
