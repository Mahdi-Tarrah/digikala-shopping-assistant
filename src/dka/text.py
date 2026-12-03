"""Persian text helpers shared by every module."""

from __future__ import annotations

import re

_ARABIC_TO_PERSIAN = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه"})
_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_BIDI_MARKS = re.compile(r"[‎‏‪-‮﻿]")
_SPACES = re.compile(r"\s+")


def normalize_fa(text: object) -> str:
    """Unify Arabic letters, digits, invisible marks and whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.translate(_ARABIC_TO_PERSIAN).translate(_PERSIAN_DIGITS)
    text = _BIDI_MARKS.sub("", text)
    return _SPACES.sub(" ", text).strip()


# ------------------------------------------------------------- tokenizer
# Used by the BM25 indexes. ZWNJ becomes a space, so "بسته‌بندی" and
# "بسته بندی" match; a light suffix strip joins plural and singular.

_TOKEN = re.compile(r"[\w]+", re.U)
STOPWORDS = set("""
و در به از که این را با است برای آن یک تا هم می ها های ای اون این‌ها اینه هست
بود شد شده کرد کنم کن کنید دارم داره دارد میخوام می‌خوام میخواهم خیلی چند یه
یا اما ولی هر بر نه نیست باشه باشد باشن باشند چه چی چیه کدوم کدام من ما شما
""".split())
_SUFFIX = re.compile(r"(?:های|ها|ای|ی)$")


def tokens(text: str, stem: bool = True) -> list[str]:
    text = normalize_fa(text).replace("‌", " ").lower()
    out = []
    for tok in _TOKEN.findall(text):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        if stem and len(tok) > 4:
            tok = _SUFFIX.sub("", tok)
        out.append(tok)
    return out
