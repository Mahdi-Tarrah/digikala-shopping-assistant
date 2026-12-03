"""Fast tests for the deterministic building blocks (no data, no API)."""

import numpy as np

from dka.aspects import phrase_aspects
from dka.catalog import wilson_lower
from dka.discover import _amount
from dka.grounding import citation_check, number_grounding, numbers_in
from dka.search import BM25
from dka.text import normalize_fa, tokens


def test_normalize_unifies_letters_digits_and_marks():
    assert normalize_fa("كيف‏  ۱۲۳") == "کیف 123"


def test_tokens_join_zwnj_and_plural():
    assert tokens("بسته‌بندی") == tokens("بسته بندی")
    assert tokens("کیف‌ها") == ["کیف"]
    assert tokens("کتابهای") == tokens("کتاب")


def test_numbers_in_reads_persian_formats():
    assert numbers_in("۸۱٫۹٪ از ۱٬۲۰۳ نظر") == [81.9, 1203.0]


def test_number_grounding_allows_rounding_only():
    facts = {"recommended_pct": 81.9, "n": 1203}
    assert number_grounding("۸۲٪ از ۱۲۰۳ نفر", facts)["unsupported"] == []
    assert number_grounding("۹۱٪ پیشنهاد", facts)["unsupported"] == [91.0]


def test_citation_check_flags_unknown_ids():
    out = citation_check([1, 2, 99], {1, 2, 3})
    assert out["invalid"] == [99] and out["citation_precision"] == round(2 / 3, 3)


def test_aspects_group_synonyms():
    assert phrase_aspects("گرونه") == phrase_aspects("قیمت بالا") == ("price",)
    assert phrase_aspects("ماندگاری کم") == ("longevity",)


def test_wilson_penalises_small_samples():
    small, large = wilson_lower(np.array([9]), np.array([10])), wilson_lower(np.array([180]), np.array([200]))
    assert large[0] > small[0]


def test_toman_amounts_become_rial():
    assert _amount("300", "هزار") == 3_000_000
    assert _amount("2", "میلیون") == 20_000_000


def test_bm25_prefers_matching_document():
    index = BM25([["کیف", "دوشی"], ["کفش", "ورزشی"], ["کیف", "پول"]])
    scores = index.scores(["کیف", "دوشی"])
    assert scores.argmax() == 0 and scores[1] == 0
