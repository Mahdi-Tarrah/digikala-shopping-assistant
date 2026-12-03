"""Latency in different scenarios -> results/extra.json ("latency").

* cache: the same six questions twice with the answer cache on;
* review vectors: first question about a product (embed ~200 reviews)
  versus a second question about the same product (vectors cached);
* search: product search alone, BM25 vs hybrid.

Run: python scripts/bench.py
"""

from __future__ import annotations

import json
import statistics as st
import time

from dka import compare, discover, embed, llm, manager, qa, search
from dka.catalog import catalog
from dka.config import CACHE_DIR, RESULTS_DIR

QUESTIONS = [
    ("manager", "پرتکرارترین شکایت کاربران در دسته‌ی مراقبت پوست چیست؟"),
    ("manager", "برندهای عطر و ادکلن مردانه را از نظر رضایت مقایسه کن"),
    ("qa", (1644810, "ایرادهای پرتکرار این محصول چیست؟")),
    ("qa", (1644810, "مردم بیشتر از چه چیزی در این محصول راضی بودند؟")),
    ("compare", ([1644810, 1645222], "کدام برای پوست چرب بهتر است؟")),
    ("discover", "ضد آفتاب برای پوست چرب زیر ۳۰۰ هزار تومن"),
]


def run_one(kind, arg):
    if kind == "manager":
        return manager.ask(arg)
    if kind == "qa":
        return qa.answer(*arg)
    if kind == "compare":
        return compare.compare(*arg)
    return discover.recommend(arg)


def cache_bench() -> dict:
    llm.enable_cache(True)
    passes = []
    for _ in range(2):
        lat, tok = [], []
        for kind, arg in QUESTIONS:
            llm.reset()
            t = time.perf_counter()
            out = run_one(kind, arg)
            lat.append(time.perf_counter() - t)
            tok.append((out["usage"]["prompt_tokens"] or 0) + (out["usage"]["completion_tokens"] or 0))
        passes.append({"median_latency_s": round(st.median(lat), 2), "tokens": sum(tok)})
    llm.enable_cache(False)
    return {"first_pass": passes[0], "second_pass": passes[1]}


def vector_bench(pids=(5536401, 1644745, 1644807)) -> dict:
    cold, warm = [], []
    for pid in pids:
        f = CACHE_DIR / "review_vectors" / f"{pid}.npz"
        f.unlink(missing_ok=True)
        embed.product_reviews.cache_clear()
        t = time.perf_counter(); embed.dense_rank("کیفیت", pid); cold.append(time.perf_counter() - t)
        embed.product_reviews.cache_clear()
        t = time.perf_counter(); embed.dense_rank("قیمت", pid); warm.append(time.perf_counter() - t)
    return {"first_question_s": round(st.mean(cold), 3), "cached_vectors_s": round(st.mean(warm), 3)}


def search_bench() -> dict:
    qs = ["کیف دوشی زنانه", "کرم ضد آفتاب پوست چرب", "کتاب داستان کودک", "چراغ قوه کمپینگ", "ریش تراش"]
    out = {}
    for mode in ("bm25", "hybrid"):
        search.search(qs[0], mode=mode)  # warm
        t = time.perf_counter()
        for q in qs:
            search.search(q, mode=mode)
        out[mode + "_ms"] = round(1000 * (time.perf_counter() - t) / len(qs), 1)
    return out


def main() -> None:
    catalog(); search.bm25(); search.vectors(); embed.model()
    res = {"latency": {"answer_cache": cache_bench(), "review_vectors": vector_bench(),
                       "product_search": search_bench()}}
    path = RESULTS_DIR / "extra.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update(res)
    path.write_text(json.dumps(old, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
