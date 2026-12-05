"""One entry point for a free message: decide which part answers it.

Rules first (free, instant, deterministic); the LLM is asked only when the
rules find no task or several. The evaluation reports how many messages
the rules settle and how much that saves.
"""

from __future__ import annotations

import re
import time

from . import compare, discover, llm, manager, prompts, qa, stats
from .text import normalize_fa

_RULES = [
    ("compare", re.compile(r"مقایسه|کدوم بهتر|کدام بهتر|فرق .+ (با|و) |در برابر|بهتره یا|بهتر است یا")),
    ("manager", re.compile(r"(در|این|کدام|کدوم) دسته|دسته ?ی|برندهای|برند های|مدیر|روند|"
                           r"درصد پیشنهاد|نرخ پیشنهاد|کم ?پیشنهاد|محصولات .{0,20}(نظر زیاد|پرنظر)")),
    ("qa", re.compile(r"این محصول|این کالا|درباره(ی)? .{0,40}(چه گفته|نظر)|ارزش خرید|ایرادهای|"
                      r"خریدارها .{0,20}(گفتن|گفته اند)|مردم .{0,20}راضی")),
    ("discover", re.compile(r"می ?خوام|میخواهم|می ?خواهم|معرفی کن|پیشنهاد بده|پیشنهاد کن|دنبال|"
                            r"چی بخرم|لازم دارم|نیاز دارم|بهترین .{0,30}(کدوم|چیه)")),
]


def route(message: str, use_llm: bool = True) -> dict:
    q = normalize_fa(message).replace("‌", " ")
    hits = [task for task, rx in _RULES if rx.search(q)]
    if "compare" in hits and "manager" in hits and re.search(r"برندها|برندای|برند های|دسته", q):
        return {"task": "manager", "router": "rules", "products": []}  # brands of a category
    if len(hits) == 1:
        return {"task": hits[0], "router": "rules", "products": []}
    if use_llm:
        try:
            out = llm.chat_json([{"role": "user", "content": prompts.ROUTER.format(message=message)}],
                                model=llm.ROUTER_MODEL, task="router", max_tokens=300)
            task = out.get("task") if out.get("task") in ("discover", "qa", "compare", "manager") else "other"
            return {"task": task, "router": "llm", "products": out.get("products") or []}
        except Exception:
            pass
    return {"task": hits[0] if hits else "discover", "router": "fallback", "products": []}


def ask(message: str, product_ids: list[int] | None = None) -> dict:
    """Route a message and run the matching part.

    product_ids: products the user already selected in the interface.
    """
    llm.reset()
    start = time.perf_counter()
    r = route(message)
    task, ids = r["task"], list(product_ids or [])
    if task in ("qa", "compare") and not ids:
        for name in r["products"]:
            hits = stats.find_products(name, limit=1)
            if not hits.empty:
                ids.append(int(hits.index[0]))
    if task == "compare" and len(set(ids)) >= 2:
        out = compare.compare(ids[:3], message)
    elif task == "qa" and ids:
        out = qa.answer(ids[0], message)
    elif task == "manager":
        out = manager.ask(message)
    elif task in ("discover", "other") or not ids:
        out = discover.recommend(message)
        task = "discover"
    else:
        out = discover.recommend(message)
    out["route"] = {**r, "task": task}
    out["total_latency_s"] = round(time.perf_counter() - start, 2)
    return out
