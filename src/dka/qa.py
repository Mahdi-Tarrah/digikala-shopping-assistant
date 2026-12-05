"""Part 2: questions about one product, answered from its real reviews.

    question ─► question type (rules: praise / complaints / aspect / worth)
             ─► statistics of ALL the product's reviews (code)
             ─► hybrid retrieval of the most relevant reviews (BM25 + Yalda)
             ─► LLM answer as JSON: every point cites comment ids
             ─► code checks: unknown or foreign ids removed, numbers verified

Baseline: 20 random reviews and the question, zero-shot, no ids.
"""

from __future__ import annotations

import json
import re
import time

import pandas as pd

from . import llm, prompts, reviews, stats
from .aspects import LABELS, aspect_counts, phrase_aspects
from .grounding import citation_check, number_grounding
from .text import normalize_fa, tokens

EVIDENCE_K = 10
# words every point may contain without saying anything about the reviews
_GENERIC = set(tokens("محصول کالا خریدار خریداران کاربر کاربران چند یکی برخی گفته اند نظر نظرات "
                      "دارد است بود شده کرده اند خیلی بسیار"))

_COMPLAINT = re.compile(r"ایراد|مشکل|عیب|بدی|شکایت|ضعف|منفی|ناراضی|نارضایتی|خراب|بد ")
_PRAISE = re.compile(r"(?<!نا)راضی|خوبی|مثبت|دوست|قوت|مزیت|تعریف|محاسن|(?<!نا)رضایت")
_WORTH = re.compile(r"ارزش|بخرم|می ?ارزه|می ?ارزد|پیشنهاد می|خرید(ش)? (خوب|درست)|توصیه")


def question_type(question: str) -> tuple[str, list[str]]:
    q = normalize_fa(question).replace("‌", " ")
    aspects = [a for a in phrase_aspects(q) if a not in ("other", "general")]
    if _WORTH.search(q):
        return "worth", aspects
    if _COMPLAINT.search(q):
        return "complaints", aspects
    if _PRAISE.search(q):
        return "praise", aspects
    return ("aspect" if aspects else "general"), aspects


def facts(product_id: int) -> dict:
    p = stats.product_profile(product_id)
    df = stats.product_comments(product_id)
    pros, cons = aspect_counts(df["advantages"]), aspect_counts(df["disadvantages"])
    top = lambda t: [{"aspect": r.label, "reviews": int(r.count), "share_pct": float(r.share_pct)}
                     for r in t.head(5).itertuples()]
    return {"product_id": p["product_id"], "title": p["title"], "brand": p["brand"],
            "category": p["category"], "price_toman": None if p["price"] is None else p["price"] // 10,
            "n_reviews": p["n_comments"], "n_labelled": p["n_labelled"],
            "recommended_pct": p["recommended_pct"], "not_recommended_pct": p["not_recommended_pct"],
            "no_idea_pct": p["no_idea_pct"], "mean_rate_out_of_5": p["mean_rate"],
            "reviews_with_pros": pros.attrs["base_comments"], "top_praised": top(pros),
            "reviews_with_cons": cons.attrs["base_comments"], "top_complained": top(cons),
            "reliable": p["reliable"]}


def _top_hint(qtype: str, f: dict) -> str:
    """Name the top computed aspect so the answer cannot drift to whatever the
    ten retrieved reviews happen to discuss."""
    key = {"complaints": "top_complained", "praise": "top_praised"}.get(qtype)
    if key and f.get(key):
        a = f[key][0]
        return f"جنبه‌ی اول در آمار: «{a['aspect']}» ({a['reviews']} نظر)\n\n"
    return ""


def _pool(df: pd.DataFrame, qtype: str, aspects: list[str]) -> pd.Series | None:
    """Restrict retrieval to reviews that can answer this type of question."""
    status = df["recommendation_status"].astype(str)
    if qtype == "complaints":
        mask = (df["disadvantages"].str.len() > 0) | status.eq("not_recommended")
    elif qtype == "praise":
        mask = (df["advantages"].str.len() > 0) | status.eq("recommended")
    else:
        return None
    return mask if mask.sum() >= 3 else None


def resolve(product) -> int:
    if isinstance(product, int) or str(product).isdigit():
        return int(product)
    hits = stats.find_products(str(product), limit=1)
    if hits.empty:
        raise KeyError(f"no product matches: {product}")
    return int(hits.index[0])


def answer(product, question: str, mode: str = "full", seed: int = 0) -> dict:
    llm.reset()
    start = time.perf_counter()
    pid = resolve(product)
    f = facts(pid)
    if mode == "baseline":
        return _baseline(pid, f, question, seed, start)

    qtype, aspects = question_type(question)
    df = stats.product_comments(pid)
    t0 = time.perf_counter()
    ranked = reviews.rank(question, pid, pool=_pool(df, qtype, aspects))[:EVIDENCE_K]
    retrieval_s = time.perf_counter() - t0
    ev = reviews.rows(pid, ranked)
    allowed = set(ev["comment_id"].astype(int))
    evidence = "\n".join(f"{int(r.comment_id)} | {r.recommendation_status} | "
                         f"{'-' if pd.isna(r.rate) else r.rate} | {r.text}" for r in ev.itertuples())
    raw = llm.chat_json([
        {"role": "system", "content": prompts.QA_SYSTEM},
        {"role": "user", "content": prompts.QA_USER.format(
            title=f["title"], question=question, n=f["n_reviews"],
            facts=json.dumps(f, ensure_ascii=False, indent=1), evidence=evidence,
            top_hint=_top_hint(qtype, f))}],
        task="qa_full")

    points, cited, invalid, unrelated = [], [], [], 0
    texts = {int(r.comment_id): set(tokens(r.text)) for r in ev.itertuples()}
    for p in raw.get("points") or []:
        ids = [int(i) for i in p.get("comment_ids") or [] if str(i).lstrip("-").isdigit()]
        good = [i for i in ids if i in allowed]
        invalid += [i for i in ids if i not in allowed]
        cited += ids
        # A point must share at least one content word with a review it cites;
        # otherwise the citation cannot be what the point is based on.
        words = set(tokens(p.get("text") or "")) - _GENERIC
        if good and words and not any(words & texts.get(i, set()) for i in good):
            unrelated += 1
            continue
        if good and p.get("text"):
            points.append({"text": p["text"], "polarity": p.get("polarity", "neutral"),
                           "comment_ids": good})
    text = " ".join([raw.get("answer") or ""] + [p["text"] for p in points] + [raw.get("verdict") or ""])
    checks = {"numbers": number_grounding(text, f),
              "citations": citation_check(cited, allowed),
              "dropped_points": len(raw.get("points") or []) - len(points),
              "dropped_unrelated_citations": unrelated}
    used = {i for p in points for i in p["comment_ids"]}
    return {"mode": mode, "product_id": pid, "title": f["title"], "question": question,
            "question_type": qtype, "aspects": [LABELS[a] for a in aspects],
            "answer": raw.get("answer") or "", "points": points, "verdict": raw.get("verdict"),
            "insufficient": bool(raw.get("insufficient")), "facts": f,
            "evidence": [{"comment_id": int(r.comment_id), "status": str(r.recommendation_status),
                          "rate": None if pd.isna(r.rate) else float(r.rate), "text": r.text,
                          "cited": int(r.comment_id) in used} for r in ev.itertuples()],
            "checks": checks, "retrieval_s": round(retrieval_s, 3),
            "latency_s": round(time.perf_counter() - start, 2), "usage": llm.usage()}


def _baseline(pid: int, f: dict, question: str, seed: int, start: float) -> dict:
    df = stats.product_comments(pid)
    sample = df[df["body"].str.len() >= 10].sample(min(20, len(df)), random_state=seed)
    text = "\n".join(f"- {b[:350]}" for b in sample["body"])
    out = llm.chat([{"role": "user", "content": prompts.QA_BASELINE.format(
        title=f["title"], question=question, reviews=text)}], task="qa_baseline")
    return {"mode": "baseline", "product_id": pid, "title": f["title"], "question": question,
            "answer": out, "points": [], "facts": f,
            "evidence": [{"comment_id": int(r.comment_id), "text": r.body[:350]} for r in sample.itertuples()],
            "checks": {"numbers": number_grounding(out, f),
                       "citations": {"citations": 0, "invalid": [], "citation_precision": None}},
            "latency_s": round(time.perf_counter() - start, 2), "usage": llm.usage()}
