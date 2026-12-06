"""Part 1: product search and discovery from a free Persian request.

    request ─► understanding: rules (price, budget words, brand, count)
               + a small LLM call (product phrase, use case) ─► constraints
            ─► hybrid search (BM25 + Yalda, RRF) over 147k reviewed products
            ─► category focus (drop off-topic matches) ─► hard filters
            ─► ranking: relevance + buyer satisfaction (Wilson lower bound)
            ─► reasons computed by code + a supporting review id per product

"Not too expensive" is relative: a bag and a laptop bag have different
prices, so "cheap" means "at or below the median price of the products
that match the request", not a fixed number.
"""

from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd

from . import llm, prompts, reviews, search, stats
from .catalog import catalog
from .config import env
from .text import normalize_fa, tokens

DEFAULT_K = 5
# Dense retrieval won the search ablation (relevant in top 5: dense 79%,
# hybrid 65%, BM25 57%); BM25 is used automatically if vectors are missing.
SEARCH_MODE = env("SEARCH_MODE", "dense")

# ------------------------------------------------------------ understanding

_NUM = r"(\d+(?:[.,]\d+)?)"
_UNIT = r"\s*(هزار|میلیون|تومن|تومان|ت)?"
_CHEAP = re.compile(r"ارزون|ارزان|اقتصادی|گرون نباشه|گران نباشد|گرون نباشد|قیمت مناسب|"
                    r"مقرون|به صرفه|کم ?هزینه|قیمتش (خوب|مناسب)|بودجه (کم|محدود)")
_PREMIUM = re.compile(r"لوکس|گران ?قیمت|گرون ?قیمت|حرفه ?ای|بهترین کیفیت|با کیفیت ترین|درجه یک")
_SATISFIED = re.compile(r"راضی|رضایت|نظر\S* .{0,12}خوب|خوب باشه|محبوب|پرطرفدار|پیشنهاد (شده|کردن)|"
                        r"امتیاز (بالا|خوب)|تعریف")
_COUNT = re.compile(r"(\d+)\s*(?:تا|عدد|مورد|گزینه|محصول)")


def _amount(value: str, unit: str | None) -> int:
    x = float(value.replace(",", "."))
    if unit == "میلیون":
        x *= 1_000_000
    elif unit == "هزار" or (unit in (None, "تومن", "تومان", "ت") and x < 1000):
        x *= 1_000
    return int(x * 10)  # toman -> rial (prices in the data are in rial)


def parse_rules(query: str) -> dict:
    q = normalize_fa(query).replace("‌", " ")
    out: dict = {}
    m = re.search(rf"بین\s*{_NUM}{_UNIT}\s*(?:تا|و)\s*{_NUM}{_UNIT}", q)
    if m:
        unit = m.group(4) or m.group(2)
        out["price_min"], out["price_max"] = _amount(m.group(1), m.group(2) or unit), _amount(m.group(3), unit)
    else:
        m = re.search(rf"(?:زیر|کمتر از|تا سقف|حداکثر|ماکسیمم|تا)\s*{_NUM}{_UNIT}", q)
        if m:
            out["price_max"] = _amount(m.group(1), m.group(2))
        m = re.search(rf"(?:بالای|بیشتر از|حداقل|از)\s*{_NUM}{_UNIT}\s*(?:به بالا|بیشتر)?", q)
        if m and "price_max" not in out and m.group(2):
            out["price_min"] = _amount(m.group(1), m.group(2))
    if _CHEAP.search(q):
        out["budget"] = "low"
    elif _PREMIUM.search(q):
        out["budget"] = "high"
    if _SATISFIED.search(q):
        out["satisfaction"] = True
    m = _COUNT.search(q)
    if m and 1 <= int(m.group(1)) <= 20:
        out["k"] = int(m.group(1))
    brand = match_brand(q)
    if brand and re.search(r"برند|مارک", q):
        out["brand"] = brand  # many brand names are also words ("مادر", "صندل", "شون")
    elif brand:
        out["_brand_candidate"] = brand
    return out


def _brands() -> list[str]:
    counts = catalog()["brand"].value_counts()
    names = [b for b, n in counts.items() if isinstance(b, str) and n >= 5 and len(b) >= 3
             and b not in ("متفرقه", "نامشخص")]
    return sorted(names, key=len, reverse=True)


_BRANDS: list[str] | None = None


def match_brand(q: str) -> str | None:
    global _BRANDS
    if _BRANDS is None:
        _BRANDS = _brands()
    flat = lambda t: " " + re.sub(r"[-_.]", " ", normalize_fa(t).replace("‌", " ")) + " "
    padded = flat(q)  # "اورال بی" matches the catalogue's "اورال-بی"
    for b in _BRANDS:
        if flat(b) in padded:
            return b
    return None


def understand(query: str, use_llm: bool = True) -> dict:
    """Constraints from the request: rules for numbers, LLM for meaning."""
    rules = parse_rules(query)
    parsed: dict = {}
    offered: list[str] = []
    if use_llm:
        try:
            if search.VEC_PATH.exists():
                # categories close in meaning + categories of the best-matching products
                near = search.similar_categories(query, n=12)
                cat = catalog()
                hit_cats = [cat.at[pid, "category1"] for pid, _ in search.search(query, top=40, mode="dense")]
                offered = list(dict.fromkeys(near + [c for c in hit_cats if isinstance(c, str)]))[:20]
            parsed = llm.chat_json([{"role": "user", "content": prompts.DISCOVER_PARSE.format(
                query=query, categories="، ".join(offered) or "-")}],
                model=llm.ROUTER_MODEL, task="discover_parse", max_tokens=600)
        except Exception:
            parsed = {}
    product = (parsed.get("product") or "").strip()
    if not product:  # fallback: the request without constraint words
        product = " ".join(t for t in tokens(query, stem=False)
                           if not re.match(r"\d|تومن|تومان|هزار|میلیون|زیر|ارزون|راضی", t))
    c = {"product": product, "use_case": (parsed.get("use_case") or "").strip() or None,
         "k": DEFAULT_K, "budget": parsed.get("budget") if parsed.get("budget") in ("low", "high") else None,
         "satisfaction": bool(parsed.get("satisfaction")), "brand": None,
         "price_min": None, "price_max": None, "parser": "rules+llm" if parsed else "rules",
         "categories": [x for x in (parsed.get("categories") or []) if x in offered][:2]}
    if parsed.get("brand"):
        b = normalize_fa(str(parsed["brand"]))
        c["brand"] = match_brand(b) if b and match_brand(query) == match_brand(b) else None
    for key in ("price_max_toman", "price_min_toman"):
        v = parsed.get(key)
        if isinstance(v, (int, float)) and v > 0:
            c[key.replace("_toman", "")] = int(v * 10)
    candidate = rules.pop("_brand_candidate", None)
    if candidate and c.get("brand") == candidate:
        rules["brand"] = candidate  # a brand word without "برند": only if the LLM also read it as a brand
    c.update(rules)  # rules win for numbers, budget words and brands
    return c


# ------------------------------------------------------------------ ranking

# Spare parts and accessories sit next to the product in embedding space
# ("تیغ و توری ریش تراش" next to "ریش تراش"). They are dropped unless the
# request itself asks for them.
_ACCESSORY = re.compile(r"(?:^|\s)(?:یدک|تیغ|توری|پارچه|کاور|روکش|محافظ|قاب|شانه|برس سری|سری یدک|"
                        r"لوازم جانبی|بند|کیسه|فیلتر|شارژر|آداپتور|جعبه|پک یدک|کاست|روغن|لامپ|نوک|مغزی|مغز|"
                        r"جوهر|کارتریج|شارژ|رافیل|ریفیل)(?:\s|$)")


# Product families the dataset does not contain (see docs/DATA.md).
_UNCOVERED = re.compile(r"آشپز|ظروف|قابلمه|ماهیتابه|یخچال|لباسشویی|جاروبرقی|مایکروویو|اجاق|"
                        r"موبایل|گوشی|لپ ?تاپ|تبلت|تلویزیون|هدفون|هندزفری|کامپیوتر|مانیتور|کنسول بازی")


def _head(title: str, n: int = 2) -> str:
    """Accessories are named by their first words ("تیغ و توری ریش تراش",
    "جوهر ماژیک"); a sandal "with a strap" (صندل بند دار) is not one."""
    return " " + " ".join(normalize_fa(title).replace("‌", " ").split()[:n]) + " "


def _drop_accessories(cands: pd.DataFrame, request: str) -> pd.DataFrame:
    asked = set(_ACCESSORY.findall(" " + normalize_fa(request).replace("‌", " ") + " "))
    found = cands["title"].map(lambda t: set(_ACCESSORY.findall(_head(t))))
    keep = found.map(lambda f: not f or f <= asked)
    return cands[keep] if keep.sum() >= 5 else cands


def _focus(cands: pd.DataFrame, top: int = 40, mass: float = 0.8) -> pd.DataFrame:
    """Keep the categories that carry most of the relevance in the top hits.

    A request for "کیف روزمره" also matches "کیف پول" and "بند کیف"; the
    categories of the best matches tell which kind of product is meant.
    """
    head = cands.head(top)
    weight = head.groupby("category1")["relevance"].sum().sort_values(ascending=False)
    keep, total = [], weight.sum()
    for cat, w in weight.items():
        keep.append(cat)
        if weight[keep].sum() >= mass * total:
            break
    return cands[cands["category1"].isin(keep)]


def recommend(query: str, *, k: int | None = None, mode: str = "full",
              use_llm: bool = True) -> dict:
    """Find products for a request. mode: "full" or "baseline" (BM25 only)."""
    llm.reset()
    start = time.perf_counter()
    cat = catalog()
    if mode == "baseline":
        hits = search.search(query, top=50, mode="bm25")
        ids = [pid for pid, _ in hits][: (k or DEFAULT_K)]
        return {"mode": mode, "query": query, "constraints": None,
                "products": [_card(pid, cat.loc[pid], None, []) for pid in ids],
                "latency_s": round(time.perf_counter() - start, 2), "usage": llm.usage()}

    c = understand(query, use_llm=use_llm)
    if k:
        c["k"] = k
    search_text = " ".join(x for x in (c["product"], c["use_case"]) if x)
    # The product decides WHAT is retrieved; the use case only re-ranks inside
    # it. Searching "کیف استفاده روزمره" as one string lets "روزمره" pull in
    # "daily-use shampoo" and "everyday shoes".
    hits = search.search(c["product"] or search_text, top=400, mode=SEARCH_MODE)
    if c.get("categories") and SEARCH_MODE != "bm25":
        # the parser named the category: search inside it first
        inside = search.search_in(c["product"] or search_text, c["categories"], top=300)
        if len(inside) >= DEFAULT_K:
            seen = {pid for pid, _ in inside}
            hits = inside + [(pid, s * 0.5) for pid, s in hits if pid not in seen]
    if not hits:
        return {"mode": mode, "query": query, "constraints": c, "products": [],
                "note": "محصولی مطابق این درخواست پیدا نشد.",
                "latency_s": round(time.perf_counter() - start, 2), "usage": llm.usage()}
    want = set(tokens(c["product"] or ""))
    if want and SEARCH_MODE != "bm25":
        # Vectors can miss the literal product ("ریش‌تراش" lands near pencil
        # sharpeners). If few titles contain the product words, add the BM25
        # matches as extra candidates, just below the vector matches.
        exact = sum(want <= set(tokens(cat.at[pid, "title"])) for pid, _ in hits)
        if exact < 3 * DEFAULT_K:
            seen, floor = {pid for pid, _ in hits}, hits[-1][1]
            extra = [(pid, sc) for pid, sc in search.search(c["product"], top=200, mode="bm25")
                     if pid not in seen]
            if extra:
                top_bm = extra[0][1]
                hits = hits + [(pid, floor * sc / top_bm) for pid, sc in extra]
    cands = cat.loc[[pid for pid, _ in hits]].copy()
    cands["relevance"] = np.array([s for _, s in hits]) / hits[0][1]
    cands = _drop_accessories(cands, f"{query} {c['product']}")
    all_cands = cands  # before narrowing: the brand may sit in a neighbouring category
    # Titles that contain every word of the product phrase get a bonus: a
    # "ریش تراش" request should not drift to pencil sharpeners ("تراش").
    if want:
        has_all = cands["title"].map(lambda t: want <= set(tokens(t))).astype(float)
        if has_all.sum() >= 3 * DEFAULT_K:  # plenty of exact matches: keep only those
            cands = cands[has_all > 0]
        else:
            # few exact matches: their categories tell which kind of product is
            # meant (shavers live in personal care, not with pencil sharpeners)
            cats = set(cands.loc[has_all > 0, "category1"])
            same = cands[cands["category1"].isin(cats)]
            if cats and len(same) >= DEFAULT_K:
                cands = same
            cands["relevance"] = (cands["relevance"] + 0.5 * has_all.reindex(cands.index)) / 1.5
        cands = cands.sort_values("relevance", ascending=False)
    cands = _focus(cands)
    if c["use_case"]:
        extra = dict(search.search(search_text, top=800, mode=SEARCH_MODE))
        boost = cands.index.map(lambda pid: extra.get(pid, 0.0)).to_numpy(dtype=float)
        if boost.max() > 0:
            cands["relevance"] = 0.7 * cands["relevance"] + 0.3 * boost / boost.max()
            cands = cands.sort_values("relevance", ascending=False)
    notes = []

    pool_median = float(cands.head(100)["price"].median())
    filt = cands
    if c["brand"]:
        filt = filt[filt["brand"] == c["brand"]]
        if filt.empty:  # the brand exists but not in the narrowed set
            filt = all_cands[all_cands["brand"] == c["brand"]]
    if c["price_max"]:
        filt = filt[filt["price"] <= c["price_max"]]
    if c["price_min"]:
        filt = filt[filt["price"] >= c["price_min"]]
    if c["budget"] == "low" and not c["price_max"]:
        # cheaper than half of the matching products AND than half of the category
        # Cheaper than half of the matching products AND of the category; when that
        # leaves too few, relax one step at a time and say so.
        steps = [(filt["price"] <= pool_median) & (filt["price_pct_in_category"] <= 50),
                 filt["price_pct_in_category"] <= 50, filt["price"] <= pool_median]
        for i, mask in enumerate(steps):
            if mask.sum() >= c["k"] or i == len(steps) - 1:
                if i:
                    notes.append("محصول کافی که از هر دو نظر ارزان باشد نبود؛ شرط قیمت کمی آسان‌تر شد.")
                filt = filt[mask] if mask.any() else filt
                break
        notes.append(f"«ارزان» یعنی حداکثر میانه‌ی قیمت محصولات مشابه ({pool_median / 10:,.0f} تومان) "
                     "و ارزان‌تر از نیمی از محصولات همان دسته.")
    elif c["budget"] == "high" and not c["price_min"]:
        filt = filt[filt["price"] >= pool_median]
    if filt.empty:
        notes.append("هیچ محصولی همه‌ی شرط‌ها را نداشت؛ نزدیک‌ترین گزینه‌ها بدون شرط قیمت/برند آمده‌اند.")
        filt = cands

    # Satisfaction: Wilson lower bound of the "recommend" share (0..1).
    w_sat = 0.55 if c["satisfaction"] else 0.35
    pop = np.log1p(filt["n_reviews"]) / np.log1p(cat["n_reviews"].max())
    filt = filt.assign(score=(1 - w_sat - 0.05) * filt["relevance"] + w_sat * filt["satisfaction"]
                       + 0.05 * pop)
    filt = filt.sort_values("score", ascending=False)
    # colour / size variants share their first words: keep the best-ranked one
    filt = filt[~filt["title"].map(lambda t: " ".join(normalize_fa(t).split()[:6])).duplicated()]
    top = _diverse(filt, c["k"])
    # Say so when nothing matches the request exactly, instead of silently
    # showing the closest products (e.g. a brand that does not make the item).
    exact = not want or any(want <= set(tokens(t)) for t in top["title"])
    if _UNCOVERED.search(normalize_fa(f"{query} {c['product']}").replace("‌", " ")):
        notes.append("این داده لوازم آشپزخانه، لوازم برقی و کالای دیجیتال ندارد؛ "
                     "نتیجه‌ها نزدیک‌ترین کالاهای موجودند و ممکن است چیزی که خواستی نباشند.")
        exact = False
    if not exact:
        notes.append(f"محصولی که دقیقاً «{c['product']}» باشد"
                     + (f" از برند {c['brand']}" if c["brand"] else "")
                     + " پیدا نشد؛ نزدیک‌ترین گزینه‌ها آمده‌اند.")

    cards = []
    for pid, row in top.iterrows():
        evidence = _supporting_review(int(pid), search_text)
        cards.append(_card(int(pid), row, pool_median, evidence))
    return {"mode": mode, "query": query, "constraints": c, "products": cards, "notes": notes,
            "exact_match": bool(exact),
            "candidates": int(len(cands)), "after_filters": int(len(filt)),
            "latency_s": round(time.perf_counter() - start, 2), "usage": llm.usage()}


def _diverse(ranked: pd.DataFrame, k: int, per_kind: int = 2) -> pd.DataFrame:
    """At most `per_kind` products of the same kind (first two title words),
    so "a few useful travel items" is not five near-identical bags."""
    picked, kinds = [], {}
    for pid, row in ranked.iterrows():
        kind = " ".join(normalize_fa(row["title"]).split()[:2])
        if kinds.get(kind, 0) < per_kind:
            picked.append(pid)
            kinds[kind] = kinds.get(kind, 0) + 1
        if len(picked) == k:
            break
    if len(picked) < k:  # not enough variety: fill with the next best
        picked += [p for p in ranked.index if p not in picked][: k - len(picked)]
    return ranked.loc[picked]


def _supporting_review(pid: int, text: str) -> list[dict]:
    """The recommended review that best matches the request (BM25 only, fast)."""
    df = stats.product_comments(pid)
    pool = df["recommendation_status"].astype(str).eq("recommended")
    ranked = reviews.rank(text, pid, pool=pool, mode="bm25")[:1]
    rows = reviews.rows(pid, ranked)
    return [{"comment_id": int(r.comment_id), "text": r.text} for r in rows.itertuples()]


def _card(pid: int, row, pool_median: float | None, evidence: list[dict]) -> dict:
    reasons = []
    if not pd.isna(row["rec_pct"]):
        reasons.append(f"{row['rec_pct']:.0f}٪ از {int(row['n_labelled'])} خریدار پیشنهادش کرده‌اند")
    if row["top_pros"] is not None and len(row["top_pros"]):
        reasons.append("بیشترین تعریف: " + "، ".join(row["top_pros"][:2]))
    if pool_median and not pd.isna(row["price"]):
        rel = "ارزان‌تر" if row["price"] <= pool_median else "گران‌تر"
        reasons.append(f"{rel} از میانه‌ی محصولات مشابه")
    return {"product_id": pid, "title": row["title"], "brand": row["brand"],
            "category": row["category1"],
            "price_toman": None if pd.isna(row["price"]) else int(row["price"] / 10),
            "n_reviews": int(row["n_reviews"]),
            "rec_pct": None if pd.isna(row["rec_pct"]) else float(row["rec_pct"]),
            "satisfaction": round(float(row["satisfaction"]), 3),
            "mean_rate": None if pd.isna(row["mean_rate"]) else float(row["mean_rate"]),
            "top_pros": list(row["top_pros"] if row["top_pros"] is not None else []),
            "top_cons": list(row["top_cons"] if row["top_cons"] is not None else []),
            "reasons": reasons, "evidence": evidence}
