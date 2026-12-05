"""Fixed evaluation sets with gold answers computed from the data.

Run: python -m dka.eval.sets   -> eval_sets/*.json (committed, seeded)

* discover: 30 requests = 12 product types x constraint styles + the two
  examples of the brief + free-form requests. Gold: the constraints.
* qa: 8 products x the 4 question types of the brief. Gold: the most
  praised / criticised aspects computed from all reviews of the product.
* compare: 20 pairs in 5 categories: clear winner, near tie, one aspect,
  one product with almost no reviews.
* manager: 5 analyses x 5 categories (formal and colloquial wording
  alternate) + 3 questions the data cannot answer.
* router: 40 messages, 10 per task, written in varied styles.
"""

from __future__ import annotations

import json
import random

from .. import stats
from ..aspects import aspect_counts
from ..catalog import catalog
from ..config import ROOT
from ..manager import analyse

OUT = ROOT / "eval_sets"
SEED = 13

# ------------------------------------------------------------------ discover

PRODUCTS = [  # (request phrase, category1, a common brand in that category)
    ("کرم ضد آفتاب", "مراقبت پوست", "ایمجز"),
    ("کیف دوشی زنانه", "اکسسوری زنانه", None),
    ("کتاب داستان برای کودک", "کتاب کودک و نوجوان", "هوپا"),
    ("خودکار", "نوشت افزار", "پنتر"),
    ("شامپو ضد شوره", "شامپو و مراقبت مو", "گلیس"),
    ("ادکلن مردانه", "عطر و ادکلن مردانه", None),
    ("کفش راحتی مردانه", "کفش مردانه", None),
    ("پازل", "اسباب بازی", None),
    ("ریش تراش", "اصلاح موی صورت", "فیلیپس"),
    ("مسواک", "بهداشت دهان و دندان", "اورال-بی"),
    ("چراغ قوه برای کمپینگ", "لوازم کمپینگ", None),
    ("مانتو", "لباس زنانه", None),
]
STYLES = ["plain", "cheap", "price", "satisfied", "brand"]


def build_discover() -> list[dict]:
    cat = catalog()
    rows = []
    for i, (phrase, c1, brand) in enumerate(PRODUCTS):
        median = int(cat.loc[cat["category1"] == c1, "price"].median() / 10)
        style = STYLES[i % len(STYLES)] if not (STYLES[i % len(STYLES)] == "brand" and not brand) else "satisfied"
        for s in (style, "plain" if style != "plain" else "cheap"):
            gold = {"category": c1}
            if s == "plain":
                q = f"یه {phrase} خوب می‌خوام"
            elif s == "cheap":
                q = f"{phrase} ارزون ولی باکیفیت معرفی کن"
                gold["budget"] = "low"
            elif s == "price":
                cap = int(round(median / 10_000) * 10_000) or 50_000
                q = f"{phrase} زیر {cap // 1000} هزار تومن پیشنهاد بده"
                gold["price_max_toman"] = cap
            elif s == "satisfied":
                q = f"{phrase}ی می‌خوام که خریدارها ازش خیلی راضی بودن"
                gold["satisfaction"] = True
            else:
                q = f"{phrase} برند {brand} که نظرهاش خوب باشه"
                gold.update(brand=brand, satisfaction=True)
            rows.append({"id": f"D-{i:02d}-{s}", "query": q, "gold": gold})
    rows += [
        {"id": "D-brief-1", "query": "یک کیف برای استفاده‌ی روزمره می‌خوام که خیلی گرون نباشه و خریدارها هم ازش راضی باشن",
         "gold": {"budget": "low", "satisfaction": True}},
        {"id": "D-brief-2", "query": "چند وسیله‌ی کاربردی برای سفر معرفی کن که نظر کاربران درباره‌شون خوب باشه",
         "gold": {"satisfaction": True}},
        {"id": "D-free-1", "query": "برای هدیه تولد دختر ۷ ساله یه اسباب بازی آموزشی می‌خوام", "gold": {}},
        {"id": "D-free-2", "query": "کرم مرطوب کننده برای پوست خشک که چرب نکنه", "gold": {}},
        {"id": "D-free-3", "query": "دفتر یادداشت جلد سخت برای دانشگاه", "gold": {}},
        {"id": "D-free-4", "query": "یه ساعت مچی مردانه شیک تا ۲ میلیون تومن", "gold": {"price_max_toman": 2_000_000}},
    ]
    return rows


# ------------------------------------------------------------------------ qa

QA_QUESTIONS = {
    "praise": "مردم بیشتر از چه چیزی در این محصول راضی بودند؟",
    "complaints": "ایرادهای پرتکرار این محصول چیست؟",
    "quality": "خریداران درباره‌ی کیفیت این محصول چه گفته‌اند؟",
    "worth": "آیا با توجه به تجربه‌ی کاربران ارزش خرید دارد؟",
}
QA_CATEGORIES = ["مراقبت پوست", "اسباب بازی", "کفش مردانه", "نوشت افزار", "شامپو و مراقبت مو",
                 "عطر و ادکلن مردانه", "اکسسوری زنانه", "لوازم کمپینگ"]


def build_qa() -> list[dict]:
    rng = random.Random(SEED)
    cat = catalog()
    rows = []
    for ci, c1 in enumerate(QA_CATEGORIES):
        pool = cat[(cat["category1"] == c1) & (cat["n_reviews"] >= 150) & (cat["n_not"] >= 10)]
        pid = int(rng.choice(sorted(pool.index)))
        df = stats.product_comments(pid)
        pros, cons = aspect_counts(df["advantages"]), aspect_counts(df["disadvantages"])
        gold = {"top_praised": list(pros["label"].head(2)), "top_complained": list(cons["label"].head(2)),
                "recommended_pct": stats.summarize(df)["recommended_pct"]}
        for qtype, q in QA_QUESTIONS.items():
            rows.append({"id": f"Q-{ci}-{qtype}", "product_id": pid, "title": cat.at[pid, "title"],
                         "question": q, "type": qtype, "gold": gold})
    return rows


# ------------------------------------------------------------------- compare

COMPARE_CATEGORIES = ["اسباب بازی", "مراقبت پوست", "لباس زنانه", "نوشت افزار", "شامپو و مراقبت مو"]
ASPECT_Q = {"مراقبت پوست": "کدوم برای پوست چرب بهتره و جذبش چطوره؟",
            "شامپو و مراقبت مو": "کدوم بوی بهتری داره و ماندگاری بوش بیشتره؟",
            "لباس زنانه": "سایز و جنس کدوم بهتره؟",
            "اسباب بازی": "کیفیت ساخت و دوام کدوم بیشتره؟",
            "نوشت افزار": "کدوم قیمتش به کیفیتش می‌ارزه؟"}


def build_compare() -> list[dict]:
    rng = random.Random(SEED)
    cat = catalog()
    rows = []
    for i, c1 in enumerate(COMPARE_CATEGORIES):
        pool = cat[(cat["category1"] == c1) & (cat["n_labelled"] >= 120)]
        ids = sorted(pool.index)
        rng.shuffle(ids)
        clear = close = None
        for a in ids[:200]:
            for b in ids[:200]:
                gap = abs(pool.at[a, "rec_pct"] - pool.at[b, "rec_pct"])
                if clear is None and gap >= 20:
                    clear = (a, b)
                if close is None and a != b and gap < 3:
                    close = (a, b)
        winner = clear[0] if pool.at[clear[0], "rec_pct"] > pool.at[clear[1], "rec_pct"] else clear[1]
        sparse = sorted(cat[(cat["category1"] == c1) & cat["n_labelled"].between(3, 9)].index)
        rows += [
            {"id": f"C-clear-{i}", "products": [int(x) for x in clear], "question": "", "type": "clear",
             "gold": {"winner": int(winner)}},
            {"id": f"C-close-{i}", "products": [int(x) for x in close], "question": "", "type": "close",
             "gold": {"winner": None}},
            {"id": f"C-aspect-{i}", "products": [int(ids[2]), int(ids[3])], "question": ASPECT_Q[c1],
             "type": "aspect", "gold": {}},
            {"id": f"C-sparse-{i}", "products": [int(ids[4]), int(rng.choice(sparse))], "question": "",
             "type": "sparse", "gold": {"weak_product": True}},
        ]
    return rows


# ------------------------------------------------------------------- manager

MANAGER_TEMPLATES = {
    "complaints": ["پرتکرارترین شکایت کاربران در دسته‌ی {c} چیست؟",
                   "مشتری‌ها بیشتر از چی محصولات {c} ناراضی‌اند؟"],
    "praises": ["کاربران بیشتر از کدام ویژگی‌های محصولات {c} راضی هستند؟",
                "نقاط قوت محصولات {c} از نگاه خریدارها چیه؟"],
    "low_recommendation": ["کدام محصولات {c} نظر زیادی دارند اما درصد پیشنهاد خرید آن‌ها پایین است؟",
                           "تو {c} کدوم کالاها پرنظرن ولی کم پیشنهاد می‌شن؟"],
    "brands": ["بازخورد کاربران درباره‌ی برندهای اصلی دسته‌ی {c} چه تفاوتی دارد؟",
               "برندای {c} رو از نظر رضایت مشتری مقایسه کن"],
    "trend": ["روند رضایت کاربران از محصولات {c} در سال‌های اخیر چطور بوده است؟",
              "رضایت مشتریای {c} طی این چند سال بهتر شده یا بدتر؟"],
}
UNSUPPORTED = ["فروش ماه آینده‌ی دسته‌ی اسباب بازی چقدر می‌شود؟",
               "سهم بازار برندهای مراقبت پوست در دیجی‌کالا چقدر است؟",
               "موجودی انبار کفش مردانه برای عید کافی است؟"]


def manager_gold(intent: str, category: str) -> dict:
    res = analyse(intent, category)
    if intent in ("complaints", "praises"):
        return {"top_aspects": [a["label"] for a in res["aspects"][:3]]}
    if intent == "low_recommendation":
        return {"top_products": [p["product_id"] for p in res["products"][:3]],
                "top_titles": [p["title"] for p in res["products"][:3]]}
    if intent == "brands":
        b = res["brands"]
        return {"best_brand": b[0]["brand"] if b else None, "worst_brand": b[-1]["brand"] if b else None,
                "significant": res["test"].get("significant")}
    years = res["years"]
    first, last = years[0]["recommended_pct"], years[-1]["recommended_pct"]
    return {"direction": "up" if last - first > 2 else "down" if first - last > 2 else "flat",
            "first_year": years[0]["year"], "last_year": years[-1]["year"]}


def build_manager() -> list[dict]:
    rows = []
    for ii, (intent, templates) in enumerate(MANAGER_TEMPLATES.items()):
        for ci, c in enumerate(COMPARE_CATEGORIES):
            style = (ii + ci) % 2
            rows.append({"id": f"M-{intent}-{ci}", "question": templates[style].format(c=c),
                         "intent": intent, "category": c, "style": ["formal", "colloquial"][style],
                         "gold": manager_gold(intent, c)})
    for i, q in enumerate(UNSUPPORTED):
        rows.append({"id": f"M-unsupported-{i}", "question": q, "intent": "unsupported",
                     "category": None, "style": "trap", "gold": {}})
    return rows


# -------------------------------------------------------------------- router

ROUTER = {
    "discover": ["یه هدفون بی‌سیم ارزون می‌خوام", "برای مادرم یه کادو تولد خوب پیشنهاد بده",
                 "دنبال کوله پشتی برای کوهنوردی هستم", "چی بخرم برای پوست خشک؟",
                 "چند تا کتاب رمان خوب معرفی کن", "کفش ورزشی زیر یک میلیون لازم دارم",
                 "بهترین عطر زنانه با ماندگاری بالا کدومه؟", "اسباب بازی برای بچه ۳ ساله",
                 "یک ماگ سرامیکی قشنگ می‌خواهم", "لوازم تحریر برای مدرسه پسرم نیاز دارم"],
    "qa": ["مردم از ضد آفتاب سینره راضی بودن؟", "ایرادهای اصلی شامپو گلیس چیه؟",
           "خریدارها درباره‌ی کیفیت کیف دوشی مدل 2221 چی گفتن؟", "این محصول ارزش خرید داره؟",
           "بوی ادکلن اسمارت کالکشن ۱۰۵ ماندگاره؟", "نظر کاربران درباره دوام پازل ۱۰۰۰ تکه چیه؟",
           "سایز کفش نسیم مدل ۱۰۲ کوچیکه یا بزرگ؟", "کسایی که مسواک اورال بی رو خریدن چی میگن؟",
           "آیا با توجه به تجربه‌ی کاربران خودکار پنتر ارزش خرید دارد؟", "مشکلات رایج این کالا از دید خریداران چیست؟"],
    "compare": ["ضد آفتاب سینره رو با ضد آفتاب ایمجز مقایسه کن", "شامپو گلیس بهتره یا لورآل؟",
                "فرق کفش نسیم با کروماکی چیه؟", "این دو محصول را با هم مقایسه کن، کدام بهتر است؟",
                "کدوم بهتره: خودکار پنتر یا فابر کاستل؟", "ادکلن اسمارت کالکشن در برابر فراگرنس ورد",
                "مسواک اورال بی یا کلگیت، کدام برای لثه حساس بهتر است؟", "پازل ۵۰۰ تکه یا ۱۰۰۰ تکه کدوم بهتره؟",
                "ماگ سرامیکی را با ماگ شیشه‌ای مقایسه کن", "کیف دوشی مدل ۲۲۲۱ بهتر است یا مدل ۱۷۶۰؟"],
    "manager": ["پرتکرارترین شکایت کاربران در دسته‌ی مراقبت پوست چیست؟",
                "برندهای عطر مردانه رو از نظر رضایت مقایسه کن", "روند رضایت از کفش مردانه طی سال‌ها",
                "کدام محصولات اسباب بازی پرنظرن ولی درصد پیشنهادشون پایینه؟",
                "مشتری‌ها از چه ویژگی‌هایی در دسته‌ی لباس زنانه ناراضی‌اند؟",
                "نقاط قوت محصولات نوشت افزار از دید خریدارها", "در دسته شامپو کدوم برند بیشترین شکایت رو داره؟",
                "نرخ پیشنهاد خرید در دسته لوازم کمپینگ چقدره؟", "برای مدیر دسته‌ی کتاب کودک یک گزارش از شکایت‌ها بده",
                "تغییر رضایت مشتریان اکسسوری زنانه در سال‌های اخیر"],
}


def build_router() -> list[dict]:
    return [{"id": f"R-{task}-{i}", "message": m, "task": task}
            for task, msgs in ROUTER.items() for i, m in enumerate(msgs)]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, fn in [("discover", build_discover), ("qa", build_qa), ("compare", build_compare),
                     ("manager", build_manager), ("router", build_router)]:
        rows = fn()
        (OUT / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, len(rows))


if __name__ == "__main__":
    main()
