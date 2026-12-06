"""Held-out evaluation sets, built after all design choices were frozen.

The main sets were used while building the system (choosing vector search,
fixing discovery and QA), so their scores are slightly optimistic. These
sets use other product types, other categories, other products and another
seed, and were run once, with no change to the system afterwards.

Run: python -m dka.eval.heldout          -> eval_sets/heldout/*.json
     EVAL_SPLIT=heldout python -m dka.eval.run discover qa compare manager --defer-judge
"""

from __future__ import annotations

import json

from . import sets as S

PRODUCTS = [
    ("کرم مرطوب کننده", "مراقبت پوست", "نیوآ"),
    ("کوله پشتی", "اکسسوری زنانه و مردانه", None),
    ("رمان", "کتاب شعر و ادبیات", None),
    ("مداد رنگی", "ابزار نقاشی و رنگ آمیزی", "فابر کاستل"),
    ("لاک ناخن", "بهداشت و زیبایی ناخن", None),
    ("کفش ورزشی زنانه", "کفش زنانه", None),
    ("عطر زنانه", "عطر و ادکلن زنانه", None),
    ("ماشین کنترلی", "اسباب بازی", None),
    ("دفتر مشق", "دفتر و کاغذ و مقوا", None),
    ("پیراهن مردانه", "لباس مردانه", None),
    ("رژ لب", "آرایش لب", None),
    ("کیسه خواب", "لوازم کمپینگ", None),
]
FREE = [
    {"id": "H-free-1", "query": "یه هدیه برای همکارم که اهل کتاب خوندنه، زیر ۲۰۰ هزار تومن", "gold": {"price_max_toman": 200_000}},
    {"id": "H-free-2", "query": "شامپو بچه که چشم رو نسوزونه", "gold": {}},
    {"id": "H-free-3", "query": "ساعت مچی زنانه ارزون و شیک", "gold": {"budget": "low"}},
    {"id": "H-free-4", "query": "چیزی برای مرتب کردن میز کارم می‌خوام", "gold": {}},
    {"id": "H-free-5", "query": "زیرانداز برای پیک نیک که خریدارها راضی بودن", "gold": {"satisfaction": True}},
    {"id": "H-free-6", "query": "عروسک برای نوزاد که ایمن باشه", "gold": {}},
]
QA_CATEGORIES = ["کفش زنانه", "عطر جیبی", "لوازم اصلاح مو", "بهداشت و مراقبت بدن",
                 "لباس مردانه", "آرایش مو", "دفتر و کاغذ و مقوا", "اکسسوری مردانه"]
COMPARE_CATEGORIES = ["کفش مردانه", "عطر و ادکلن مردانه", "اکسسوری زنانه", "آرایش مو", "لوازم کمپینگ"]
ASPECT_Q = {"کفش مردانه": "کدوم راحت‌تره و سایزش درست‌تره؟",
            "عطر و ادکلن مردانه": "ماندگاری بوی کدوم بیشتره؟",
            "اکسسوری زنانه": "کیفیت و دوام کدوم بهتره؟",
            "آرایش مو": "کدوم برای موی خشک بهتره؟",
            "لوازم کمپینگ": "کدوم سبک‌تر و راحت‌تر حمل می‌شه؟"}


def main() -> None:
    S.SEED = 2027
    S.PRODUCTS, S.QA_CATEGORIES = PRODUCTS, QA_CATEGORIES
    S.COMPARE_CATEGORIES, S.ASPECT_Q = COMPARE_CATEGORIES, ASPECT_Q
    out = S.OUT / "heldout"
    out.mkdir(parents=True, exist_ok=True)
    used = {q["product_id"] for q in json.loads((S.OUT / "qa.json").read_text(encoding="utf-8"))}
    built = {
        "discover": [dict(q, id="H" + q["id"][1:]) for q in S.build_discover()
                     if not q["id"].startswith(("D-brief", "D-free"))] + FREE,
        "qa": [dict(q, id="H" + q["id"][1:]) for q in S.build_qa() if q["product_id"] not in used],
        "compare": [dict(q, id="H" + q["id"][1:]) for q in S.build_compare()],
        "manager": [dict(q, id="H" + q["id"][1:]) for q in S.build_manager()],
    }
    for name, rows in built.items():
        (out / f"{name}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, len(rows))





# ------------------------------------------------- second fresh set (discover)
# Built after the held-out failures above were fixed, so the fixes are
# measured on requests they were not tuned on.
PRODUCTS2 = [
    ("بالش طبی", "کالای خواب و استراحت طبی", None),
    ("جامدادی", "کیف، کوله و جامدادی", None),
    ("کتاب آشپزی", "کتاب هنر و سرگرمی", None),
    ("ماژیک وایت برد", "لوازم اداری", None),
    ("کرم دست", "بهداشت و مراقبت بدن", None),
    ("صندل زنانه", "کفش زنانه", None),
    ("شلوار جین مردانه", "لباس مردانه", None),
    ("لگو", "اسباب بازی", None),
    ("ریمل", "آرایش چشم", None),
    ("فلاسک", "لوازم کمپینگ", None),
    ("خمیر دندان", "بهداشت دهان و دندان", "سنسوداین"),
    ("ادو پرفیوم زنانه", "عطر و ادکلن زنانه", None),
]
FREE2 = [
    {"id": "G-free-1", "query": "یه چیزی برای گرم نگه داشتن چای تو کوه", "gold": {}},
    {"id": "G-free-2", "query": "دفتر نقاشی برای بچه که کاغذش ضخیم باشه", "gold": {}},
    {"id": "G-free-3", "query": "ژل موی مردانه با ماندگاری بالا زیر ۱۵۰ هزار تومن", "gold": {"price_max_toman": 150_000}},
    {"id": "G-free-4", "query": "کادو برای مادر که اهل آشپزیه", "gold": {}},
    {"id": "G-free-5", "query": "پازل سخت برای بزرگسال که خریدارها پسندیدن", "gold": {"satisfaction": True}},
    {"id": "G-free-6", "query": "کوله پشتی مدرسه ارزون و محکم", "gold": {"budget": "low"}},
]


def build_second() -> None:
    S.SEED = 3030
    S.PRODUCTS = PRODUCTS2
    out = S.OUT / "heldout2"
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(q, id="G" + q["id"][1:]) for q in S.build_discover()
            if not q["id"].startswith(("D-brief", "D-free"))] + FREE2
    (out / "discover.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("heldout2 discover", len(rows))


PRODUCTS3 = [
    ("دمپایی مردانه", "کفش مردانه", None),
    ("خودکار ژله ای", "نوشت افزار", None),
    ("ضد تعریق", "ضد تعریق", None),
    ("کتاب رمان عاشقانه", "کتاب شعر و ادبیات", None),
    ("تی شرت زنانه", "لباس زنانه", None),
    ("عروسک پولیشی", "اسباب بازی", None),
    ("سرم پوست", "مراقبت پوست", None),
    ("چادر مسافرتی", "لوازم کمپینگ", None),
    ("شانه مو", "آرایش مو", None),
    ("کیف پول مردانه", "اکسسوری مردانه", None),
    ("ماسک صورت", "مراقبت پوست", None),
    ("دفتر برنامه ریزی", "دفتر و کاغذ و مقوا", None),
]
FREE3 = [
    {"id": "K-free-1", "query": "یه چیز کاربردی برای سفر با هواپیما", "gold": {}},
    {"id": "K-free-2", "query": "کرم ضد آفتاب بچه که پوستشو اذیت نکنه", "gold": {}},
    {"id": "K-free-3", "query": "هدفون بی سیم خوب و ارزون", "gold": {"budget": "low"}},
    {"id": "K-free-4", "query": "کتاب داستان کوتاه برای شروع کتاب خوندن", "gold": {}},
    {"id": "K-free-5", "query": "عطر مردانه خنک برای تابستون زیر ۳۰۰ هزار تومن", "gold": {"price_max_toman": 300_000}},
    {"id": "K-free-6", "query": "اسباب بازی فکری برای بچه ۵ ساله که بچه ها دوستش داشتن", "gold": {"satisfaction": True}},
]


def build_third() -> None:
    S.SEED = 4040
    S.PRODUCTS = PRODUCTS3
    out = S.OUT / "heldout3"
    out.mkdir(parents=True, exist_ok=True)
    rows = [dict(q, id="K" + q["id"][1:]) for q in S.build_discover()
            if not q["id"].startswith(("D-brief", "D-free"))] + FREE3
    (out / "discover.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("heldout3 discover", len(rows))


if __name__ == "__main__":
    import sys
    {"second": build_second, "third": build_third}.get((sys.argv[1:] or [""])[0], main)()
