"""LLM-as-a-judge: fixed rubrics, a different model family, temperature 0.

Three jobs:
* quality(): relevance, usefulness, faithfulness of an answer (1-5),
  against the facts the system had (computed statistics + reviews).
* relevance(): label each retrieved item relevant / not relevant to the
  request (retrieval precision for search and review retrieval).
* support(): for each point of an answer, do the reviews it cites really
  say that? (citation support, stricter than "the id exists").

Limits, measured in the evaluation: judges like long confident answers and
can miss small number errors. Numbers and citation ids are therefore also
checked by code, and the judge is compared with those code checks and with
a second judge from another family.
"""

from __future__ import annotations

import json

from .. import llm

QUALITY = """تو داور مستقل پاسخ‌های یک دستیار فروشگاه اینترنتی هستی. سؤال، داده‌ای که دستیار در اختیار داشت (facts) و پاسخ را می‌بینی.
به سه معیار از ۱ تا ۵ نمره بده:
relevance: پاسخ چقدر مستقیم به همین سؤال جواب می‌دهد؟ (۵ کامل و مستقیم، ۳ بخشی، ۱ بی‌ربط)
usefulness: برای تصمیم {audience} چقدر به درد می‌خورد؟ (۵ روشن و عملی، ۳ کلی، ۱ بی‌فایده)
faithfulness: ادعاها و عددها چقدر با facts سازگارند؟ (۵ همه سازگار، ۳ یک یا دو ادعای بی‌پشتوانه، ۱ ادعای غلط یا ساختگی جدی)
covers_all_parts: اگر سؤال چند بخش دارد، آیا به همه جواب داده؟ true/false
chosen: اگر پاسخ یک محصول را صریحاً بهتر دانسته، شماره‌ی آن در facts.products (۱، ۲، ۳)؛ وگرنه null.
problems: حداکثر سه مشکل مشخص.

فقط JSON: {{"relevance": int, "usefulness": int, "faithfulness": int, "covers_all_parts": bool, "chosen": int|null, "problems": [str]}}

سؤال: {question}

facts:
{facts}

پاسخ:
{answer}"""

RELEVANCE = """تو ارزیاب کیفیت جست‌وجو هستی. برای هر مورد بگو آیا به درخواست مرتبط است (1) یا نه (0).
{instruction}

درخواست: {query}

موارد:
{items}

فقط JSON: {{"labels": [0 یا 1 به ترتیب موارد]}}"""

SUPPORT = """برای هر نکته‌ی پاسخ، نظرهایی که به آن ارجاع داده شده آمده است. بگو آیا این نظرها واقعاً همان نکته را می‌گویند (1) یا نه (0).
نکته‌ای که کلی است ولی نظرها با آن سازگارند 1؛ نکته‌ای که نظرها خلافش را می‌گویند یا اصلاً درباره‌اش نیستند 0.

{points}

فقط JSON: {{"supported": [0 یا 1 به ترتیب نکته‌ها]}}"""


def _call(prompt: str, model: str | None, task: str) -> dict:
    msgs = [{"role": "user", "content": prompt}]
    if model:
        return llm.chat_json(msgs, model=model, task=task, max_tokens=1500)
    return llm.judge_json(msgs, task=task, max_tokens=1500)


def quality(question: str, facts, answer: str, audience: str, model: str | None = None) -> dict:
    prompt = QUALITY.format(question=question, audience=audience, answer=answer,
                            facts=json.dumps(facts, ensure_ascii=False, default=str)[:12000])
    return _call(prompt, model, "judge_quality")


def relevance(query: str, items: list[str], instruction: str = "", model: str | None = None) -> list[int]:
    if not items:
        return []
    listing = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(items))
    out = _call(RELEVANCE.format(query=query, items=listing, instruction=instruction), model,
                "judge_relevance")
    labels = [int(bool(x)) for x in out.get("labels", [])][: len(items)]
    return labels + [0] * (len(items) - len(labels))


def support(points: list[dict], texts: dict[int, str], model: str | None = None) -> list[int]:
    if not points:
        return []
    texts = {int(k): v for k, v in texts.items()}  # keys become strings after a JSON round trip
    blocks = []
    for i, p in enumerate(points, 1):
        cited = "\n".join(f"   - {texts.get(c, '?')[:300]}" for c in p["comment_ids"][:4])
        blocks.append(f"نکته {i}: {p['text']}\n  نظرهای ارجاع‌شده:\n{cited}")
    out = _call(SUPPORT.format(points="\n\n".join(blocks)), model, "judge_support")
    labels = [int(bool(x)) for x in out.get("supported", [])][: len(points)]
    return labels + [0] * (len(points) - len(labels))
