"""Zero-shot LLM baseline for recommendation prediction.

Asks the configured LLM to label 1,000 test reviews (the first 1,000 of the
fixed test sample, natural class mix). Answers whether a trained classifier
is worth having when a general model can already read Persian: compare its
Macro F1, latency and cost on the same 1,000 reviews.

Run: python -m dka.recommend.llm_zero_shot [--n 1000]
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .. import llm
from ..config import RESULTS_DIR
from .data import OUT
from .evaluate import LABELS, to_index

PROMPT = """این یک نظر کاربر درباره‌ی محصولی در یک فروشگاه اینترنتی است. حدس بزن کاربر کدام گزینه را برای «پیشنهاد خرید» انتخاب کرده:
recommended (پیشنهاد می‌کنم)، not_recommended (پیشنهاد نمی‌کنم)، no_idea (نظری ندارم).
فقط JSON: {{"label": "recommended" | "not_recommended" | "no_idea"}}

نظر: {text}"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    test = pd.read_parquet(OUT / "test.parquet").head(args.n)
    llm.reset()

    def one(text: str) -> str:
        try:
            out = llm.chat_json([{"role": "user", "content": PROMPT.format(text=text[:1200])}],
                                task="recommend_zero_shot", max_tokens=60)
            label = str(out.get("label", "")).strip()
            return label if label in LABELS else "recommended"
        except Exception:
            return "recommended"

    start = time.time()
    with ThreadPoolExecutor(max_workers=3) as pool:
        preds = list(pool.map(one, test["text"]))
    seconds = time.time() - start
    y, p = to_index(test["label"]), to_index(preds)
    res = {"model": f"llm_zero_shot ({llm.CHAT_MODEL})", "n_test": len(test),
           "macro_f1_test": round(float(f1_score(y, p, average="macro")), 4),
           "accuracy_test": round(float((y == p).mean()), 4),
           "per_class_f1": dict(zip(LABELS, np.round(f1_score(y, p, average=None), 4).tolist())),
           "seconds_per_review": round(seconds / len(test), 3), **llm.usage()}
    path = RESULTS_DIR / "recommend" / "llm_zero_shot.json"
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    # The same 1,000 reviews scored by the trained models, for a fair comparison.
    for name in ("tfidf_logreg", "yalda_lora"):
        pred = np.load(RESULTS_DIR / "recommend" / f"{name}_test_pred.npy")[: len(test)]
        res[f"{name}_macro_f1_same_reviews"] = round(float(f1_score(y, pred, average="macro")), 4)
    path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
