"""Leak-free train / validation / test split for recommendation prediction.

Decisions (numbers in docs/RECOMMENDATION.md):

* Input is text only, as the task asks: review title, body, advantages
  and disadvantages. The star rating is not used.
* Split by product (GroupShuffleSplit 80/10/10): every review of a product
  lands in one split, so the model cannot learn a product's reviews in
  training and be tested on its other reviews.
* Exact duplicate texts ("عالی", "خوبه", copy-pasted reviews) are removed
  from TRAINING when the same text appears in validation or test. The
  validation and test splits keep the natural data, short texts included.
* Training is class-balanced by down-sampling (the natural mix is 79%
  recommended), and the decision thresholds are tuned on validation for
  Macro F1, then applied unchanged to the test set.

Run: python -m dka.recommend.data
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from ..config import INDEX_DIR
from ..stats import comments
from ..text import normalize_fa

LABELS = ["recommended", "not_recommended", "no_idea"]
OUT = INDEX_DIR / "recommend"
SEED = 42
TRAIN_PER_CLASS = 120_000
VAL_SIZE = 40_000
TEST_SIZE = 100_000


def review_text(title, body, adv, dis) -> str:
    parts = []
    if isinstance(title, str) and title.strip():
        parts.append(title.strip())
    if isinstance(body, str) and body.strip():
        parts.append(body.strip())
    if adv is not None and len(adv):
        parts.append("مزایا: " + "، ".join(adv))
    if dis is not None and len(dis):
        parts.append("معایب: " + "، ".join(dis))
    return " | ".join(parts)


def _split_of(product_ids: pd.Series) -> pd.Series:
    """Deterministic 80/10/10 split by product id (hash, so it is stable)."""
    h = product_ids.map(lambda p: int(hashlib.md5(str(p).encode()).hexdigest()[:8], 16) % 100)
    return pd.cut(h, [-1, 79, 89, 99], labels=["train", "val", "test"]).astype(str)


def build() -> dict:
    df = comments()
    df = df[df["recommendation_status"].isin(LABELS)]
    df = df[["comment_id", "product_id", "title", "body", "advantages", "disadvantages",
             "recommendation_status"]].copy()
    df["text"] = [review_text(*r) for r in df[["title", "body", "advantages", "disadvantages"]]
                  .itertuples(index=False, name=None)]
    df = df[df["text"].str.len() >= 2]
    df["key"] = df["text"].map(lambda t: normalize_fa(t).replace("‌", " "))
    df["split"] = _split_of(df["product_id"])
    report = {"labelled": len(df), **df["split"].value_counts().to_dict()}

    held_out = set(df.loc[df["split"] != "train", "key"])
    train = df[df["split"] == "train"]
    leak = train["key"].isin(held_out)
    report["train_removed_duplicates_of_val_test"] = int(leak.sum())
    train = train[~leak].drop_duplicates("key")

    rng = np.random.default_rng(SEED)
    parts = []
    for label in LABELS:
        rows = train[train["recommendation_status"] == label]
        n = min(TRAIN_PER_CLASS, len(rows))
        parts.append(rows.sample(n=n, random_state=int(rng.integers(1e9))))
    train_s = pd.concat(parts).sample(frac=1, random_state=SEED)
    val_s = df[df["split"] == "val"].sample(n=VAL_SIZE, random_state=SEED)
    test_s = df[df["split"] == "test"].sample(n=TEST_SIZE, random_state=SEED)

    # Sanity: no product and no exact text crosses from training to the others.
    assert not set(train_s["product_id"]) & set(val_s["product_id"]) | set(test_s["product_id"]) & set(train_s["product_id"])
    assert not set(train_s["key"]) & (set(val_s["key"]) | set(test_s["key"]))

    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["comment_id", "product_id", "text", "recommendation_status"]
    for name, part in [("train", train_s), ("val", val_s), ("test", test_s)]:
        part[cols].rename(columns={"recommendation_status": "label"}).to_parquet(
            OUT / f"{name}.parquet", index=False)
        report[f"{name}_rows"] = len(part)
        report[f"{name}_mix"] = part["recommendation_status"].value_counts(normalize=True).round(3).to_dict()
    return report


if __name__ == "__main__":
    import json
    print(json.dumps(build(), ensure_ascii=False, indent=1, default=str))
