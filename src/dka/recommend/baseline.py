"""Baselines for recommendation prediction.

1. Majority class (always "recommended").
2. TF-IDF (word 1-2 grams + character 2-5 grams) + logistic regression.

Run: python -m dka.recommend.baseline
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from ..config import ROOT

from .data import OUT
from .evaluate import report, to_index


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(OUT / f"{name}.parquet")


def main() -> None:
    train, val, test = load("train"), load("val"), load("test")
    y_tr, y_va, y_te = (to_index(d["label"]) for d in (train, val, test))

    majority = np.full((len(test), 3), -9.0)
    majority[:, 0] = 0.0
    print(report("majority", np.tile([0.0, -9, -9], (len(val), 1)), y_va, majority, y_te))

    start = time.time()
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=400_000, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=5,
                           max_features=400_000, sublinear_tf=True)
    vec = FeatureUnion([("word", word), ("char", char)])
    x_tr = vec.fit_transform(train["text"])
    x_va, x_te = vec.transform(val["text"]), vec.transform(test["text"])
    clf = LogisticRegression(C=4.0, max_iter=300, solver="saga")
    clf.fit(x_tr, y_tr)
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump((vec, clf), ROOT / "models" / "recommend-tfidf.joblib", compress=3)
    train_s = time.time() - start
    t0 = time.time()
    logp_te = clf.predict_log_proba(x_te)
    infer_ms = 1000 * (time.time() - t0) / len(test)
    logp_va = clf.predict_log_proba(x_va)
    np.save(OUT / "tfidf_logp_val.npy", logp_va)
    np.save(OUT / "tfidf_logp_test.npy", logp_te)
    print(report("tfidf_logreg", logp_va, y_va, logp_te, y_te,
                 {"train_seconds": round(train_s), "inference_ms_per_review": round(infer_ms, 3),
                  "features": int(x_tr.shape[1])}))


if __name__ == "__main__":
    main()
