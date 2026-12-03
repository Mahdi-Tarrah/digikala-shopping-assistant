"""Find the reviews of one product that answer a question.

Hybrid ranking inside the product: BM25 over the review texts (exact
words such as "بو", "چسبندگی", "سایز") and Yalda vectors (paraphrases),
fused with Reciprocal Rank Fusion. An optional pool filter keeps, for
example, only reviews with a complaint when the question asks about
problems. Used by review QA (part 2) and the product comparison (part 3).
"""

from __future__ import annotations

import os

import pandas as pd

from . import embed, stats
from .search import BM25, RRF_K
from .text import tokens

MAX_CHARS = 350


def review_text(row, max_chars: int = MAX_CHARS) -> str:
    text = embed.review_text(row)
    return text if len(text) <= max_chars else text[:max_chars] + "…"


def rank(question: str, product_id: int, pool: pd.Series | None = None,
         mode: str | None = None) -> list[int]:
    """Comment ids of the product's reviews, most relevant first.

    mode: "bm25", "dense" or "hybrid" (default from REVIEW_RETRIEVER, "dense":
    it won the retrieval ablation, precision@8 dense 83%, hybrid 79%, BM25 77%).
    pool: optional boolean mask over product_comments(product_id).
    """
    mode = mode or os.environ.get("REVIEW_RETRIEVER", "dense")
    df = stats.product_comments(int(product_id))
    df = df[df["body"].str.len() >= 10]
    if pool is not None:
        df = df[pool.reindex(df.index).fillna(False).astype(bool)]
    if df.empty:
        return []
    allowed = set(df["comment_id"].astype(int))
    fused: dict[int, float] = {}
    if mode in ("bm25", "hybrid"):
        docs = [tokens(embed.review_text(r)) for r in df.itertuples()]
        scores = BM25(docs).scores(tokens(question))
        order = scores.argsort()[::-1]
        ids = df["comment_id"].to_numpy()
        for r, i in enumerate(order):
            if scores[i] <= 0:
                break
            fused[int(ids[i])] = fused.get(int(ids[i]), 0.0) + 1.0 / (RRF_K + r)
    if mode in ("dense", "hybrid"):
        dense = [c for c in embed.dense_rank(question, int(product_id)) if c in allowed]
        for r, cid in enumerate(dense):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
    ranked = sorted(fused, key=lambda c: -fused[c])
    # Reviews that matched nothing go last, most helpful (likes) first.
    rest = df[~df["comment_id"].isin(fused)].sort_values("likes", ascending=False)
    return ranked + [int(c) for c in rest["comment_id"]]


def rows(product_id: int, comment_ids: list[int]) -> pd.DataFrame:
    """Review rows in the given order, with a display text column."""
    df = stats.product_comments(int(product_id)).set_index("comment_id", drop=False)
    ids = [c for c in comment_ids if c in df.index]
    out = df.loc[ids].copy()
    out["text"] = [review_text(r) for r in out.itertuples()]
    return out
