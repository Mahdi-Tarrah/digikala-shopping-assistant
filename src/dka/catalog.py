"""Product catalogue used by search and discovery.

Which products: those with at least 5 reviews (147,711 of 948,352). Every
recommendation in this system is justified by what buyers said, and below
5 reviews there is nothing to say; the Wilson lower bound below already
discounts small samples, so a higher cut-off would only hide products.

Per product, all computed from every review of the product:
* recommendation share among yes/no answers and its 95% Wilson lower bound
  (a product with 9/10 "yes" ranks below one with 180/200);
* mean star rating, number of reviews, buyer share;
* the three most praised and the most criticised aspects;
* price and its percentile inside the second-level category.

Run: python -m dka.catalog   (about 3 minutes)
"""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

from . import stats
from .aspects import LABELS, phrase_aspects
from .config import INDEX_DIR

MIN_REVIEWS = 5
PATH = INDEX_DIR / "catalog.parquet"


def wilson_lower(pos: np.ndarray, n: np.ndarray, z: float = 1.96) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    p = np.divide(pos, n, out=np.zeros_like(n), where=n > 0)
    denom = 1 + z * z / np.maximum(n, 1)
    centre = p + z * z / (2 * np.maximum(n, 1))
    margin = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z * z / (4 * np.maximum(n, 1) ** 2))
    return np.where(n > 0, (centre - margin) / denom, 0.0)


def _top_aspects(lists: pd.Series, k: int) -> list[str]:
    c: Counter = Counter()
    for points in lists:
        if len(points):
            c.update({a for p in points for a in phrase_aspects(p)})
    c.pop("other", None)
    c.pop("general", None)
    return [LABELS[a] for a, _ in c.most_common(k)]


def build() -> pd.DataFrame:
    df = stats.comments()
    counts = df["product_id"].value_counts()
    keep = counts[counts >= MIN_REVIEWS].index
    sub = df[df["product_id"].isin(keep)]
    status = sub["recommendation_status"].astype(str)
    g = pd.DataFrame({
        "product_id": sub["product_id"],
        "rec": status.eq("recommended"), "not": status.eq("not_recommended"),
        "no": status.eq("no_idea"), "rate": sub["rate"], "buyer": sub["is_buyer"],
    }).groupby("product_id")
    agg = g.agg(n_reviews=("rec", "size"), n_rec=("rec", "sum"), n_not=("not", "sum"),
                n_no_idea=("no", "sum"), mean_rate=("rate", "mean"), buyer_share=("buyer", "mean"))
    agg["n_labelled"] = agg["n_rec"] + agg["n_not"]
    agg["rec_pct"] = (100 * agg["n_rec"] / agg["n_labelled"].replace(0, np.nan)).round(1)
    agg["satisfaction"] = wilson_lower(agg["n_rec"].to_numpy(), agg["n_labelled"].to_numpy())

    pros = sub.groupby("product_id")["advantages"].apply(lambda s: _top_aspects(s, 3))
    cons = sub.groupby("product_id")["disadvantages"].apply(lambda s: _top_aspects(s, 2))
    agg["top_pros"] = pros.reindex(agg.index)
    agg["top_cons"] = cons.reindex(agg.index)

    prod = stats.products()[["title_fa", "Brand", "Category1", "Category2", "Price", "Is_Fake"]]
    out = agg.join(prod, how="inner").rename(columns={"title_fa": "title", "Brand": "brand",
                                                       "Category1": "category1",
                                                       "Category2": "category2", "Price": "price"})
    out["category2"] = out["category2"].fillna(out["category1"])
    out["price_pct_in_category"] = (out.groupby("category2")["price"].rank(pct=True) * 100).round(0)
    out["mean_rate"] = out["mean_rate"].round(2)
    out["buyer_share"] = out["buyer_share"].round(3)
    out = out.reset_index().rename(columns={"index": "product_id"})
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(PATH, index=False)
    return out


@lru_cache(maxsize=1)
def catalog() -> pd.DataFrame:
    return pd.read_parquet(PATH).set_index("product_id")


if __name__ == "__main__":
    import time
    t = time.time()
    c = build()
    print(len(c), "products", f"{time.time() - t:.0f}s")
    print(c.head(3).T)
