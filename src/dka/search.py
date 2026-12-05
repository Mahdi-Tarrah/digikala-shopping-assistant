"""Hybrid product search: BM25 over titles + dense Yalda vectors, fused by RRF.

* BM25 (sparse, exact words) is strong for brands, models and rare words.
* Dense vectors understand paraphrases ("کوله برای سفر" ~ "کوله پشتی
  مسافرتی") that share no word with the title.
* Reciprocal Rank Fusion combines the two ranked lists without having to
  calibrate their scores against each other.

Build once: python -m dka.search   (BM25 in seconds; vectors ~5 min on GPU)
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from . import embed
from .catalog import catalog
from .config import INDEX_DIR
from .text import tokens

K1, B = 1.2, 0.75
RRF_K = 60
VEC_PATH = INDEX_DIR / "product_vectors.npz"


def doc_text(row) -> str:
    """Title twice (it matters most), then category and brand."""
    brand = row.brand if isinstance(row.brand, str) and row.brand != "متفرقه" else ""
    return f"{row.title} {row.title} {row.category1} {brand}"


# ------------------------------------------------------------------ BM25

class BM25:
    def __init__(self, docs: list[list[str]]):
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(docs), dtype=np.float32)
        for i, doc in enumerate(docs):
            lengths[i] = len(doc)
            counts: dict[int, int] = {}
            for tok in doc:
                j = vocab.setdefault(tok, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            rows += [i] * len(counts)
            cols += list(counts)
            vals += list(counts.values())
        tf = sp.csr_matrix((np.array(vals, np.float32), (rows, cols)),
                           shape=(len(docs), len(vocab)))
        df = np.bincount(tf.indices, minlength=len(vocab))
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
        norm = K1 * (1 - B + B * lengths / max(lengths.mean(), 1))
        tf = tf.tocoo()
        weighted = tf.data * (K1 + 1) / (tf.data + norm[tf.row])
        self.matrix = sp.csc_matrix((weighted, (tf.row, tf.col)), shape=tf.shape)
        self.vocab = vocab

    def scores(self, query: list[str]) -> np.ndarray:
        ids = [self.vocab[t] for t in set(query) if t in self.vocab]
        if not ids:
            return np.zeros(self.matrix.shape[0], dtype=np.float32)
        sub = self.matrix[:, ids] @ self.idf[ids]
        return np.asarray(sub).ravel()


@lru_cache(maxsize=1)
def bm25() -> tuple[BM25, np.ndarray]:
    cat = catalog()
    docs = [tokens(doc_text(r)) for r in cat.itertuples()]
    return BM25(docs), cat.index.to_numpy()


# ----------------------------------------------------------------- dense

def build_vectors() -> None:
    cat = catalog()
    texts = [f"{r.title} | {r.category1}" for r in cat.itertuples()]
    m = embed.model()
    old = m.max_seq_length
    m.max_seq_length = 64
    vecs = m.encode(texts, prompt_name="document", batch_size=256, normalize_embeddings=False,
                    convert_to_numpy=True, show_progress_bar=True)
    m.max_seq_length = old
    vecs = embed.truncate_normalise(vecs)
    q, scales = embed.to_int8(vecs)
    np.savez(VEC_PATH, ids=cat.index.to_numpy(), q=q, scales=scales)


@lru_cache(maxsize=1)
def vectors() -> tuple[np.ndarray, np.ndarray]:
    with np.load(VEC_PATH) as z:
        return z["ids"], (z["q"].astype(np.float32) * z["scales"])


# ---------------------------------------------------------------- search

def _ranks(scores: np.ndarray, top: int) -> dict[int, int]:
    top = min(top, len(scores))
    idx = np.argpartition(-scores, top - 1)[:top]
    idx = idx[np.argsort(-scores[idx], kind="stable")]
    return {int(i): r for r, i in enumerate(idx) if scores[i] > 0}


def search(query: str, top: int = 300, mode: str = "hybrid") -> list[tuple[int, float]]:
    """(product_id, fused score) for the best matches, best first.

    mode = "bm25", "dense" or "hybrid" (used by the retrieval ablation).
    """
    index, ids = bm25()
    if mode in ("hybrid", "dense") and not VEC_PATH.exists():
        mode = "bm25"  # vectors not built yet
    fused: dict[int, float] = {}
    if mode in ("bm25", "hybrid"):
        for i, r in _ranks(index.scores(tokens(query)), top).items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
    if mode in ("dense", "hybrid"):
        vids, vecs = vectors()
        sims = vecs @ embed.query_vector(query)
        for i, r in _ranks(sims, top).items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)
    best = sorted(fused.items(), key=lambda kv: -kv[1])[:top]
    return [(int(ids[i]), s) for i, s in best]


if __name__ == "__main__":
    import time
    t = time.time()
    build_vectors()
    print(f"vectors built in {time.time() - t:.0f}s")


# ------------------------------------------------------------ categories
# Store titles do not always use the shopper's words: shavers are listed as
# "ماشین اصلاح صورت", not "ریش تراش". Category names close in meaning to
# the request are offered to the query parser, which picks the right one,
# and the search then runs inside that category.

@lru_cache(maxsize=1)
def category_vectors() -> tuple[list[str], np.ndarray]:
    """One vector per category: the mean of its products' title vectors (a
    category name alone, e.g. "ترازو", is too short to embed reliably)."""
    vids, vecs = vectors()
    cats = catalog()["category1"].reindex(vids).to_numpy()
    names = sorted({c for c in cats if isinstance(c, str)})
    cents = np.stack([vecs[cats == n].mean(axis=0) for n in names])
    cents /= np.linalg.norm(cents, axis=1, keepdims=True).clip(min=1e-12)
    return names, cents


def similar_categories(text: str, n: int = 15) -> list[str]:
    names, vecs = category_vectors()
    order = np.argsort(-(vecs @ embed.query_vector(text)))[:n]
    return [names[i] for i in order]


def search_in(query: str, categories: list[str], top: int = 300) -> list[tuple[int, float]]:
    """Vector search restricted to some categories."""
    vids, vecs = vectors()
    cat = catalog()
    mask = cat["category1"].reindex(vids).isin(categories).to_numpy()
    if not mask.any():
        return []
    sims = np.where(mask, vecs @ embed.query_vector(query), -1.0)
    return [(int(vids[i]), float(sims[i])) for i in _ranks(sims + 1.0, top)]
