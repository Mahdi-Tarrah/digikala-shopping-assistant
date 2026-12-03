"""Persian sentence embeddings with Yalda-Embedding (Qwen3-0.6B, Persian).

Settings: FP16 on GPU, the 1,024-d output truncated to its first 768
Matryoshka dimensions, L2-normalised, stored as INT8 with one scale per
vector (4x smaller, ranking practically unchanged). Questions use the
model's "query" prompt, documents no prompt.

Review vectors are computed per product on first use and cached on disk
(cache/review_vectors/), so a second question about a product is instant
even without a GPU.
"""

from __future__ import annotations

import threading
from functools import lru_cache

import numpy as np

from .config import CACHE_DIR, EMBED_MODEL, MODELS_DIR, env

DIM = 768
REVIEW_TOKENS = 256
# One encode at a time: concurrent fp16 encodes from several threads mix up
# attention dtypes inside the model, and a single GPU gains nothing from it.
_encode_lock = threading.RLock()


def encode(texts: list[str], **kwargs) -> np.ndarray:
    with _encode_lock:
        return model().encode(texts, normalize_embeddings=False, convert_to_numpy=True,
                              show_progress_bar=kwargs.pop("show_progress_bar", False), **kwargs)


@lru_cache(maxsize=1)
def model():
    import torch
    from sentence_transformers import SentenceTransformer

    local = MODELS_DIR / "Yalda-Embedding"
    path = env("YALDA_MODEL_DIR", str(local) if local.exists() else EMBED_MODEL)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    m = SentenceTransformer(path, device=device, model_kwargs=kwargs)
    m.max_seq_length = REVIEW_TOKENS
    return m


def truncate_normalise(vecs: np.ndarray) -> np.ndarray:
    vecs = vecs[:, :DIM].astype(np.float32)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True).clip(min=1e-12)


def to_int8(vecs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scales = np.abs(vecs).max(axis=1, keepdims=True).clip(min=1e-12) / 127.0
    q = np.clip(np.round(vecs / scales), -127, 127).astype(np.int8)
    return q, scales.astype(np.float32)


@lru_cache(maxsize=1024)
def query_vector(query: str) -> np.ndarray:
    vec = encode([query], prompt_name="query")
    return truncate_normalise(vec)[0]


def review_text(row) -> str:
    parts = [row.title] if isinstance(row.title, str) and row.title else []
    parts.append(row.body)
    if len(row.advantages):
        parts.append("نقاط قوت: " + "، ".join(row.advantages))
    if len(row.disadvantages):
        parts.append("نقاط ضعف: " + "، ".join(row.disadvantages))
    return " | ".join(p for p in parts if p)


@lru_cache(maxsize=128)
def product_reviews(product_id: int) -> tuple[np.ndarray, np.ndarray]:
    """(comment ids, unit vectors) for the reviews of one product."""
    from .stats import product_comments

    df = product_comments(int(product_id))
    df = df[df["body"].str.len() >= 10]
    ids = df["comment_id"].to_numpy(np.int64)
    if not len(ids):
        return ids, np.zeros((0, DIM), dtype=np.float32)
    disk = CACHE_DIR / "review_vectors" / f"{int(product_id)}.npz"
    if disk.exists():
        with np.load(disk) as z:
            if np.array_equal(z["ids"], ids):
                return ids, z["q"].astype(np.float32) * z["scales"]
    texts = [review_text(r) for r in df.itertuples()]
    vecs = truncate_normalise(encode(texts, prompt_name="document", batch_size=32))
    q, scales = to_int8(vecs)
    disk.parent.mkdir(parents=True, exist_ok=True)
    np.savez(disk, ids=ids, q=q, scales=scales)
    return ids, q.astype(np.float32) * scales


def dense_rank(query: str, product_id: int) -> list[int]:
    ids, vecs = product_reviews(int(product_id))
    if not len(ids) or not query.strip():
        return []
    order = np.argsort(-(vecs @ query_vector(query)), kind="stable")
    return [int(ids[i]) for i in order]
