"""Blend the LoRA model with the TF-IDF model (weighted log-probabilities).

The two make different mistakes: TF-IDF sees exact word and character
patterns, the transformer sees meaning. The blend weight and the class
biases are both chosen on validation; the test set is scored once.

Run: python -m dka.recommend.ensemble   (after baseline and finetune)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .data import OUT
from .evaluate import report, to_index, tune_bias
from .finetune import SAVE_DIR


def main() -> None:
    y_va = to_index(pd.read_parquet(OUT / "val.parquet")["label"])
    y_te = to_index(pd.read_parquet(OUT / "test.parquet")["label"])
    lora_va, lora_te = np.load(SAVE_DIR / "logp_val.npy"), np.load(SAVE_DIR / "logp_test.npy")
    tf_va, tf_te = np.load(OUT / "tfidf_logp_val.npy"), np.load(OUT / "tfidf_logp_test.npy")
    best = (-1.0, 1.0)
    for w in np.arange(0.0, 1.01, 0.1):
        blend = w * lora_va + (1 - w) * tf_va
        score = f1_score(y_va, (blend + tune_bias(blend, y_va)).argmax(1), average="macro")
        best = max(best, (score, round(float(w), 1)))
    w = best[1]
    print(report("ensemble_lora_tfidf", w * lora_va + (1 - w) * tf_va, y_va,
                 w * lora_te + (1 - w) * tf_te, y_te, {"lora_weight": w}))


if __name__ == "__main__":
    main()
