"""Shared evaluation for every recommendation model.

* Macro F1 is the main metric (all three classes matter equally).
* Class biases are tuned on VALIDATION only (a small grid over log-prob
  offsets) and applied unchanged to TEST, so the test score is honest.
"""

from __future__ import annotations

import itertools
import json

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from ..config import RESULTS_DIR

LABELS = ["recommended", "not_recommended", "no_idea"]


def to_index(labels) -> np.ndarray:
    lookup = {name: i for i, name in enumerate(LABELS)}
    return np.array([lookup[x] for x in labels])


def tune_bias(logp_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    """Offsets for classes 1 and 2 (class 0 fixed) that maximise Macro F1."""
    grid = np.arange(-3.0, 3.01, 0.1)
    best, best_bias = -1.0, np.zeros(3)
    for b1, b2 in itertools.product(grid, grid):
        bias = np.array([0.0, b1, b2])
        score = f1_score(y_val, (logp_val + bias).argmax(1), average="macro")
        if score > best:
            best, best_bias = score, bias
    return best_bias


def report(name: str, logp_val: np.ndarray, y_val: np.ndarray, logp_test: np.ndarray,
           y_test: np.ndarray, extra: dict | None = None) -> dict:
    raw_test = f1_score(y_test, logp_test.argmax(1), average="macro")
    bias = tune_bias(logp_val, y_val)
    pred = (logp_test + bias).argmax(1)
    out = {
        "model": name,
        "macro_f1_test": round(float(f1_score(y_test, pred, average="macro")), 4),
        "macro_f1_test_without_bias": round(float(raw_test), 4),
        "macro_f1_val": round(float(f1_score(y_val, (logp_val + bias).argmax(1), average="macro")), 4),
        "accuracy_test": round(float((pred == y_test).mean()), 4),
        "bias": bias.round(2).tolist(),
        "per_class": {k: {m: round(v, 4) for m, v in d.items() if m != "support"}
                      for k, d in classification_report(y_test, pred, target_names=LABELS,
                                                        output_dict=True).items()
                      if k in LABELS},
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "n_test": int(len(y_test)),
        **(extra or {}),
    }
    path = RESULTS_DIR / "recommend"
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{name}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(path / f"{name}_test_pred.npy", pred.astype(np.int8))
    return out
