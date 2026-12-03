"""Predict the recommendation status of one review text (used by the app).

Loads the LoRA model when it exists (GPU if available) with the class
biases tuned on validation; otherwise falls back to the TF-IDF baseline.
"""

from __future__ import annotations

import json
from functools import lru_cache

import numpy as np

from ..config import RESULTS_DIR, ROOT
from .evaluate import LABELS

LORA_DIR = ROOT / "models" / "recommend-lora"
TFIDF_PATH = ROOT / "models" / "recommend-tfidf.joblib"


def _bias(name: str) -> np.ndarray:
    path = RESULTS_DIR / "recommend" / f"{name}.json"
    if path.exists():
        return np.array(json.loads(path.read_text(encoding="utf-8"))["bias"], dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


@lru_cache(maxsize=1)
def _lora():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from .finetune import backbone_path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(LORA_DIR)
    base = AutoModelForSequenceClassification.from_pretrained(backbone_path(), num_labels=3,
                                                              torch_dtype=dtype)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, LORA_DIR).to(device).eval()
    return tok, model, device


@lru_cache(maxsize=1)
def _tfidf():
    import joblib
    return joblib.load(TFIDF_PATH)


def predict(text: str) -> dict:
    if (LORA_DIR / "adapter_config.json").exists():
        import torch
        tok, model, device = _lora()
        with torch.no_grad():
            enc = tok([text], truncation=True, max_length=128, return_tensors="pt").to(device)
            logp = torch.log_softmax(model(**enc).logits.float(), -1).cpu().numpy()[0]
        name = "yalda_lora"
    else:
        vec, clf = _tfidf()
        logp = clf.predict_log_proba(vec.transform([text]))[0]
        name = "tfidf_logreg"
    adjusted = logp + _bias(name)
    probs = np.exp(adjusted - adjusted.max())
    probs /= probs.sum()
    return {"label": LABELS[int(adjusted.argmax())], "model": name,
            "probabilities": {LABELS[i]: round(float(p), 3) for i, p in enumerate(probs)}}
