"""LoRA fine-tuning of a Persian encoder for recommendation prediction.

Backbone: Yalda-Embedding (Qwen3-0.6B adapted to Persian). Only low-rank
adapters on the attention and MLP projections plus the new 3-way
classification head are trained (about 1.7% of the weights), in bf16, so
it fits a 12 GB consumer GPU.

Run: python -m dka.recommend.finetune [--max-len 128] [--epochs 1]
Outputs: models/recommend-lora/ (adapter + head) and the validation /
test log-probabilities used by dka.recommend.evaluate.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ..config import MODELS_DIR, ROOT, env
from .data import OUT
from .evaluate import LABELS, report, to_index

SAVE_DIR = ROOT / "models" / "recommend-lora"


def backbone_path() -> str:
    local = MODELS_DIR / "Yalda-Embedding"
    return env("YALDA_MODEL_DIR", str(local) if local.exists() else "Yaldat/Yalda-Embedding")


def load_model(path: str, lora: bool = True):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=3, torch_dtype=torch.bfloat16,
        id2label=dict(enumerate(LABELS)), label2id={n: i for i, n in enumerate(LABELS)})
    model.config.pad_token_id = tok.pad_token_id
    if lora:
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="SEQ_CLS",
                         target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                         "gate_proj", "up_proj", "down_proj"])
        model = get_peft_model(model, cfg)
    return tok, model


def batches(tok, texts, labels, max_len, batch_size, shuffle):
    def collate(items):
        enc = tok([t for t, _ in items], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([y for _, y in items])
        return enc
    items = list(zip(texts, labels))
    # Length-grouped batches: shuffle, then sort inside chunks of 50 batches.
    # Reviews are short (median 35 tokens), so this removes most padding and
    # roughly triples throughput without losing the randomness of the order.
    rng = np.random.default_rng(42)
    order = rng.permutation(len(items))
    lengths = np.array([len(t) for t in texts])
    chunk = batch_size * 50
    groups = []
    for i in range(0, len(order), chunk):
        part = order[i:i + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        groups += [part[j:j + batch_size].tolist() for j in range(0, len(part), batch_size)]
    rng.shuffle(groups)
    return DataLoader(items, batch_sampler=groups, collate_fn=collate, num_workers=0)


@torch.no_grad()
def predict(model, tok, texts, max_len, batch_size=128) -> np.ndarray:
    model.eval()
    order = np.argsort([len(t) for t in texts])  # length-sorted batches are much faster
    out = np.zeros((len(texts), 3), dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        idx = order[i:i + batch_size]
        enc = tok([texts[j] for j in idx], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to("cuda")
        logits = model(**enc).logits.float()
        out[idx] = torch.log_softmax(logits, -1).cpu().numpy()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--train-rows", type=int, default=0, help="0 = all")
    args = ap.parse_args()

    torch.manual_seed(42)
    train = pd.read_parquet(OUT / "train.parquet")
    if args.train_rows:
        train = train.sample(n=args.train_rows, random_state=42)
    val, test = pd.read_parquet(OUT / "val.parquet"), pd.read_parquet(OUT / "test.parquet")

    tok, model = load_model(backbone_path())
    # Recompute activations in the backward pass: without this a batch of 32
    # long reviews needs more than 12 GB and Windows silently spills to
    # system RAM, which is ~10x slower.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.to("cuda")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)", flush=True)

    loader = batches(tok, train["text"].tolist(), to_index(train["label"]).tolist(),
                     args.max_len, args.batch, shuffle=True)
    steps = math.ceil(len(loader) * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.03 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))

    model.train()
    step, start, running = 0, time.time(), 0.0
    while step < steps:
        for batch in loader:
            batch = {k: v.to("cuda") for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 100 == 0 or step == steps:
                rate = step / (time.time() - start)
                print(f"step {step}/{steps} loss {running:.4f} {rate:.2f} it/s "
                      f"eta {(steps - step) / rate / 60:.0f} min", flush=True)
            if step >= steps:
                break
    train_s = time.time() - start

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(SAVE_DIR)
    tok.save_pretrained(SAVE_DIR)

    logp_val = predict(model, tok, val["text"].tolist(), args.max_len)
    t0 = time.time()
    logp_test = predict(model, tok, test["text"].tolist(), args.max_len)
    infer_ms = 1000 * (time.time() - t0) / len(test)
    np.save(SAVE_DIR / "logp_val.npy", logp_val)
    np.save(SAVE_DIR / "logp_test.npy", logp_test)
    res = report("yalda_lora", logp_val, to_index(val["label"]), logp_test, to_index(test["label"]),
                 {"train_seconds": round(train_s), "train_rows": len(train), "steps": steps,
                  "max_len": args.max_len, "trainable_params": trainable, "total_params": total,
                  "inference_ms_per_review": round(infer_ms, 3)})
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
