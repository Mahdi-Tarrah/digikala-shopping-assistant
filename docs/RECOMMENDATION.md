# Recommendation prediction: design and results

Task: from the text of a review, predict `recommended`, `not_recommended` or
`no_idea`. Main metric: **Macro F1** (all three classes count equally).

## Data and leakage control

| Step | Number |
|---|---|
| Reviews with a recommendation label | 5,258,955 |
| Split by product id (hash, 80 / 10 / 10) | train 4,200,767 · val 521,110 · test 537,078 |
| Training texts removed because the same text appears in val or test | 914,580 |
| Training sample, balanced (one third per class) | 150,000 (LoRA) · 360,000 (TF-IDF) |
| Validation, natural mix | 40,000 (79.1% / 9.6% / 11.3%) |
| Test, natural mix | 100,000 (79.2% / 9.7% / 11.2%) |

* **Input is text only:** review title, body, pros and cons. The star rating is
  not used.
* **Split by product.** All reviews of a product are in one split, so the model
  never sees other reviews of a test product.
* **Duplicates.** Short texts such as "عالی" occur thousands of times. Every
  training text that also occurs in validation or test was removed from
  *training*; validation and test keep the natural data, so the score reflects
  real traffic, short texts included. Code asserts that no product and no exact
  text crosses from training to the other splits.
* **Class balance.** Training is balanced by down-sampling. Then two log-prior
  offsets (one per minority class) are tuned on **validation** to maximise
  Macro F1 and applied unchanged to the test set, which is used once.

## Models

| Model | What it is |
|---|---|
| Majority | always `recommended` |
| TF-IDF + logistic regression | word 1–2-grams + character 2–5-grams (376k features), C = 4 |
| Yalda + LoRA | Yalda-Embedding (Qwen3-0.6B adapted to Persian) with a 3-way head; LoRA r = 16 on all attention and MLP projections, 1.7% of the weights trained, bf16, gradient checkpointing, one epoch, length-grouped batches |

Results are in `results/recommend/*.json` and in the README.
