<div align="center">

<img src="assets/banner.png" alt="Digikala Shopping Assistant" width="100%">

<br>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-2.6-EE4C2C?logo=pytorch&logoColor=white) ![Transformers](https://img.shields.io/badge/HF%20Transformers-LoRA-FFD21E?logo=huggingface&logoColor=black) ![FastAPI](https://img.shields.io/badge/FastAPI-app-009688?logo=fastapi&logoColor=white) ![LLM](https://img.shields.io/badge/LLM-any%20OpenAI--compatible-412991) ![License](https://img.shields.io/badge/license-MIT-green)

**[Results](#results-at-a-glance)** · **[The app](#the-app)** · **[How it works](#how-it-works)** · **[Evaluation](#evaluation)** · **[Recommendation model](#recommendation-prediction)** · **[Failures](#failure-analysis)** · **[Run it](#run-it)**

</div>

A shopping assistant and analytics tool for a large Iranian online store, built on
**6.1 million real Persian reviews** of **948k products**. One app answers five kinds of
requests:

1. **Discover** products from a free Persian request ("a bag for everyday use, not too
   expensive, that buyers liked").
2. **Ask** about one product and get an answer built from its real reviews, every point
   citing review ids.
3. **Compare** two or three products, keeping data, review evidence and the model's own
   inference apart.
4. **Analyse** a category for a manager: complaints, praises, products with many reviews
   but few recommendations, brand differences, trends.
5. **Predict** whether a review recommends the product, from its text alone.

The design rule behind all of it: **code computes every number, the language model only
explains, and nothing reaches the user before code has checked the numbers and the
citations.** Each part is measured against a simple baseline on fixed question sets
whose gold answers are computed from the data.

## Results at a glance

⟪GLANCE⟫

## The app

`python -m dka.server` starts a FastAPI backend and a one-page right-to-left interface.
Each answer shows its latency, token use, how many of its numbers matched the data and
how many of its citations are valid. The recordings below are the real app on the real
data (model: Nemotron 3 Ultra through a free OpenAI-compatible endpoint).

<table>
<tr><td width="50%"><b>Discover</b>: the request is turned into constraints (product,
use, budget, satisfaction), then hybrid search and a satisfaction-aware ranking.<br><img src="assets/discover.gif" width="100%"></td>
<td width="50%"><b>Ask about a product</b>: every point cites review ids; clicking an id
jumps to the review it came from.<br><img src="assets/qa.gif" width="100%"></td></tr>
<tr><td><b>Compare</b>: facts from all reviews, cited evidence per product, and a verdict
the model is not allowed to overstate.<br><img src="assets/compare.gif" width="100%"></td>
<td><b>Manager analytics</b>: exact statistics over every review of a category, with a
significance test for brands.<br><img src="assets/manager.gif" width="100%"></td></tr>
</table>

<table>
<tr><td width="50%"><b>Recommendation prediction</b> with the fine-tuned Yalda + LoRA
classifier.<br><img src="assets/predict.gif" width="100%"></td>
<td width="50%"><b>Bring your own API</b>: plug in any OpenAI-compatible endpoint, test it,
and call every tool from the built-in API console (here a local Ollama model).<br><img src="assets/api.gif" width="100%"></td></tr>
</table>

### Use the tools with your own API

The **API** tab stores a base URL, key and model in your browser and sends them with every
request, so all five tools run on your endpoint (OpenAI, OpenRouter, Groq, Ollama, vLLM, …).
The key is used for that request only; it is never logged, cached or written to disk. The
same works from any client through four optional headers:

```bash
curl -X POST http://127.0.0.1:8000/api/qa \
  -H "Content-Type: application/json" \
  -H "X-LLM-Base-URL: https://api.openai.com/v1" \
  -H "X-LLM-Key: $LLM_KEY" \
  -H "X-LLM-Model: gpt-4o-mini" \
  -d '{"product_id": 1644810, "question": "ایرادهای پرتکرار این محصول چیست؟"}'
```

| Endpoint | Body | Returns |
|---|---|---|
| `POST /api/discover` | `{"query": "...", "k": 5}` | parsed constraints, ranked products with reasons and a supporting review id |
| `POST /api/qa` | `{"product_id": 1644810, "question": "..."}` | answer, points with review ids, product statistics, retrieved reviews, checks |
| `POST /api/compare` | `{"product_ids": [..], "question": "..."}` | three-layer answer, facts, evidence, verdict, checks |
| `POST /api/manager` | `{"question": "..."}` | routing, exact analysis results, report, number check |
| `POST /api/chat` | `{"message": "...", "product_ids": []}` | routes a free message to the right tool |
| `POST /api/predict` | `{"text": "..."}` | recommendation label and probabilities |
| `GET /api/products?q=` | | title search |
| `POST /api/llm/test` | `{"base_url": "...", "api_key": "...", "model": "..."}` | models offered by the endpoint and a test reply |

Every tool response also reports latency, model calls, tokens, estimated cost and how many
numbers and citations passed the checks. Interactive docs: http://127.0.0.1:8000/docs.

## How it works

<img src="assets/architecture.svg" width="100%">

### Data

The raw files are messy and each decision is backed by a number from the data
([docs/DATA.md](docs/DATA.md)): duplicate product rows (1.28M rows, 948k ids), a rating of
0 that means "not rated" (529k reviews, 80% of them recommend the product), list-shaped
pros and cons stored as text, "none" written as a con, Arabic letters in Persian text.
Two facts shape everything downstream: **reviews per product are capped at about 200**
(so review count is not popularity), and the data has **no electronics, kitchen, sales or
stock information**, so such questions are refused rather than answered from unrelated
products.

### 1 · Discover

| Step | How | Why |
|---|---|---|
| Understand | rules for prices ("زیر ۳۰۰ هزار تومن"), budget words, brands, counts; one short LLM call for the product phrase and the use case | numbers from rules are exact; the LLM handles meaning |
| Retrieve | Yalda vectors (768-d, INT8) over 147,711 reviewed products, searched with the **product** only; the use case re-ranks inside the result (30%) | "کیف … استفاده‌ی روزمره" searched as one string returned daily-use shampoo; BM25 and a BM25 + vector fusion were measured and lost ([Evaluation](#retrieval-which-search-wins)) |
| Focus | keep the categories that carry 80% of the relevance in the top 40 | "کیف روزمره" should not return wallets and bag straps |
| Filter | price range, brand; "cheap" = at or below the median price of the matching products | a cheap bag and a cheap laptop are different numbers |
| Rank | relevance + **Wilson lower bound** of the recommendation share (+ a little popularity) | 9/10 "yes" should not beat 180/200 |
| Diversify | at most two products of the same kind (first two title words) | "a few useful travel items" should not be five near-identical bags |
| Explain | reasons computed by code + the best-matching positive review id per product | every suggestion is backed by buyers |

### 2 · Ask about a product

The question type (praise, complaints, a specific aspect, "is it worth it") decides which
reviews may answer it. Statistics of **all** the product's reviews are computed by code
(recommendation share, rating, the most praised and criticised of 18 aspects). Yalda
vectors of the product's reviews (computed once per product and cached) pick the 10 that
best answer the question, restricted to reviews with a complaint for complaint questions
and with praise for praise questions. The model must return JSON
in which every point lists the review ids that say it; ids that were not shown, or belong
to another product, are dropped, and numbers that are not in the statistics are flagged.

### 3 · Compare

Facts for each product come from all its reviews. Evidence is retrieved per product, half
from recommending and half from other reviews for a general question. **The verdict is
computed by code**: if the recommendation shares of the two best products are less than
3 points apart, or one product has fewer than 30 labelled reviews, the answer is "too close
to call" and the model may not name a winner. The answer has three labelled layers: data,
review evidence, inference.

### 4 · Manager analytics

A router (regular expressions first, the LLM only when they are unsure) picks one of five
analyses and matches the category against the real category list. The analysis runs on
every review of the category: aspect shares with the denominator stated, products with at
least 100 labelled reviews and the lowest recommendation share, brands with at least 300
reviews compared with a **Kruskal-Wallis** test (ratings are skewed and there are more than
two groups), yearly trends from years with at least 30 labelled reviews. The model writes
the report from these numbers only.

### One entry point

The router also sends a free message to the right part. Rules settle
⟪ROUTER_RULES⟫ of the test messages with ⟪ROUTER_RULES_ACC⟫ precision; with the LLM
fallback ⟪ROUTER_FULL⟫ are routed correctly, and three quarters of the messages cost no
model call.

## Evaluation

Every part runs on fixed question sets ([eval_sets/](eval_sets)) in two modes on the same
questions: a **baseline** (zero-shot: the question plus a random sample of reviews) and the
**full system**. Gold answers are computed from the data, not written by hand.

| What | How it is measured |
|---|---|
| Answer quality | LLM judge, 1–5 for relevance, usefulness and faithfulness to the facts the system had |
| Grounding | every number in an answer is matched against the computed facts (code) |
| Citations | ids must belong to reviews that were shown, of the right product (code); the judge also checks that the cited reviews really say the point (citation support) |
| Retrieval quality | the judge labels each retrieved product or review relevant or not (precision@k) |
| Task facts | right winner on clear pairs, no winner on near ties, a warning on thin data, the key finding of an analysis, refusals of questions the data cannot answer (code) |
| Latency | end-to-end time per answer, median and 95th percentile, with the free tier's rate-limit waiting removed |
| Cost | tokens per answer from the call log, priced at a typical small hosted model (USD 0.15 / 0.60 per 1M input / output tokens); the runs themselves used a free endpoint |

The judge is **Gemma 4 12B running locally** (a different model family from the
generator, so it does not reward its own style, and free of the hosted rate limit). How far
it can be trusted is measured in [Judge check](#how-far-can-the-judge-be-trusted).

⟪EVAL_TABLES⟫

## Recommendation prediction

A trained classifier labels a review `recommended`, `not_recommended` or `no_idea` from its
text alone (title, body, pros, cons; the star rating is not used). Main metric: **Macro
F1**, because the two small classes matter as much as the 79% majority.

**No leakage.** Reviews are split **by product** (80 / 10 / 10), so no product has reviews
on both sides. Short texts such as "عالی" repeat thousands of times: 914,580 training texts
that also occur in validation or test were removed from *training*, while validation and
test keep the natural data. Code asserts that no product and no exact text crosses splits.
Training is class-balanced; two class biases are tuned on validation and applied unchanged
to the **100,000-review test set** (natural mix: 79.2% / 9.7% / 11.2%), which is scored once.
Details: [docs/RECOMMENDATION.md](docs/RECOMMENDATION.md).

| Model | Macro F1 | F1 recommended | F1 not recommended | F1 no idea | Accuracy |
|---|---|---|---|---|---|
| Majority class | 0.295 | 0.884 | 0.000 | 0.000 | 0.792 |
| TF-IDF (word + char n-grams) + logistic regression, 360k reviews | 0.706 | 0.932 | 0.723 | 0.464 | 0.856 |
| **Yalda + LoRA**, 150k reviews, 1.7% of weights trained | **0.739** | **0.940** | **0.762** | **0.516** | **0.871** |
| Blend of both (weight chosen on validation) | 0.741 | 0.941 | 0.763 | 0.520 | 0.871 |

⟪ZEROSHOT⟫

* The fine-tuned model beats the strong linear baseline by **+3.3 points** of Macro F1 while
  seeing less than half of its training data. The gain is largest on the hard classes:
  `not_recommended` +3.9, `no_idea` +5.2 points.
* Tuning the class biases on validation is worth +1.8 points (0.721 → 0.739) because training
  is balanced but real traffic is 79% `recommended`.
* `no_idea` stays hard (F1 0.52). Reading the test reviews labelled `no_idea` that the model
  calls `recommended`, many are plainly positive: «راضیم», «خوب و کاربردی بود», «فیجت تخم مرغ
  خیلی عالیه». The user wrote praise and still ticked "no idea", so part of this ceiling is in
  the labels, not the model.
* Cost: LoRA training took 60 minutes on an RTX 3060 (bf16, gradient checkpointing,
  length-grouped batches); inference is about 4.5 ms per review on the GPU, against 0.001 ms
  for TF-IDF. The app uses the LoRA model and falls back to TF-IDF without a GPU.

<details>
<summary><b>Confusion matrix of Yalda + LoRA on the test set</b></summary>

| true \ predicted | recommended | not recommended | no idea |
|---|---|---|---|
| recommended (79,153) | **73,434** | 531 | 5,188 |
| not recommended (9,663) | 423 | **7,243** | 1,997 |
| no idea (11,184) | 3,220 | 1,585 | **6,379** |

</details>

## Failure analysis

⟪FAILURES⟫

## Run it

```bash
git clone https://github.com/Mahdi-Tarrah/digikala-shopping-assistant
cd digikala-shopping-assistant
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt                      # CUDA build of torch recommended
cp .env.example .env                                 # endpoint, key and models
```

1. Download `digikala-products.csv` and `digikala-comments.csv` from the fixed revision of
   the dataset (see [docs/DATA.md](docs/DATA.md)) into `data/`.
2. Build everything once:

```bash
set PYTHONPATH=src                                   # Linux/macOS: export PYTHONPATH=src
python -m dka.data_prep              # clean the CSVs            (~1.5 min)
python -m dka.catalog                # product catalogue         (~20 s)
python -m dka.search                 # product vectors           (~5 min on a GPU)
python -m dka.recommend.data         # leak-free splits
python -m dka.recommend.baseline     # TF-IDF baseline           (~2 min)
python -m dka.recommend.finetune --train-rows 150000   # Yalda + LoRA (~1 h on an RTX 3060)
```

3. Use it: `python -m dka.server` and open http://127.0.0.1:8000, or from Python:

```python
from dka import discover, qa, compare, manager
discover.recommend("ضد آفتاب برای پوست چرب زیر ۳۰۰ هزار تومن")
qa.answer(1644810, "ایرادهای پرتکرار این محصول چیست؟")
compare.compare([1644810, 1645222], "کدام برای پوست چرب بهتر است؟")
manager.ask("پرتکرارترین شکایت کاربران در دسته‌ی مراقبت پوست چیست؟")
```

4. Evaluate (resumable; results in `results/`):

```bash
python -m dka.eval.sets                                       # fixed question sets
python -m dka.eval.run router manager compare qa retrieval discover search
python -m dka.eval.judge_check && python scripts/bench.py && python -m dka.eval.report
pytest
```

Any OpenAI-compatible endpoint works for the generator (hosted, Ollama, vLLM). With a
local Ollama server and `LLM_RPM=0` the whole system runs offline.

## Repository layout

```
src/dka/
  data_prep.py  text.py  aspects.py  stats.py  catalog.py      data and exact statistics
  search.py  embed.py  reviews.py                             BM25, Yalda vectors, hybrid retrieval
  discover.py  qa.py  compare.py  manager.py  router.py       the five capabilities
  llm.py  prompts.py  grounding.py                            model calls, prompts, checks
  recommend/  data.py  baseline.py  finetune.py  evaluate.py  predict.py
  eval/       sets.py  run.py  judge.py  judge_check.py  report.py
  server.py                                                    FastAPI app
web/index.html                                                 the interface
eval_sets/  results/  docs/  scripts/  tests/
```

## Data and licences

The dataset is the public Digikala products and comments dataset on Hugging Face
(`RadeAI/Digikala_comments_products`, fixed revision
`89c3133b169c8d3793db8834f56f32fee33d9db0`); it is not redistributed here. The embedding
backbone is [Yalda-Embedding](https://huggingface.co/Yaldat/Yalda-Embedding). Code is MIT
licensed.
