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

<table>
<tr>
<td width="25%" align="center"><h3>100%</h3><sub><b>key finding right</b><br>manager analytics, 25 questions<br>(zero-shot baseline: 60%)</sub></td>
<td width="25%" align="center"><h3>64% → 99%</h3><sub><b>numbers found in the data</b><br>manager reports<br>baseline → full system</sub></td>
<td width="25%" align="center"><h3>96%</h3><sub><b>citations really supported</b><br>review QA, judged point by point<br>(100% valid ids by code)</sub></td>
<td width="25%" align="center"><h3>0.739</h3><sub><b>Macro F1</b>, recommendation<br>100k test reviews, Yalda + LoRA<br>(TF-IDF 0.706, majority 0.295)</sub></td>
</tr>
</table>

| Capability | Baseline (zero-shot) | Full system |
|---|---|---|
| **Discover** | 54% relevant in top 5, 70% meet the constraints | **85%** relevant, **100%** meet price / brand / budget, higher buyer satisfaction (Wilson 0.66 → 0.80) |
| **Ask about a product** | no citations; top aspect named 81% | **100%** valid citations, **96%** supported by the cited reviews, top aspect named **100%**, judged faithfulness on par (4.25 vs 4.12) |
| **Compare** | right winner on clear pairs 20%, warns on thin data 40% | right winner **100%**, never overclaims on ties, warns on thin data **100%**, faithfulness 3.85 → **4.90** / 5 |
| **Manager analytics** | 60% key finding, 64% of numbers real, 14 s | **100%** key finding, **99%** numbers real, right analysis and category 100%, **6 s** |
| **Recommendation** | majority class 0.295 Macro F1 | **0.739** (Yalda + LoRA), TF-IDF 0.706 |
| **Held-out questions** (run once, after the design was frozen) | | same picture; discovery **76–80%** relevant and **88–100%** within constraints on three sets of new requests ([details](#held-out-check-questions-no-design-choice-was-made-on)) |

All numbers come from fixed question sets with gold answers computed from the data;
generator Gemma 4 12B, judge Qwen 3.6 35B-A3B (another model family), both run locally. A human rater
scored 40 shuffled answers and confirmed the ranking (usefulness 2.70 → 4.05, faithfulness
2.30 → 3.60 out of 5).

## The app

`python -m dka.server` starts a FastAPI backend and a one-page right-to-left interface.
Each answer shows its latency, token use, how many of its numbers matched the data and
how many of its citations are valid. The recordings below are the real app on the real
data, with Gemma 4 12B served locally by Ollama as the language model.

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
| Understand | rules for prices ("زیر ۳۰۰ هزار تومن"), budget words, brands, counts; one short LLM call for the product phrase, the use case and **the category**, chosen from the 15 categories whose product vectors are closest to the request | numbers from rules are exact; the LLM handles meaning; store titles do not always use the shopper's words (shavers are listed as "ماشین اصلاح صورت") |
| Retrieve | Yalda vectors (768-d, INT8) over 147,711 reviewed products, searched with the **product** only; the use case re-ranks inside the result (30%) | "کیف … استفاده‌ی روزمره" searched as one string returned daily-use shampoo; BM25 and a BM25 + vector fusion were measured and lost ([Evaluation](#retrieval-which-search-wins)) |
| Accessories | drop spare parts and accessories (یدک، تیغ، توری، پارچه، کاور، …) unless the request names them; titles that contain every word of the product get a bonus | "ریش تراش" returned replacement blades, "مانتو" returned mantou fabric |
| Focus | search inside the chosen category first, then keep the categories that carry 80% of the relevance in the top 40 | "کیف روزمره" should not return wallets and bag straps |
| Filter | price range, brand; "cheap" = at or below the median price of the matching products **and** of the category | a cheap bag and a cheap laptop are different numbers |
| Rank | relevance + **Wilson lower bound** of the recommendation share (+ a little popularity) | 9/10 "yes" should not beat 180/200 |
| Diversify | at most two products of the same kind (first two title words) | "a few useful travel items" should not be five near-identical bags |
| Explain | reasons computed by code + the best-matching positive review id per product; a note when no product matches the request exactly (e.g. a brand that does not make that item) | every suggestion is backed by buyers, and the user is told when the closest option is not an exact match |

### 2 · Ask about a product

The question type (praise, complaints, a specific aspect, "is it worth it") decides which
reviews may answer it. Statistics of **all** the product's reviews are computed by code
(recommendation share, rating, the most praised and criticised of 18 aspects). Yalda
vectors of the product's reviews (computed once per product and cached) pick the 10 that
best answer the question, restricted to reviews with a complaint for complaint questions
and with praise for praise questions. The model must return JSON
in which every point lists the review ids that say it; ids that were not shown, or belong
to another product, are dropped; a point that shares no content word with any review it cites
is dropped too (the citation cannot be its source); numbers that are not in the statistics
are flagged.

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

The router also sends a free message to the right part. Rules settle 75% of the test
messages with 100% precision and no model call; with the LLM fallback all 40 are routed
correctly.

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

**Models.** Everything was evaluated on one RTX 3060 with Ollama: **Gemma 4 12B** generates
(and parses requests and routes), **Qwen 3.6 35B-A3B** judges. Different families, so the
judge does not reward its own style; the judge runs after generation so the two never compete
for GPU memory (`--defer-judge`, `--judge-pending`). The free hosted endpoint first planned
for the runs allows about 8 requests a minute and in practice returned one answer a minute
with frequent 429 / 504 errors, which made ~600 evaluated answers impractical; the code is
endpoint-agnostic and the hosted model works in the app. Latency is measured with one request
at a time.

### Discover (30 requests)

| Metric | Baseline | Full system |
|---|---|---|
| Relevant products in top 5 (judge) | 54% | **85%** |
| Returned products meeting price / brand / budget | 70% | **100%** |
| Mean recommendation share of results | 90.88 | **91.56** |
| Mean Wilson satisfaction of results | 0.66 | **0.79** |
| Latency p50 | 0.0 s | **1.6 s** |
| Latency p95 | 0.0 s | **10.6 s** |
| Tokens in / answer | 0 | **516** |
| Tokens out / answer | 0 | **80** |
| Cost per 1,000 answers | $0.00 | **$0.12** |

### Ask about a product (32 questions, 8 products × 4 question types)

| Metric | Baseline | Full system |
|---|---|---|
| Valid citations (code) | – | **100%** |
| Cited reviews really support the point (judge) | – | **96%** |
| Numbers found in the data (code) | 100% | **100%** |
| Top aspect from the data mentioned | 81% | **100%** |
| Judge: relevance (1–5) | 5.00 | **5.00** |
| Judge: usefulness (1–5) | 4.19 | **4.00** |
| Judge: faithfulness (1–5) | 4.25 | **4.12** |
| Latency p50 | 5.7 s | **8.0 s** |
| Latency p95 | 9.4 s | **10.0 s** |
| Tokens in / answer | 431 | **1,718** |
| Tokens out / answer | 296 | **432** |
| Cost per 1,000 answers | $0.24 | **$0.52** |

### Compare (20 pairs: clear winner, near tie, one aspect, almost no reviews)

| Metric | Baseline | Full system |
|---|---|---|
| Right winner on clear pairs | 20% | **100%** |
| No confident winner on near ties | 100% | **100%** |
| Warns when one product has almost no reviews | 40% | **100%** |
| Valid citations (code) | – | **100%** |
| Numbers found in the data (code) | 90% | **100%** |
| Judge: relevance (1–5) | 4.95 | **5.00** |
| Judge: usefulness (1–5) | 4.25 | **4.25** |
| Judge: faithfulness (1–5) | 3.85 | **4.90** |
| Latency p50 | 16.0 s | **11.0 s** |
| Latency p95 | 29.2 s | **25.1 s** |
| Tokens in / answer | 754 | **2,490** |
| Tokens out / answer | 822 | **591** |
| Cost per 1,000 answers | $0.61 | **$0.73** |

### Manager analytics (25 questions + 3 the data cannot answer)

| Metric | Baseline | Full system |
|---|---|---|
| Right analysis chosen | – | **100%** |
| Right category | – | **100%** |
| Refuses questions the data cannot answer | – | **100%** |
| Key finding from the data stated | 60% | **100%** |
| Numbers found in the data (code) | 64% | **99%** |
| Judge: relevance (1–5) | 3.16 | **4.96** |
| Judge: usefulness (1–5) | 2.48 | **4.32** |
| Judge: faithfulness (1–5) | 1.36 | **4.16** |
| Latency p50 | 14.4 s | **6.3 s** |
| Latency p95 | 18.6 s | **8.5 s** |
| Tokens in / answer | 2,603 | **1,166** |
| Tokens out / answer | 610 | **285** |
| Cost per 1,000 answers | $0.76 | **$0.35** |

**Reading the tables.** The full system wins where the task has a checkable answer: the
right winner, no winner on a tie, a warning on thin data, the real key finding, real numbers.
On open answers the judge sees the two as about equally relevant and useful (QA usefulness
4.19 vs 4.00), which says as much about the judge as about the answers (a human rater put the full
system clearly ahead: usefulness 2.70 → 4.05, [Judge check](#how-far-can-the-judge-be-trusted)): a fluent baseline
answer built from 20 random reviews reads well, and the judge cannot check that its "most
frequent complaint" is not the most frequent one (it named the true top aspect 81% of the
time, the full system 100%). Grounded answers cost more input tokens (statistics and evidence
are sent along), yet manager answers are **faster and cheaper** because a table of numbers
replaces 150 raw reviews.

Judge scores move between runs of the same system (QA faithfulness was 4.31 in one run and
4.12 in the next, with the same generator settings); differences under ~0.2 on these set sizes
are noise. The code-checked metrics (citations, numbers, winners, key findings) are stable.
The discovery p95 comes from two slow requests (11 s and 27 s; the run starts by loading the
model); the other 28 took at most 4.1 s.

### Held-out check: questions no design choice was made on

The sets above were also used while building the system (vector search won on them, the
discovery and QA fixes were checked on them), so their scores are somewhat optimistic. After
everything was frozen, a second set was built with other product types, categories, products
and seed ([eval_sets/heldout/](eval_sets/heldout)) and run **once**, with no change afterwards
(`EVAL_SPLIT=heldout`, results in [results/eval_heldout/](results/eval_heldout)).

| Metric | Main sets, full | **Held-out, full** | Held-out, baseline |
|---|---|---|---|
| Discover: relevant in top 5 | 85% | **76%** | 54% |
| Discover: products meeting price / brand / budget | 100% | **88%** | 58% |
| QA: valid citations / supported by the cited reviews | 100% / 96% | **100% / 98%** | – |
| QA: top aspect named · numbers in the data | 100% · 100% | **100% · 100%** | 81% · 58% |
| QA: judged faithfulness (1–5) | 4.12 | **4.19** | 3.75 |
| Compare: right winner · no overclaim on ties · warns on thin data | 100% · 100% · 100% | **100% · 100% · 100%** | 40% · 60% · 20% |
| Compare: judged faithfulness (1–5) | 4.90 | **4.60** | 3.60 |
| Manager: right analysis and category · key finding | 100% · 100% | **100% · 100%** | – · 64% |
| Manager: judged faithfulness (1–5) | 4.16 | **3.96** | 1.60 |

Everything that is enforced by code (citations, numbers, verdicts, routing, refusals) holds on
new questions. **Discovery is where the main scores were optimistic**: 9 points lower on
relevance and 12 on constraints. Its held-out failures were then fixed:

| Held-out failure | Fix |
|---|---|
| «مداد رنگی» also returned pencil leads (نوک مداد) | "نوک / مغزی" added to the accessory words |
| «زیرانداز پیک نیک» returned hospital underpads | categories offered to the parser now include those of the best-matching products, and the parser is told the category must fit the use (picnic → camping); there is no picnic mat in the data, so it now says "no exact match" and shows picnic bags |
| «کفش ورزشی زنانه ارزون», «کیسه خواب ارزون»: one result, or none that passed | "cheap" relaxes one step at a time (both medians → category median → matched-products median) and says so |
| A manager answer was scored as missing the lowest-ranked perfumes | a checker error: the answer named them in short form («ژاک بوگارت Silver Scent»); products now count as named when two distinctive title words appear. Stored answers were rescored (manager key finding: 96% → 100%; baselines 56% → 60% and 64%) |

Because those fixes were made on the held-out set, they were measured on a **second fresh set**
of 30 discovery requests (other product types again, [eval_sets/heldout2/](eval_sets/heldout2)),
run once:

| Discovery | Main set | Held-out 1 (before fixes) | **Fresh set 2 (after fixes)** |
|---|---|---|---|
| Relevant in top 5, full system | 85% | 76% | **80%** |
| Meeting price / brand / budget, full system | 100% | 88% | **100%** |
| Relevant in top 5, baseline | 54% | 54% | 45% |

Its failures were fixed too, and measured on a **third fresh set** (30 more requests,
[eval_sets/heldout3/](eval_sets/heldout3), run once):

| Fresh-set-2 failure | Fix |
|---|---|
| «ماژیک وایت برد» also returned ink refills and cartridges | جوهر، کارتریج، شارژ added to the accessory words |
| «صندل زنانه» returned a sandalwood perfume | "صندل" is also a perfume brand and was read as one; a brand word now counts only with "برند / مارک" in the request or when the LLM also reads it as a brand (the same rule stops «کادو برای **مادر**» from filtering by the brand "مادر") |
| «صندل زنانه بند دار» would be dropped as an accessory ("بند" = strap) | accessory words are now checked only in the first two words of a title, where accessories are named ("تیغ و توری …", "جوهر ماژیک …") |
| «کادو برای مادر که اهل آشپزیه» returned toy kitchens silently | requests for product families the data does not have (kitchen, appliances, electronics) now get an explicit notice |
| «مسواک اورال بی» did not match the brand «اورال-بی» | hyphens and spaces are equivalent when matching brands |

| Discovery, full system | Main set | Held-out 1 | Fresh set 2 | **Fresh set 3** |
|---|---|---|---|---|
| Relevant in top 5 | 85% | 76% | 80% | **76%** |
| Meeting price / brand / budget | 100% | 88% | 100% | **100%** |
| Mean Wilson satisfaction of results | 0.80 | 0.78 | – | **0.86** |
| Baseline, relevant in top 5 | 54% | 54% | 45% | 45% |

On new requests the system lands at **76–80% relevant and 88–100% within the constraints**,
against 45–54% relevant for keyword search; every fresh set also brings a few new long-tail
cases. On set 3: «کتاب رمان عاشقانه» returns classic novels rather than romance; «چادر
مسافرتی» (tent) returns travel bags and a tent *bag*, because the data has almost no tents and
the system does not detect that; «هدفون بی سیم» returns instrument strings, with the
"no electronics in this data" notice shown; «عطر مردانه خنک زیر ۳۰۰ هزار تومن» finds a single
product. Chasing each new set would only move the optimism to the next one, so these are
documented, not tuned.

### Retrieval: which search wins

The judge labelled every retrieved item relevant or not.

| Retriever | Products, relevant in top 5 (30 requests) | Reviews, relevant in top 8 (32 questions) |
|---|---|---|
| BM25 (words) | 57% | 77% |
| BM25 + Yalda, Reciprocal Rank Fusion | 65% | 79% |
| **Yalda vectors** | **79%** | **83%** |

The plan was hybrid search. The measurement said otherwise: Persian product titles share many
generic words ("مدل", "کد", "مناسب"), so BM25 drags in wrong products and equal-weight fusion
inherits part of that noise. Vectors became the default for both product and review search;
BM25 remains the fallback when vectors are not built. (The choice was made on these same
sets, so the winning margin is slightly optimistic.)

### Router

On 40 messages written in varied styles (10 per task), rules settle **78%** with **100%**
precision and no model call; with the LLM fallback **40 / 40** are routed correctly. The one
earlier miss, «برندهای عطر مردانه رو از نظر رضایت مقایسه کن» (compare the brands of men's
perfume, a category-level question sent to product comparison), is now settled by a rule:
"compare" + "brands of a category" means manager analytics.

### How far can the judge be trusted?

The judge was checked against a person, against code and against a second model.

* **Against a human rater.** 40 answers (20 baseline, 20 full; QA, comparison and manager;
  shuffled, system hidden) were rated by a person on usefulness and faithfulness (1–5), with
  the statistics computed from the data next to each answer
  ([results/human/](results/human/)).

  | | Usefulness | Faithfulness |
  |---|---|---|
  | Human mean, baseline → full | 2.70 → **4.05** | 2.30 → **3.60** |
  | Spearman, human vs judge | 0.52 | 0.55 |
  | Within one point of the judge | 90% | 73% |

  The human confirms the judge's ranking of the systems, and sees a **larger** gap than the
  judge does: on QA the judge scored baseline and full about equal, the human did not. The
  judge is more lenient: in 11 of 40 answers it gave faithfulness 5 where the human gave 2–3,
  mostly for details (a product's material, a smell comparison) that the statistics do not
  confirm. The rater saw the computed statistics, not the retrieved reviews, so review-level
  details counted as unverified; that makes the human scores strict, and equally strict for
  both systems.
* **Against code.** 7 answers contain a number the code could not find in the data; the judge
  gave them a mean faithfulness of **2.86**, against **4.34** for the 70 answers whose numbers
  all match. It does see wrong numbers, though not all of them, which is why numbers and
  citations are scored by code and the judge only adds what code cannot check.
* **Against a judge from the generator's family.** Gemma 4 12B (the generator) re-scored 36
  random answers. It gave **every answer the maximum**, baseline and full alike, so its scores
  carry no ranking information (rank correlation undefined; 94% within one point of Qwen only
  because Qwen's scores are high too). That is the self-preference and leniency problem the
  separate-family judge exists to avoid.
* **Known blind spots** (see failures): before it received the computed verdict and prices in
  toman, the judge penalised correct answers for a "wrong currency conversion"; it rewards
  fluent answers and cannot tell whether "the most frequent complaint" is really the most
  frequent one.

### Latency in different scenarios

| Scenario | Result |
|---|---|
| Six mixed questions, first time → asked again (SQLite answer cache) | median **8.4 s → 0.01 s**, 10,550 → 0 tokens |
| First question about a product (embed ~200 reviews on the GPU) → next question | **1.02 s → 0.02 s** of retrieval |
| Product search over 147,711 products | BM25 0.5 ms · vectors + BM25 29 ms |
| Recommendation prediction | TF-IDF 0.001 ms · Yalda + LoRA 4.5 ms · LLM zero-shot 280 ms per review |
| Manager answer, baseline → full | **14.4 s → 6.3 s** (a table of numbers replaces 150 raw reviews) |

Most of an answer's time is the language model writing; retrieval and statistics take
milliseconds to about a second, so a faster or cached model is where latency is won.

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

**Does a trained model beat simply asking an LLM?** On the first 1,000 test reviews (same
natural mix), Gemma 4 12B asked zero-shot for the label reaches **Macro F1 0.608** (F1 for
`no_idea` only 0.24), against **0.749** for Yalda + LoRA and 0.721 for TF-IDF on the same
reviews. It is also ~60× slower (0.28 s per review on the same GPU vs ~4.5 ms) and costs about
124 input tokens per review. Its weak spot is the same as everyone's, `no_idea`, but much
worse: what users mean by "no idea" is learned from labels, not from general language.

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

Real failures from the runs, what caused them and what was done.

**Fixed during development (found by the evaluation)**

| Failure | Cause | Fix |
|---|---|---|
| The brief's own example «یک کیف برای استفاده‌ی روزمره…» returned daily-use **shampoo** and everyday **shoes** | product and use case were searched as one string, so "روزمره / استفاده" outweighed "کیف"; the parser also returned just "کیف" | search with the product only, let the use case re-rank (30%), ask the parser for the specific common product ("کیف دوشی"); in the final run: five shoulder bags at or below the median price, 83–100% recommended |
| "a few travel items" returned five near-identical travel bags | ranking had no notion of variety | at most two products of the same kind |
| «نظر کاربران درباره‌شون» matched the brand **شون** | brand names that are also common words | short brand names need the word "برند" or the LLM's agreement |
| Comparison winner declared on a 2-point gap; a 20-point gap called "under 3 points" | the model compared percentages itself | the gap and the close-call flag are computed by code and passed in; the model may not overrule them |
| Citation support scored 0% for every answer | an evaluation bug: review ids became strings when the judge's inputs were stored as JSON, so the judge saw no review text | ids converted back; a sanity check on implausible metrics caught it before reporting |
| Hybrid search planned as the default | measured: BM25 noise from generic title words | vectors by default ([Retrieval](#retrieval-which-search-wins)) |
| "ریش تراش" returned replacement blades, then pencil sharpeners ("تراش"); "مسواک" returned refill heads; "مانتو ارزون" returned mantou *fabric* | accessories sit next to the product in embedding space, and stores title shavers "ماشین اصلاح صورت", not "ریش تراش" | accessory words are dropped unless requested; the parser picks the category from the 15 whose product-vector centroids are closest to the request, and search runs inside it; exact product words get a bonus. Relevant in top 5: 78% → **85%** |
| "Cheap" mantou above the category's median price | "cheap" meant only "below the median of the matched products" | cheap = below both medians (matched products and category). Constraint pass: 95% → **100%** |
| A brand request («شامپو … برند گلیس») returned other brands | the category step removed the brand's products | brand matches are taken from the wider candidate set |
| The earring's top complaint (comfort) was missed because the ten retrieved reviews talked about quality | the model followed the reviews, not the statistics | the top computed aspect is passed explicitly and the summary must start with it. Top aspect named: 94% → **100%** |
| QA answers repeated themselves and stated one buyer's remark as a product fact (judge faithfulness 3.6) | prompt did not ask for attribution | points must say "one buyer / several buyers", the summary must not repeat the points. Faithfulness 3.6 → **4.1–4.3** over two runs (baseline 4.25) |
| "بالای ۸۲ درصد" for 82.6% was flagged as an invented number | the check accepted only rounding to the nearest integer | whole numbers within one point of a computed value pass (82.6% → "82" or "83"); stored answers were rescored, comparisons re-run |
| «برندهای عطر مردانه رو … مقایسه کن» routed to product comparison | the message matched both rules | "compare" + "brands of a category" → manager analytics. Router: 39 → **40 / 40** |

**Still open**

* **The catalogue does not always have what is asked.** The data has no Gliss anti-dandruff
  shampoo at all, so «شامپو ضد شوره برند گلیس» returns Gliss shampoos that are not
  anti-dandruff (honouring the brand, judged not relevant). The system should say "no exact
  match, closest options" instead of silently relaxing the product.
* **Synthesis beyond the evidence.** 5 of 120 QA points (4%) were judged unsupported by
  their cited reviews. The new word-overlap check removes points that share nothing with
  their reviews, but not a point that uses the review's words to say more than it does.
* **Round-number summaries are flagged as unsupported.** "most brands are above 90%" is
  true-ish but 90 is not a computed number, so the check flags it and the app shows a warning.
  Strict on purpose; it costs a few false alarms.
* **Judge limits seen in the data.** Before the computed verdict and toman prices were passed to
  the judge, it penalised correct answers for a "wrong rial → toman conversion" and an
  "invented close_call". The judge is useful for ranking systems, not as ground truth; every
  claim that can be checked by code is checked by code.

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
python -m dka.eval.human sheet     # blind sheet of 40 answers for a human rater
python -m dka.eval.human score     # agreement with the judge, once the sheet is filled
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
