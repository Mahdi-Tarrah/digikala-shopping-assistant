# Data: quality checks and cleaning decisions

Source: the public Digikala products and comments dataset, fixed revision
`89c3133b169c8d3793db8834f56f32fee33d9db0` on Hugging Face
(`RadeAI/Digikala_comments_products`): `digikala-products.csv` (1,283,496 rows)
and `digikala-comments.csv` (6,156,289 rows).

`python -m dka.data_prep` cleans both files once (about 90 seconds) and writes
`clean/products.parquet` and `clean/comments.parquet`. Every rule below is
backed by a number from the raw data.

| Issue | What the data shows | Decision |
|---|---|---|
| Duplicate product ids | 1,283,496 rows but 948,352 unique ids; most duplicates are identical, 8,254 differ only in price or seller | keep the row with the most ratings (`Rate_cnt`), the most recent snapshot |
| Duplicate review ids | 3,229 duplicates | keep the first |
| Review rating 0 | about 529k reviews have rating 0, and 80% of them say "recommended": 0 means "not rated"; one review has rating 2,500 | 0 and values above 5 become missing, so they never enter an average |
| Fractional ratings (4.25, 3.8, …) | about 194k reviews, mostly 2019–2021, consistent with the recommendation label | kept (most likely the mean of several sub-scores on the old site) |
| Product rating | 0–100 scale; 0 when `Rate_cnt` is 0 | missing when there are no ratings; the system computes satisfaction from the reviews instead |
| Pros and cons | stored as the text of a Python list | parsed with `ast.literal_eval` (0 errors on a 50k sample) |
| Empty "cons" | the most frequent cons are "none", "nothing", "didn't see any" | removed; 297k reviews keep a real con, 667k a real pro |
| Persian text | Arabic ی/ک (~1%), invisible direction marks, mixed digits | unified; for counting, the zero-width non-joiner counts as a space |
| Dates | Jalali text such as "23 Shahrivar 1402" | split into integer year and month |

After cleaning: **6,153,060 reviews** of **331,599 products** (948,352 products in
the catalogue). 5,258,955 reviews carry a recommendation label: 79.1%
recommended, 11.3% no idea, 9.6% not recommended.

## Things that change how results must be read

* **Reviews per product are capped.** The maximum is 233 and about 10,000
  products have almost exactly 200, so the dataset sampled at most ~200 reviews
  per product. The number of reviews is therefore not a popularity measure.
* **Recommendation labels are almost empty before 2018** (3% in 1395–1396), so
  trends start from the first year with at least 30 labelled reviews.
* **Categories:** clothing, books and stationery, beauty and personal care,
  toys, rural goods and travel. There are **no electronics, mobiles or kitchen
  appliances**, and no sales, stock or market-share data; questions about those
  are refused instead of answered from unrelated products.
* **Cons are rare per product** (one popular sunscreen: 202 reviews, 3 with a
  written con). Category-level analysis can count the cons column; product-level
  answers must also read the review text, which is why review retrieval exists.
* **Synonyms are counted apart** in the raw phrases ("price high", "expensive",
  "pricey"); `aspects.py` maps them to 18 fixed aspects (about 76% of phrase
  occurrences; the rest is reported as "other", never hidden).

## Subsets and why

| Use | Subset | Reason |
|---|---|---|
| Search and discovery | 147,711 products with at least 5 reviews | every suggestion is justified by buyers; below 5 reviews there is nothing to cite; the Wilson lower bound already discounts small samples |
| Recommendation model, training | 150,000 reviews, 50k per class, from the training products | balanced classes; the natural mix is 79% "recommended" |
| Recommendation model, validation / test | 40,000 / 100,000 reviews in the natural mix | the test set represents real traffic |
| Category analytics | all reviews of the category | percentages need the full population, not a retrieved sample |
