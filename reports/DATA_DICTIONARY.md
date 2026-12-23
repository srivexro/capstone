# Data dictionary

The product catalog is real: a sample of the Amazon Products Dataset 2023 (US) by asaniczka on Kaggle, under the
ODC-By licence (`data/raw/README.md` says where to download it). Search logs, click logs and stock status are
simulated from that catalog. No real customer or transaction data is used anywhere in the project.

Rebuild everything in this order (fixed random seeds, so the output is the same on every computer):

```
python data/prepare_catalog.py
python data/generate_search_logs.py
python app/train_intent.py
python -m evaluation.build_test_set
python -m evaluation.tune_threshold
python -m evaluation.run_evaluation
python -m evaluation.log_insights
```

---

## Catalog

### products.csv (16,000 rows, real with derived fields)

Written by `data/prepare_catalog.py`: 16 everyday categories, cleaned, 1,000 random products per category.

| Field | Type | Source | Description |
|---|---|---|---|
| product_id | string | project | Project identifier, `P00001` to `P16000` |
| asin | string | Amazon | Amazon product identifier |
| title | string | Amazon | Product title as listed; the main text the search works on |
| description | string | derived | One or two sentences written from the product's attributes (type, colour, category, price, rating), because the dataset has no description |
| category | string | Amazon | One of 16 categories; Amazon's "Cell Phones & Accessories" is shown as "Phone Accessories" because it holds no phones |
| department | string | project | Group of categories, e.g. "Fashion", "Electronics & Watches" |
| brand | string | derived | Brand read from the first words of the title, using `brand_vocabulary.csv`; "Unbranded" when none is found (82% of products) |
| product_type | string | derived | What the product is ("backpack", "watch", "shoe"), from the title and category; 423 types |
| color | string | derived | Colour named in the title; "Unknown" when none (73% of products) |
| gender | string | derived | "men", "women", "unisex" or "any", from the category and title |
| price | float | Amazon | Price in US dollars ($0.49 to $1,180.59; median $29.98) |
| list_price | float | Amazon | Price before discount |
| discount_pct | float | derived | (list_price − price) / list_price × 100 |
| stars | float | Amazon | Average rating, 1 to 5; 0 means not rated |
| reviews | int | Amazon | Number of reviews |
| bought_last_month | int | Amazon | Units bought in the month before the scrape; the real popularity signal |
| is_best_seller | bool | Amazon | Amazon best-seller badge (1.3% of products) |
| popularity | float | derived | 0 to 1: 50% units bought last month, 30% reviews (both as percentiles within the category), 20% star rating |
| in_stock | int (0/1) | simulated | 1 for 92% of products at random; the dataset has no stock data |
| product_url | string | Amazon | `https://www.amazon.com/dp/<asin>` |
| image_url | string | Amazon | Product image on Amazon's image server |

### catalog_cleaning_log.csv

One row per cleaning step, with rows before and after, rows removed and the reason. From 1,426,337 listings to
16,000 products (notebook Phase 3.1).

### brand_vocabulary.csv (1,374 brands)

| Field | Description |
|---|---|
| brand | Brand name as it appears in titles |
| titles_starting_with_it | Number of cleaned catalog titles that start with this word (empty for the hand-checked list) |
| first_word_share | Of the titles containing the word, the share that start with it; a word that usually opens a title is probably a brand |
| source | "learned from titles" (1,335) or "hand-checked list" (39 multi-word brands such as Under Armour) |

---

## Simulated behaviour

### search_logs.csv (50,000 rows, simulated)

Written by `data/generate_search_logs.py`. 90 days (1 June to 29 August 2023), 26,161 shopping visits.

| Field | Type | Description |
|---|---|---|
| search_id | string | Unique search, `SR0000001` |
| session_id | string | Shopping visit; one visit can hold several searches |
| query | string | Query as the shopper typed it (4,649 different queries) |
| timestamp | datetime | Time of the search; evening peaks and busier weekends |
| result_count | int | Number of products the old keyword search really returned for this query |
| clicked | int (0/1) | The shopper clicked at least one product |
| purchased | int (0/1) | The search ended in a purchase |

### click_logs.csv (48,645 rows, simulated)

One row per clicked product. Shoppers look at results with probability 0.82^(position − 1) and click and buy
more often when a product is relevant (graded by `evaluation/oracle.py`), popular and in stock.

| Field | Type | Description |
|---|---|---|
| click_id | string | Unique click, `C0000001` |
| search_id | string | The search it came from (key to search_logs) |
| product_id | string | The product clicked (key to products) |
| position | int | Position of the product on the results page, from 1 |
| clicked | int (0/1) | Always 1; only clicks are logged |
| add_to_cart | int (0/1) | Added to the cart |
| purchased | int (0/1) | Bought (5,083 purchases in 4,798 searches) |

### simulation_truth/query_specs.csv (6,374 rows, simulated)

What each simulated shopper actually wanted. Used only for evaluation and the log insights; the search engine
never reads it.

| Field | Description |
|---|---|
| query | Query as typed |
| clean_query | The clean query it was made from (the same as `query` unless a typo, missing space or synonym was added) |
| family | Kind of query, e.g. `typo`, `glued`, `synonym`, `out_of_catalog`, `service` |
| base_family | Kind of the clean query before it was changed |
| intent | The intent label (see below) |
| spec | JSON description of the need, e.g. `{"type": "sandal", "gender": "women", "price_max": 40}` |

---

## Training and test data for the parts of the search

### query_intent_labels.csv (6,374 rows)

| Field | Description |
|---|---|
| query | Query text |
| intent | `product_search` (2,920), `attribute_search` (1,876, a product with colour or gender), `price_filter` (1,209), `brand_search` (327) or `non_product_service_query` (42, help questions) |

### synonym_dictionary.csv (54 rows)

| Field | Description |
|---|---|
| term | Everyday word a shopper uses ("rucksack", "trainers") |
| canonical_synonym | Word the catalog uses ("backpack", "sneaker") |

### typo_test_set.csv (410 rows)

| Field | Description |
|---|---|
| misspelled | Misspelled word |
| correct | The word it should be corrected to |

### eval_queries.csv (651 rows)

The labelled evaluation set, written by `evaluation/build_test_set.py`.

| Field | Description |
|---|---|
| query_id | `Q0000` to `Q0650` |
| query | Query as a shopper would type it |
| family | One of 17 kinds: `type`, `phrase`, `category`, `gender_type`, `color_type`, `brand`, `brand_type`, `price`, `combo`, `typo`, `glued`, `synonym`, `synonym_heldout`, `out_of_catalog`, `ooc_heldout`, `service`, `service_heldout`. The three `_heldout` kinds appear in no log or word list. |
| expected | `results` (a product query), `zero` (a product the shop doesn't sell: the right answer is an honest empty page) or `redirect` (a help question) |
| spec | JSON description of the need, graded by `evaluation/oracle.py` |
| searches_in_log | How often the query was searched in the log (0 for held-out queries) |
| split | `dev` (used only to tune the relevance gate) or `test` (all reported results); 50/50 within each kind |

Relevance grades from the automatic judge: **2** exactly right (the right kind of product and every stated
condition holds), **1** partly right (right kind of product but a condition fails, or a close substitute),
**0** wrong.

### label_check/judgements.csv (540 rows) and label_check/empty_pages.csv (33 rows)

The second judge (Section 12.5 of the final report). Labels were made by an AI (Claude) without seeing the
automatic judge's grades.

| Field | Description |
|---|---|
| label_set, query_focus | Set 1 (popular queries and filters), 2 (typos and wording) or 3 (unsold, help and long tail) |
| query_id, query, rank | The test query and the product's position in the new search's top 5 |
| product_id, title, brand, color, gender, price, category | What the judge saw about the product |
| ai_label | 0 not relevant, 1 partly, 2 relevant |
| system_answer, ai_says_empty_is_right | For empty pages: what the search answered, and whether showing nothing was right |

---

## Outputs (`outputs/`)

| File | Written by | Content |
|---|---|---|
| `log_kpis.csv`, `search_funnel.csv` | `evaluation/log_insights.py` | Old search's KPIs and funnel, straight from the log |
| `zero_result_recovery_log.csv` | `evaluation/log_insights.py` | Every query that returned nothing in the log: why it failed and what the new search does with it |
| `intent_metrics.csv`, `intent_confusion.csv`, `intent_train.txt`, `intent_test.txt` | `app/train_intent.py` | Intent model results per class and its training and test files |
| `threshold_tuning_dev.csv/.png` | `evaluation/tune_threshold.py` | Relevance-gate settings tried on the dev half, with the chosen one marked |
| `eval_summary.csv` | `evaluation/run_evaluation.py` | Every system variant on the test half: precision, recall, MRR, nDCG, empty pages, help routing, latency |
| `evaluation_per_query.csv` | `evaluation/run_evaluation.py` | The same, one row per system and query |
| `eval_by_family.csv`, `eval_significance.csv` | `evaluation/run_evaluation.py` | Results by kind of query; paired bootstrap tests |
| `component_evaluation.csv` | `evaluation/run_evaluation.py` | Each part's own measure, mapped to the business measure it moves |
| `business_kpi_simulation.csv` | `evaluation/run_evaluation.py` | Click-through, bounce and conversion for both searches from the calibrated click model |
| `roi_assumptions.csv`, `roi_scenarios.csv`, `roi_sensitivity.csv`, `roi_scenarios_alternative_realisation.csv` | `evaluation/run_evaluation.py` | ROI inputs, the three scenarios, one-at-a-time sensitivity, and the 25/50/50% alternative |
| `label_check_agreement.csv`, `label_check_confusion.csv` | `evaluation/label_check.py` | Agreement between the AI labels and the automatic judge |
| `monitoring_snapshot.csv` | `evaluation/replay_traffic.py` | 600 logged searches sent to the running Docker stack: outcomes and latency |
| `*.png` | the scripts above | Charts used in the reports |
