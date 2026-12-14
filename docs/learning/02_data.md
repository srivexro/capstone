# 02 Data

## The catalog: real Amazon products

**Source.** Amazon Products Dataset 2023 (US), published on Kaggle by asaniczka under the ODC-By licence (free to
use with credit). It was scraped from amazon.com in September 2023: 1,426,337 products in 248 categories.

**What each product has**

| Field | From Amazon? | Used for |
|---|---|---|
| Title | yes | the main text the search reads |
| Category | yes | filters, product type, gender ("Men's Shoes") |
| Price and list price | yes | price filters, discount |
| Star rating and number of reviews | yes | popularity |
| Units bought last month | yes | popularity: the strongest real sales signal |
| Best-seller badge | yes | analysis |
| Brand | no, read from the title | brand filter |
| Colour | no, read from the title | colour filter |
| Description | no, written from the attributes | Problem Statement 13 asks for one |
| In stock | no, simulated (92% in stock) | ranking |

## Cleaning: from 1.4 million to 16,000

| Step | Products left | Why |
|---|---|---|
| All listings | 1,426,337 | |
| Keep 16 everyday categories | 182,234 | easy to demo and to understand (bags, shoes, watches, headphones, toys...) |
| Drop price 0 | 178,248 | no price means it can't be sold |
| Drop titles under 3 words | 175,706 | too little to search on |
| Drop non-English titles | 175,669 | the project is English only |
| Drop duplicate titles | 169,511 | the same product listed several times would fill a results page |
| Drop extreme prices | 168,661 | luxury outliers and bulk lots above the 99.5th percentile of each category |
| Random 1,000 per category | 16,000 | keeps the search fast enough on a laptop (under 30 ms) |

Every random step uses a fixed seed, so anyone who reruns `python data/prepare_catalog.py` gets the same 16,000
products.

**A decision worth explaining.** Amazon's "Cell Phones & Accessories" category contains no phones, only cases,
chargers and screen protectors. We show it as "Phone Accessories", so a search for "iphone" honestly says "not
sold here" while "iphone case" finds cases.

## How brand and colour are found

The dataset has no brand field. The rule: a word that starts many titles and rarely appears elsewhere is probably a
brand. "LEGO" starts thousands of titles; "Black" appears everywhere, so it isn't a brand. Only the first words of a
title count, because "Case compatible with Apple iPhone" is not an Apple product.

| Category | Products with a brand found |
|---|---|
| Headphones & Earbuds | 45% |
| Skin Care Products | 44% |
| Phone Accessories | 38% |
| Men's Clothing | 2% |
| Women's Clothing | 0% |

Electronics titles usually start with the brand; fashion titles don't ("Men's Paonia Clog"). Overall 82% of
products have no detectable brand. Brand filters therefore help for "lego" or "jbl" and are simply not applied
where no brand is known. This is a stated limitation.

## What the catalog says about sales

| Finding | Number | Use in the project |
|---|---|---|
| Cheap, well-rated products sell most | under $10 and 4.5+ stars: about 680 units a month; over $100 and under 4 stars: about 3 | popularity in ranking |
| Discounts go with sales | over 40% off: about 520 a month; no discount: about 210 | a correlation only |
| Best sellers are rare but strong | 1.3% of products, about 11 times the sales | popularity in ranking |

Say "correlation" in the viva: a seller may discount what already sells, so the discount doesn't prove it caused
the sales.

## Why the search logs are simulated

No shop publishes its search logs: they contain customer behaviour and are commercially sensitive. So we built
them, carefully, from the real catalog (`data/generate_search_logs.py`).

```mermaid
flowchart LR
    C["Real catalog"] --> U["1 Build queries<br/>from real product types,<br/>brands, colours, prices"]
    U --> M["Add realistic problems:<br/>typos, words typed together,<br/>everyday words, unsold products,<br/>help questions"]
    M --> T["2 Traffic: a few queries<br/>very common, most rare"]
    T --> S["3 50,000 searches over 90 days<br/>evening peaks, busier weekends"]
    S --> R["4 Run each search through<br/>the OLD keyword search"]
    R --> K["5 Clicks and purchases<br/>from a click model"]
```

**The kinds of query** (planned share of the query mix)

| Kind | Share | Example |
|---|---|---|
| Product type | 15% | "running shoes" |
| Longer phrase | 11% | "wireless earbuds" |
| Type with gender | 9% | "sandals for women" |
| Typo | 9% | "headphnes" |
| Brand with type | 8% | "sony headphones" |
| Price limit | 8% | "backpack under 40" |
| Type with colour | 7% | "black backpack" |
| Everyday word | 7% | "trainers", "rucksack" |
| Product the shop doesn't sell | 6% | "gaming chair" |
| Several filters | 6% | "black boots for women" |
| Brand only | 5% | "lego" |
| Category | 4% | "toys" |
| Help question | 3% | "track my order" |
| Words typed together | 2% | "runningshoes" |

**Why the business numbers can be trusted as a starting point**

1. The queries come from real product data, so they ask for things the shop really has (or clearly doesn't).
2. The old search's result for every query is computed, not assumed. The 16.2% empty-page rate is measured.
3. Clicks depend on how relevant each result is, judged by the automatic judge from catalog facts.
4. After an empty page, some shoppers retype the query correctly (40% after a typo), as real shoppers do.

**What remains a model.** How likely a shopper is to click and buy. This is why every business figure is called a
simulated, offline estimate.

## The log in numbers

| | |
|---|---|
| Searches | 50,000 |
| Shopping visits (sessions) | 26,161 |
| Different queries | 4,649 |
| Period | 1 June to 29 August 2023 |
| Product clicks | 48,645 |
| Purchases | 5,083 (in 4,798 searches) |
| Top 1% of queries (46) | 35% of all searches |
| Queries searched only once | 1,579 |

The long tail matters: so many rare queries can't be fixed one by one, so the search must understand queries it has
never seen.

## Other data files

| File | Rows | What it is |
|---|---|---|
| `query_intent_labels.csv` | 6,374 | queries labelled with their kind of search, to train FastText |
| `synonym_dictionary.csv` | 54 | everyday word to catalog word ("rucksack" to "backpack") |
| `typo_test_set.csv` | 410 | misspelled words and their corrections, to test SymSpell |
| `eval_queries.csv` | 651 | the evaluation queries (guide 07) |
| `simulation_truth/query_specs.csv` | 6,374 | what each simulated shopper really wanted; only the evaluation reads it |

Full field-by-field descriptions: `reports/DATA_DICTIONARY.md`.
