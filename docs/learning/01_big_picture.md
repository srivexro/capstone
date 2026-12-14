# 01 The big picture

## The problem in one paragraph

A shopper types "blak backpak for women under 40". The shop's old search looks for products whose title contains
every one of those words, spelled exactly that way. There are none, so it shows an empty page, and the shopper
leaves. The shop sells dozens of black women's backpacks under $40. The sale was lost because the search couldn't
read the query, not because the product was missing.

Problem Statement 13 says poor search costs online shops up to 15% of their sales. This project builds a search
that understands messy queries and measures what that is worth.

## How big the problem is (old search, simulated log)

| Measure | Value | Meaning |
|---|---|---|
| Searches with an empty page | 16.2% | about 1 in 6 |
| Searches with at least one click | 57.8% | click-through rate |
| Searches where the shopper leaves without clicking | 42.2% | bounce rate |
| Searches that end in a purchase | 9.6% | conversion rate |

Why did searches come back empty?

| Cause | Share of empty searches | Example |
|---|---|---|
| Spelling mistake | 54% | "wathc" |
| Help question typed into the product search | 18% | "track my order" |
| Words typed together | 12% | "wirelessearbuds" |
| Product the shop doesn't sell | 10% | "lawn mower" |
| Everyday word the catalog doesn't use | 3% | "billfold" |
| Filters too narrow together | 2% | "ivory toy" |

About 70% are search problems we can fix. The other 30% need a different answer: the help page for help
questions, and an honest "we don't sell this" for missing products.

## What we built

```mermaid
flowchart LR
    Q["Shopper's query"] --> A["1 Clean up"]
    A --> B["2 Fix spelling<br/>(SymSpell)"]
    B --> C["3 What kind of search?<br/>(FastText)"]
    C -->|help question| H["Help page"]
    C --> D["4 Filters<br/>brand, colour, gender, price"]
    D --> E["5 Find candidates<br/>meaning (Qdrant) + keywords (BM25)"]
    E --> F["6 Drop weak matches<br/>(relevance gate)"]
    F -->|nothing left| G["Relax a filter,<br/>or say 'not sold here'"]
    F --> R["7 Rank<br/>relevance, stock, popularity"]
    R --> S["Results page"]
```

Around it sit the parts that make it a real service:

| Part | Job | Analogy |
|---|---|---|
| FastAPI | Answers search requests from the shop's website | the shop counter |
| Docker | Packs everything so it runs the same anywhere | a shipping container |
| Prometheus and Grafana | Count and display live traffic, speed, empty searches | a car's dashboard |
| Streamlit | A web app where managers try the search and see the business case | a showroom |

## The results to remember

| | Old search | New search |
|---|---|---|
| Best products ranked first (nDCG@10, 0 to 1) | 0.55 | 0.86 |
| Useful results in the top 10 | 61% | 92% |
| Empty pages for products the shop sells | 24.5% | 1.1% |
| Unsold products answered "not sold here" | 40% | 80% |
| Help questions sent to the right page | 0% | 97% |
| Searches that end in a purchase (simulated) | 9.6% | 12.0% |
| Time to answer, 95 of 100 searches (Docker) | | 28.8 ms (target 30 ms) |

The money: even if only 25% of the simulated gain is real, the system pays for itself in about 18 days. It covers
all its costs within a year if conversion rises by just 0.056 percentage points, about 1/40 of the simulated gain.

## How each technical measure links to money

```mermaid
flowchart LR
    S["Spelling accuracy 94.9%"] --> Z["Fewer empty pages"]
    I["Intent F1 0.93"] --> HQ["Help questions answered"]
    I --> FP["Better filters"]
    N["nDCG 0.86, precision 0.92"] --> CTR["More clicks"]
    G["Unsold products answered honestly 80%"] --> T["Trust, demand list for buyers"]
    L["Latency 28.8 ms"] --> P["Fast pages"]
    Z --> CONV["More purchases"]
    CTR --> CONV
    FP --> CTR
    CONV --> ROI["Payback and ROI"]
```

## What is real and what is simulated

| Real | Simulated |
|---|---|
| 16,000 Amazon US products: titles, categories, prices, ratings, units bought last month | Shoppers' searches, clicks and purchases |
| The old search's results for every logged query (really computed) | Stock status (the dataset has none) |
| The new search's results | The business figures, which come from a click model |

Say this plainly in the viva. Examiners respect a clear line between what was measured and what was modelled.

## Glossary

| Term | Meaning |
|---|---|
| Zero-result search | A search that shows an empty page |
| Conversion | Share of searches that end in a purchase |
| Click-through rate (CTR) | Share of searches with at least one click |
| Bounce | A search where the shopper leaves without clicking |
| Percentage points (pp) | Plain difference between percentages: 9.6% to 12.0% is +2.4 pp (a 25% relative rise) |
| Query | What the shopper typed |
| Pipeline | The chain of steps every query goes through |
| SymSpell | The spelling corrector |
| FastText | A small, fast text classifier; here it decides what kind of search a query is |
| Intent | The kind of search: a product, a brand, a product with a colour or gender, a price limit, or a help question |
| Embedding | A list of numbers that stands for a text's meaning; similar meanings get similar numbers |
| Sentence-Transformers | The model that makes the embeddings |
| Qdrant | A database that finds the nearest embeddings quickly, with filters |
| BM25 | A standard keyword-matching score |
| Hybrid search | Using meaning and keywords together |
| Relevance gate | The check that drops weak matches |
| nDCG@10 | A 0 to 1 score for how well the top 10 results put the best products first |
| Precision@10 | Share of the top 10 results that are useful |
| Ablation | Switching parts on or off one at a time to see what each adds |
| Automatic judge (oracle) | A program that grades results from catalog facts, never looking at either search |
| Dev set and test set | Two halves of the test queries: tune on dev, report on test |
| p95 latency | The time within which 95 of 100 searches are answered |
| API | The way other software talks to our search service |
| Docker | A tool that packs software with everything it needs |
| Click model | A formula for how likely a shopper is to look at, click and buy each result |
| Realisation | The share of the simulated gain we assume is real (10%, 25% or 50%) |
| Break-even lift | The smallest rise in conversion that still covers all costs within a year |
| ROI | Return on investment: gain compared with cost |
| NPV | Net present value: future gains in today's money, after costs |
