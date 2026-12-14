# 04 Finding and ranking

Once the query is understood (guide 03), the system finds candidate products, drops the weak ones, and puts the
rest in order. Code: `app/search_engine.py`, functions `vector_search`, `keyword_scores`, `_retrieve` and `search`.
Notebook Phases 6 to 11.

```mermaid
flowchart TB
    Q["core: backpack<br/>filters: black, women, up to $40"] --> F["Products that pass the filters<br/>791 of 16,000"]
    F --> M["Meaning search (Qdrant)<br/>100 nearest products"]
    F --> K["Keyword search (BM25 + synonyms)<br/>93 products containing 'backpack' or a synonym"]
    M --> G["Relevance gate<br/>keep strong matches only: 98 left"]
    K --> G
    G -->|none left| R["Relax a filter and try again,<br/>or answer 'not sold here'"]
    G --> S["Score and rank:<br/>0.70 relevance + 0.15 in stock + 0.15 popularity"]
    S --> T["Top 10 shown"]
```

## Meaning-based search: embeddings, without the maths

**The idea.** A model reads a piece of text and turns it into a list of 384 numbers, called an embedding. Think of
the numbers as a position on a huge map of meanings. Texts about the same thing land close together, even when they
share no words.

**How close is close?** We measure the angle between two positions (cosine similarity): 1 means the same meaning,
0 means unrelated. Real values from our model:

| Text A | Text B | Similarity |
|---|---|---|
| sneakers for women | women's running shoes | 0.78 |
| bluetooth earbuds | wireless headphones | 0.61 |
| sneakers for women | school backpack | 0.14 |
| rucksack | backpack | 0.26 |

The last row is a lesson: the model is weaker on rarer British words. That is why the checked synonym list is kept
next to it.

**The model.** `multi-qa-MiniLM-L6-cos-v1` from the Sentence-Transformers library. It was trained on millions of
question and answer pairs, so it is good at matching a short question (a query) to a longer answer (a product title).
It is small enough to run on a laptop CPU in milliseconds.

**DPR-style bi-encoder.** Problem Statement 13 names this. "Bi-encoder" means the query and the product are turned
into embeddings separately. All 16,000 product embeddings are computed once in advance and stored; at search time
only the query is embedded, which takes a few milliseconds. DPR (Dense Passage Retrieval) is the research paper that
made this approach popular.

**Why embed only the core?** The query "black backpack for women under 40" is embedded as just "backpack". The
filters already guarantee black, women's and under $40. If "black" were embedded too, black products of other kinds
would look similar.

**Is it worth it?** Honest answer: on our test it doesn't raise the ranking score (nDCG 0.871 without it, 0.864
with it, not a significant difference). Its value is elsewhere: it cuts empty pages for products the shop sells from
2.6% to 1.1%, by finding products for wording that no list covers. It beat a simpler TF-IDF model only slightly
(nDCG +0.02, a borderline difference).

## Qdrant: the vector database

**Job.** Store the 16,000 embeddings and quickly return the nearest ones to a query, applying filters at the same
time.

**Why filtering inside matters.** If we took the 100 nearest backpacks first and filtered afterwards, maybe only 5
would be black, women's and under $40. Filtering inside the search returns the 100 nearest among those that pass.

**Two modes, same answers.** In Docker, Qdrant runs as its own server and the API talks to it. In the notebook, the
tests and the dashboard, the same exact search runs in memory, so nothing needs installing.

**Why Qdrant and not Pinecone?** It is open source, runs locally and in Docker without an account or a fee, and
supports filters on product fields. Elasticsearch is available as an optional keyword index in the Docker stack.

## Keyword search: BM25 with synonyms

**BM25** is the standard keyword score used by most search engines. A product scores higher when:
- it contains the query's words, especially rare ones ("jbl" counts far more than "for");
- the words appear more often, with diminishing returns;
- its text is short, so the match isn't diluted by lots of other words.

**Synonyms.** Each query word also searches for its listed synonyms. "backpack" also finds "rucksack", "knapsack" and
"bookbag"; "trainers" finds "sneaker". The list has 54 checked pairs. It is kept small and controlled on purpose:
automatic expansion drifts (an "apple" query shouldn't find fruit).

**Two extra measures**
- **Coverage**: the share of the core words a product contains (with synonyms). A product needs at least 0.67, so
  two of three words.
- **The head word must match what the product is.** The last word of the core ("running *shoes*") must match the
  product's type or category. This stops "laptop" from returning laptop stands: a stand is not a laptop.

The keyword score combines the two: coverage x (0.5 + 0.5 x BM25 relative to the best BM25 among the candidates).

## Hybrid: combining meaning and keywords

```
relevance = 0.6 x meaning similarity + 0.4 x keyword score
```

Keywords are precise for brands and exact product words; meaning catches different wording. A product that
matches both ranks highest.

## The relevance gate: dropping weak matches

Meaning-based search always finds a "nearest" product, even for "lawn mower" in a shop with no garden tools. The gate
decides what is good enough to show. A product passes if either:
- it is a keyword match (coverage at least 0.67 and the head word matches), or
- it is among the 100 nearest by meaning and its similarity is at least 0.55.

**How 0.55 and 0.67 were chosen.** On the dev queries only, with a business rule fixed in advance:

1. At most 1% of answerable queries may come back empty (each one is a lost sale), then
2. catch as many unsold products as possible (honest empty pages), then
3. the best ranking score.

| Gate | Unsold products answered honestly | Answerable queries left empty |
|---|---|---|
| none | 0% | 0% |
| tuned (0.55 / 0.67) | 80% | 1.1% |

Without a gate, every request for an unsold test product showed unrelated products.

## Recovery: what happens when nothing passes

```mermaid
flowchart LR
    A["Nothing passes"] --> B{"Is there a price filter?"}
    B -->|yes| C["Drop it, rank by nearest price"]
    B -->|no| D{"Colour?"}
    C --> X{"Anything now?"}
    D -->|yes| E["Drop colour"]
    E --> X
    D -->|no| F["Then brand, then gender"]
    F --> X
    X -->|yes| R["Show results,<br/>report which filter was dropped"]
    X -->|no, all tried| N["Answer 'not sold here'<br/>and log the query as unmet demand"]
```

Example: "red lego under 5". No red LEGO costs under $5, so the price filter goes (closest prices first), then the
colour, and the shopper sees LEGO sets at $7.99 and $9.99, with a note that the filters were relaxed.

Help questions never reach this point: they go to the help page right after step 4 of guide 03.

**The demand log.** Every "not sold here" answer is written to the API's log. In the simulated log the most frequent
are "lawn mower" (229 searches), "graphics card" (74), "rtx 4090" (72) and "camping stove" (47): ideas for the buying
team.

## Ranking

```
final score = 0.70 x relevance + 0.15 x in stock + 0.15 x popularity
```

| Part | Value | Why |
|---|---|---|
| relevance | 0 to 1, from the hybrid step | the shopper must see what they asked for |
| in stock | 1 or 0 | an out-of-stock product can't be bought |
| popularity | 0 to 1 | among equal matches, show what people buy |

**Popularity** comes from real Amazon data: 50% units bought last month, 30% number of reviews (both compared
within the product's category, so cheap and expensive categories compare fairly) and 20% star rating.

**Why these weights?** Relevance must dominate; the other two only break near-ties. They are a business choice, not
a learned result. Offline, popularity shows no gain (nDCG 0.864 with it, 0.868 without), because the automatic judge
doesn't reward popular products. Its value can only be measured with real clicks, in an A/B test.

## Speed

All of this, from cleaning the query to the ranked list, takes about 20 to 25 ms on a laptop. 95 of 100 searches
finish within 28.8 ms in the Docker setup, under the 30 ms target. The expensive work (embedding 16,000 products,
building the keyword index) happens once at start-up, not per search.
