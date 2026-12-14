# 07 Evaluation and business case

How we know the new search is better, by how much, and what that is worth. Code: `evaluation/`. Notebook Phases
16 and 17. Reports: `reports/Final_Report.md` Section 12 and `reports/MBA_Business_Analysis.md`.

## Part 1: how the test works

### The questions

`data/eval_queries.csv` holds 651 test queries covering every kind of query in the log, plus three kinds that
appear in **no** log or word list (held out): new everyday words ("sneaks"), new unsold products ("piano") and new
help questions ("where is my refund"). The held-out kinds test whether the system copes with things it has never
seen.

Each query has an expected answer: products (`results`), an honest empty page (`zero`), or the help page
(`redirect`).

### Dev and test halves

The queries are split 50/50 within each kind. The **dev** half is used to tune settings (the relevance gate). The
**test** half is used only to report results: 327 queries. This is like a teacher who writes practice questions and
a separate exam: a student who memorised the practice answers can't fake the exam.

### Who decides what is relevant: the automatic judge (oracle)

Every query was generated from a description of what the shopper wanted, for example
`{"type": "sandal", "gender": "women", "price_max": 40}`. The judge (`evaluation/oracle.py`) grades every product
against that description using only catalog facts:

| Grade | Meaning | Example for "women's sandals under $40" |
|---|---|---|
| 2 | exactly right: right kind of product, every condition met | women's sandal at $25 |
| 1 | partly right: right kind but a condition fails, or a close substitute | women's sandal at $55 |
| 0 | wrong | a handbag |

**Why it is fair.** The judge never looks at either search's results. It grades the old and the new search with the
same rules.

### Checking the judge with a second judge

An AI (Claude) graded the top 5 results of 117 test queries (540 products) and 33 empty pages, without seeing the judge's grades.

| | Agreement | Agreement beyond chance (Cohen's kappa) |
|---|---|---|
| relevant or not | 94% | 0.59 |
| exact grade (0, 1 or 2) | 81% | 0.32 |
| empty pages judged right | 88% of 33 | |

**Why kappa is lower than agreement.** Kappa subtracts the agreement two judges would reach by luck. Almost every
result here is relevant, so luck alone gives high agreement, and kappa looks modest. 0.59 is "moderate" agreement.

**What the disagreements show.** The automatic judge sometimes accepts a word with the wrong meaning: a VR headset
for "blue headset", an AirPods case for "phone case". So our precision figures are slightly too high. All
disagreements are in `docs/label_check/disagreements.md`. The labels came from an AI, not from people, and we say so
everywhere.

## Part 2: the measures, one sentence each

| Measure | In one sentence | Old | New |
|---|---|---|---|
| Precision@10 | Of the top 10 results, the share that are useful | 0.61 | 0.92 |
| Recall@10 | Of all useful products in the catalog (up to 10), the share found in the top 10 | 0.52 | 0.81 |
| MRR | How high the first useful result is: 1 if first, 0.5 if second, 0.33 if third... | 0.69 | 0.955 |
| nDCG@10 | Whether the best products come first, from 0 to 1, rewarding exact matches more and top positions more | 0.55 | 0.86 |
| Answerable but empty | Queries for products the shop sells that got an empty page | 24.5% | 1.1% |
| Unsold, honest empty | Queries for unsold products correctly answered "not sold here" | 40% | 80% |
| Help routed | Help questions sent to the right help page | 0% | 97% |

### nDCG by hand, with three results

Grades of the top 3 results: 2, 0, 1.

1. Each position is worth less: divide each grade's gain by log2(position + 1): 1, 1.58, 2.
2. Gain of a grade = 2^grade − 1: grade 2 gives 3, grade 1 gives 1, grade 0 gives 0.
3. DCG = 3/1 + 0/1.58 + 1/2 = 3.5.
4. The best possible order is 2, 1, 0: 3/1 + 1/1.58 + 0/2 = 3.63.
5. nDCG = 3.5 / 3.63 = 0.96.

Putting the partly-right product second instead of third would give the perfect 1.0.

### Is the gain real or luck? The paired bootstrap

We resample the 327 test queries 2,000 times (with replacement) and recompute the difference each time. If the
difference stays above zero in nearly all resamples, it isn't luck.

| Comparison | nDCG difference | 95% interval | p-value |
|---|---|---|---|
| new against old search | +0.317 | 0.272 to 0.368 | below 0.001 |
| Sentence-Transformers against TF-IDF | +0.020 | −0.003 to 0.042 | 0.04 (borderline) |
| meaning search on against off | −0.007 | −0.019 to 0.007 | 0.84 (no difference) |

## Part 3: what each part adds (ablation)

**Adding one part at a time** (nDCG@10):

| Step | nDCG@10 |
|---|---|
| old keyword search | 0.547 |
| match any word, ranked by coverage | 0.701 |
| + spelling correction | 0.836 |
| + intent and filters | 0.850 |
| + synonyms | 0.868 |
| + meaning-based search | 0.872 |
| + relevance gate and relaxation | 0.868 |
| full, with popularity | 0.864 |

**Removing one part at a time** from the full search (0.864):

| Removed | nDCG@10 | Lost |
|---|---|---|
| spelling correction | 0.693 | 0.171 |
| filters | 0.782 | 0.082 |
| synonyms | 0.826 | 0.038 |
| relevance gate | 0.864 | 0.000 |
| popularity | 0.868 | −0.004 |
| meaning-based search | 0.871 | −0.007 |

**How to read it**
- Spelling correction is the biggest lever: most failed searches were typing problems.
- The gate costs nothing in nDCG and brings honest answers for unsold products (0% to 80%).
- Meaning-based search doesn't move nDCG here, but cuts empty pages for products the shop sells (2.6% to 1.1%).
- Popularity can't show its value offline: the judge doesn't reward popularity.

**Where it is still weak:** new everyday words no list covers (nDCG 0.17 on 8 queries) and unsold products that share
a word with something the shop sells (75% caught).

### Each part on its own

| Part | Measure | Result | Business measure it moves |
|---|---|---|---|
| Spelling correction | accuracy on 410 misspellings | 95.1% | empty pages, conversion |
| Intent model | macro F1 / accuracy on 1,275 queries | 0.93 / 98.3% | help questions answered, filters |
| Retrieval and ranking | nDCG@10 / Precision@10 | 0.86 / 0.92 | clicks, conversion, bounce |
| Relevance gate | unsold products answered honestly | 80% | trust, demand list |
| Help routing | sent to the right page | 97% | support contacts avoided |
| Whole service | p95 latency in Docker | 28.8 ms | page speed |

## Part 4: from rankings to purchases (the click model)

Better rankings only matter if shoppers click and buy more. The click model (`evaluation/business.py`) estimates
that for every results page:

1. A shopper looks at position *r* with probability 0.85^(r − 1): 100% for the first result, 85% for the second,
   72% for the third, and so on.
2. If they look, they click with a probability that rises with the grade (none for grade 0, highest for grade 2).
3. If they click, they buy with a probability that also rises with the grade.

**Calibration.** Two scale factors (alpha for clicks, beta for purchases) are set so that the **old** search,
replayed on the 50,000 logged searches, gives exactly the click-through (57.8%) and conversion (9.6%) in the log.
Then the same factors score the **new** search's pages for the same searches. The new search is never tuned to look
good: only the old one is matched to reality.

| Measure | Old | New | Change |
|---|---|---|---|
| Click-through | 57.8% | 69.0% | +11.2 points |
| Bounce | 42.2% | 31.0% | −11.2 points |
| Conversion | 9.60% | 11.97% | +2.37 points (+25%) |
| Empty pages for products the shop sells | 11.6% | 0.4% | |

## Part 5: the ROI, by hand (Base case)

**Inputs:** 5,000,000 searches a month, simulated lift 2.37 percentage points, 25% of it assumed real, average order
$29.53, profit margin 12%, build cost $60,000, running cost $5,000 a month.

```
Extra orders a month   = 5,000,000 x 2.37% x 25%           = 29,625
Extra sales a month    = 29,625 x $29.53                    = $874,826
Extra profit a month   = $874,826 x 12%                     = $104,979
Net benefit a month    = $104,979 - $5,000                  = $99,979
Payback                = $60,000 / $99,979                  = 0.6 months (about 18 days)
First-year cost        = $60,000 + 12 x $5,000              = $120,000
12-month ROI           = (12 x $104,979 - $120,000) / $120,000 = 950%
Break-even lift        = $120,000 / (12 x 5,000,000 x $29.53 x 12%) = 0.056 percentage points
```

**The three scenarios**

| | Conservative | Base | Optimistic |
|---|---|---|---|
| Share of the gain that is real | 10% | 25% | 50% |
| Profit margin | 8% | 12% | 15% |
| Payback | 2.6 months | 0.6 months | 0.2 months |
| 12-month ROI | 180% | 950% | 2,525% |
| Break-even lift | 0.085 pp | 0.056 pp | 0.045 pp |

**Lead with break-even, not ROI.** The ROI percentages look too good to be true, and an examiner will say so. The
break-even argument is stronger: the system covers its costs within a year if conversion rises by 0.056 points,
about 1/40 of what the simulation shows. Even if the simulation is wrong many times over, the investment holds.

**Why so cautious?** Two reasons. Live A/B tests usually show smaller gains than offline tests. And the simulated
sales gain (+25%) is larger than the 15% of sales that Problem Statement 13 says poor search loses, so we don't claim
it in full.

**Which guess matters most?** Halving any of the five revenue inputs (searches, lift, share that is real, order
value, margin) has the same effect, because the profit is their product: ROI falls from 950% to 425%. Halving the
build or running cost raises ROI to 1,300%. The biggest uncertainty is how much of the gain is real, which is
exactly what the recommended A/B test measures.

## Limitations to state before the examiner does

1. Shopper behaviour is simulated; the catalog and both searches' results are real.
2. Relevance comes from catalog facts, not people; the AI check shows the effect is small but present.
3. The click model is matched to two overall numbers, not to individual sessions.
4. Only 25 unsold products and 29 help questions in the test half: those rates are uncertain.
5. No live A/B test yet.
6. 82% of products have no brand in the title; stock status is simulated.
7. The 30 ms target is met with little room (28.8 ms).
