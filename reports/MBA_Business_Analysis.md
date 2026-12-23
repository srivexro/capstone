# Business analysis

Dynamic e-commerce search and zero-result query resolution (notebook Phase 17)

> The product catalog is real (16,000 Amazon US products); shopper searches, clicks and purchases are simulated.
> All figures below are offline estimates, not results of a live test. Every assumption behind a dollar figure is
> listed in Section 4.2 and in `outputs/roi_assumptions.csv`.

> This analysis answers the third research question of the final report: is the improvement worth its cost, and
> how large must the real conversion lift be to break even?

---

## 1. The business problem

Search is where a shop captures most of its intent to buy: a shopper who searches already knows roughly what they
want. If the search fails, they buy nothing, or buy elsewhere. The simulated search log (50,000 searches over 90
days, with the old keyword search in place) shows:

- **16.2%** of searches ended on an empty page;
- **42.2%** of searches ended without a single click (bounce);
- **9.6%** of searches ended in a purchase.

Problem Statement 13 puts the cost of poor search at up to 15% of sales.

## 2. Causes and owners

Every search that returned nothing in the log was run through the new search. The cause of each one is known
because the simulation records which kind of query it generated (`outputs/zero_result_recovery_log.csv`).

| Cause | Share of empty searches | Example | Owner | What the new search does |
|---|---|---|---|---|
| Spelling mistake | 54% | "wathc", "headphnes" | search team | corrects it |
| Help question in the product search | 18% | "track my order" | customer service and search | sends it to the help page |
| Words typed together | 12% | "wirelessearbuds" | search team | splits them |
| Product the shop doesn't sell | 10% | "lawn mower", "graphics card" | buying team | says "not sold here" and logs the demand |
| Everyday word the catalog doesn't use | 3% | "billfold", "wellies" | search team | synonyms and meaning-based search |
| Filters too narrow together | 2% | "ivory toy" | search team | relaxes one filter |

About 70% of the empty pages are search problems the new system fixes. For the other two causes, showing products
would be a false fix that hurts trust: help questions belong on the help page, and unsold products deserve an
honest answer. Of the 8,090 empty searches, the new search now answers 69.7% with relevant products, sends 18.1% to
the help page and answers 7.6% with "not sold here"; 4.6% still end badly.

## 3. Impact on shoppers

A click model calibrated to the log (Section 4.1) scores both searches on the same 50,000 searches (simulated):

| Measure | Old search | New search | Change |
|---|---|---|---|
| Click-through (searches with a click) | 57.8% | 69.0% | +11.2 pp |
| Bounce | 42.2% | 31.0% | −11.2 pp |
| Conversion per search | 9.60% | 11.97% | +2.37 pp (+25% relative) |
| Empty pages for products the shop sells | 11.6% | 0.4% | −11.2 pp |
| Unrelated products shown | 4.2% | 0.8% | −3.3 pp |
| Help questions sent to the help page | 0% | 3.0% of all searches | new |

Ranking quality on the held-out test queries explains why: nDCG@10 rises from 0.55 to 0.86 and Precision@10 from
0.61 to 0.92 (`reports/Final_Report.md` Section 12).

## 4. Revenue opportunity

### 4.1 From ranking quality to purchases

The click model is the standard position-based model. A shopper looks at result *r* with probability
0.85^(r − 1), and the chance of a click and then a purchase rises with the product's relevance grade. Two scale
factors are calibrated so that the old search, replayed on the logged queries, reproduces the click-through
(57.8%) and conversion (9.6%) seen in the log. The same factors then score the new search's results for the same
queries. The result is a simulated lift of **+2.37 percentage points** in conversion per search.

### 4.2 Assumptions (a mid-size US online shop)

| Input | Value | Reason |
|---|---|---|
| Searches per month | 5,000,000 | about 165,000 a day |
| Average order value | $29.53 | median price of products bought in the simulated click log |
| Build cost (one-time) | $60,000 | a small team (machine learning, back end, data) for about three months, plus integration, testing and an A/B test |
| Running cost | $5,000 a month | servers, Qdrant and monitoring (about $1,500) plus part-time upkeep and relevance tuning (about $3,500) |
| Discount rate | 10% a year | for net present value |
| Horizon | 36 months | |

### 4.3 Scenarios

Offline simulations usually overstate the gain a live test shows, and some shoppers would have found the product
by browsing anyway. Each scenario therefore assumes only part of the simulated lift is real.

| Scenario | Share of the gain that is real | Profit margin | Extra orders a month | Extra profit a month (after running cost) | Payback | 12-month ROI | 36-month NPV |
|---|---|---|---|---|---|---|---|
| Conservative | 10% | 8% | 11,850 | $22,994 | 2.6 months | 180% | $0.66M |
| Base | 25% | 12% | 29,625 | $99,979 | 0.6 months | 950% | $3.06M |
| Optimistic | 50% | 15% | 59,250 | $257,448 | 0.2 months | 2,525% | $7.97M |

The team chose 10%, 25% and 50% as a deliberately cautious set. A less cautious set (25%, 50% and 50%) is kept in
`outputs/roi_scenarios_alternative_realisation.csv` for comparison: payback 0.9, 0.3 and 0.2 months.

### 4.4 The figure to lead with: break-even lift

The system recovers its build cost and a year of running costs within 12 months if conversion per search rises by
at least **0.056 percentage points** in the Base case (0.085 in the Conservative case, 0.045 in the Optimistic
case). That is about 1/40 of the simulated +2.37 points. The case for investing therefore holds even if the
simulation overstates the real gain many times over. A live A/B test only has to show that the real lift clears
this bar.

The simulated sales gain (+25%) is larger than the 15% of sales that the problem statement says poor search
loses. This is one more reason the team argues from the break-even point rather than from the ROI percentages.

### 4.5 Sensitivity

`outputs/roi_sensitivity.csv` moves one input at a time by 50% in the Base case:

| Input halved | 12-month ROI | Payback |
|---|---|---|
| none (Base) | 950% | 0.6 months |
| searches, lift, share that is real, order value or margin (each) | 425% | 1.3 months |
| build cost | 1,300% | 0.3 months |
| running cost | 1,300% | 0.6 months |

The five revenue inputs have the same effect, because the extra profit is all of them multiplied together. The
costs matter much less. The largest uncertainty is how much of the simulated gain is real, which is exactly what a
live test measures.

## 5. Cost considerations

| Cost | Driver | Nature |
|---|---|---|
| Building | The search pipeline, the API, connecting it to the catalog feed and the shop's website | one-time ($60,000 assumed) |
| Servers | API servers (CPU only), Qdrant, Prometheus and Grafana; optional Elasticsearch | monthly, grows with catalog size and traffic |
| Model upkeep | Re-embedding new products, refreshing the spelling dictionary and synonym list from new logs, retraining the intent model | monthly; needs an owner and a weekly routine |
| Relevance labels | People judging results, to check the automatic judge and retune the gate | one-time, then occasional |
| A/B testing | Experiment platform time and analyst effort | for each major change |

## 6. Risk matrix

| Risk | Likelihood | Impact | How it is handled | Evidence from this project |
|---|---|---|---|---|
| Meaning-based search shows products that look right but aren't | Medium | High (trust) | Relevance gate; the query word must match what the product is | Without the gate, every request for an unsold test product showed products; with it, 20% did |
| Gate too strict: answerable queries get empty pages | Medium | Medium | Gate tuned on dev with a 1% limit; zero results monitored by reason in Grafana | 1.1% of answerable test queries return empty |
| Spelling correction changes real words | Low to medium | High | Common English words are never corrected; edit distance limited | "crib" stays "crib"; 95.1% correction accuracy |
| Help question sent to products, or a product query sent to help | Low | High | Rules on top of FastText | 97% of test help questions routed; the intent model sent no product query to help in its test set |
| Search slows down | Medium | Medium | One processing thread per request, monitoring against the 30 ms target | 24.3 ms in Docker against a 30 ms target; slower on a CPU in power-saving mode |
| The simulated gain doesn't appear in a live test | Medium | High | A/B test against the break-even bar before full rollout | Break-even is about 1/40 of the simulated gain |
| Settings tuned on simulated behaviour don't fit real shoppers | High | Medium | Retune the gate and ranking weights on real clicks and human labels | Stated limitation |
| Popularity weighting favours already popular products | Medium | Low to medium | Modest 15% weight, measured separately in an A/B test | No offline gain (nDCG 0.864 with it, 0.868 without) |
| Missing brands in fashion titles | High | Low | Brand filter applied only where a brand is known | 82% of products have no brand in the title |

## 7. ROI formulas

```
Extra orders a month        = searches a month x conversion lift x share of the gain that is real
Extra profit a month        = extra orders x average order value x profit margin
Net benefit a month         = extra profit - running cost
Payback (months)            = build cost / net benefit a month
12-month ROI                = (12 x extra profit - (build cost + 12 x running cost)) / (build cost + 12 x running cost)
Break-even lift (12 months) = (build cost + 12 x running cost) / (12 x searches a month x average order value x margin)
```

The formulas are in `evaluation/business.py`, and every input is in `outputs/roi_assumptions.csv`. Finance can
replace the values with the shop's own and rerun `python -m evaluation.run_evaluation`, or change them live in the
dashboard's payback calculator.

## 8. Recommendations

1. **Roll out in stages, most valuable first.** Spelling correction and filters deliver most of the offline gain
   (nDCG 0.70 to 0.85) at a few milliseconds and low risk. Release them first, then meaning-based search with the
   relevance gate.
2. **Run a live A/B test against the break-even bar.** Main measure: conversion per search. Success: a lift above
   0.085 percentage points (the Conservative break-even). Guard rails: 95th-percentile latency under 30 ms and
   empty pages for products the shop sells.
3. **Send help questions to the help pages.** This improves the customer experience whatever the ranking quality:
   3% of all searches were help questions, and almost all of them used to end on an empty product page.
4. **Give the buying team a weekly unmet-demand report.** "lawn mower", "graphics card", "rtx 4090" and "camping
   stove" are searched again and again and not sold. The API already logs every "not sold here" query.
5. **Close the wording gap with data.** Everyday words that no list covers are the weakest kind of query (nDCG
   0.17). Grow the synonym list from the empty-search log, and train the meaning-based model on real searches and
   clicks once live traffic exists.
6. **Get human relevance labels** (a few thousand judgements) to check the automatic judge and retune the gate on
   real data.
7. **Monitor continuously** in Grafana: zero-result rate by reason, recovered searches, latency and the mix of
   search kinds.
