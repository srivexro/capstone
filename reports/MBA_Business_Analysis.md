# Phase 17 — MBA Business Analysis
## Dynamic E-Commerce Search & Zero-Result Query Resolution System

> All figures come from the synthetic dataset and offline experiments in `notebooks/Capstone_Full_Pipeline.ipynb`
> and `evaluation/`. They are **simulated / offline results**, not live A/B-test outcomes. Every assumption behind
> a rupee figure is listed in `outputs/roi_assumptions.csv` and in Section 4.

---

## 1. Business Problem

Search is the primary demand-capture surface of an e-commerce platform: a shopper who searches has already
decided what they want. If search fails, they buy nothing or buy elsewhere. Phase 3 EDA of the historical log found:

- **Zero-result rate 7.75%** of 6,285 cleaned searches.
- **Bounce rate 33.9%**: a third of searches end without a single click, even when results are shown.
- **Conversion 11.8%** of searches end in a purchase.

## 2. Root Causes and Owners

| Root cause | Example | Share of historical zero-result volume* | Owner | Fix |
|---|---|---|---|---|
| Typos, glued words, vocabulary gaps | "nikemen", "laptot", "audiio" | ~35% | Search / NLP | SymSpell, segmentation, synonyms, dense retrieval |
| Help questions typed into product search | "track my order", "return policy" | ~34% | CX + Search | Intent routing → help pages |
| Products the store does not sell | "washing machine 9kg", "ps7 console" | ~31% | Merchandising | Honest empty page + demand log |

\*Outcome of replaying every historical zero-result query through the new pipeline (`outputs/zero_result_recovery_log.csv`).

Only the first row is a search-quality problem. Showing products for the second and third rows would be a *false*
recovery that hurts trust. The new pipeline routes the second row and reports the third to merchandising.

## 3. Customer Impact

A failed search is friction at the top of the funnel. On a calibrated replay of the historical traffic
(Section 4), the new pipeline changes the customer experience as follows (SIMULATED):

| KPI | Legacy | New pipeline | Change |
|---|---|---|---|
| CTR | 66.1% | 72.1% | +6.0 pp |
| **Bounce rate** | 33.9% | **27.9%** | **−6.0 pp** |
| **Conversion per search** | 11.77% | **13.98%** | **+2.21 pp (+18.8% relative)** |
| Zero results on answerable queries | 2.70% | 2.07% | −0.6 pp |
| Irrelevant products shown for unanswerable queries | 4.90% | 3.17% | −1.7 pp |
| Help questions sent to help pages | 0% | 3.58% of traffic | new capability |

Ranking quality on the independent test set explains *why*: nDCG@10 rises from 0.585 to 0.879, precision@10 from
0.40 to 0.81, and queries whose best result is an exact match from 55% to 89% (`reports/Final_Report.md` §12).

## 4. Revenue Opportunity

### 4.1 How offline ranking quality becomes conversion
A position-based click model (shoppers examine rank *r* with probability 0.85^(r−1); click and purchase
probabilities rise with relevance) is **calibrated** so the legacy engine, replayed on the historical log,
reproduces the CTR and conversion actually observed there. The same calibrated model then scores the new
pipeline's results for the same queries. This gives a conversion lift of **+2.21 percentage points per search**.

### 4.2 Assumptions (illustrative mid-size Indian marketplace)
| Input | Value | Source / rationale |
|---|---|---|
| Monthly searches | 2,000,000 | ~65k/day; illustrative |
| Average order value | ₹3,680 | median price of purchased products in the click logs |
| Build cost (one-time) | ₹25,00,000 | 3 engineers × 4 months + integration, QA, A/B test |
| Run cost | ₹2,50,000 / month | API + Qdrant + monitoring (~₹90k) + 0.5 FTE upkeep |
| Discount rate | 12% / year | for NPV |

### 4.3 Scenarios
Offline click simulations overstate live lift, and some "recovered" shoppers would have found the product by
browsing anyway. Each scenario therefore assumes only a **fraction** of the simulated lift is realised.

| Scenario | Lift realised | Contribution margin | Incremental orders / month | Net benefit / month | Payback | 12-month ROI | 36-month NPV |
|---|---|---|---|---|---|---|---|
| Conservative | 10% | 8% | 4,420 | ₹10.5 L | 2.4 months | 184% | ₹2.9 Cr |
| Base | 25% | 12% | 11,050 | ₹46.3 L | 0.5 months | 965% | ₹13.8 Cr |
| Optimistic | 50% | 15% | 22,100 | ₹1.19 Cr | 0.2 months | 2,562% | ₹36.0 Cr |

### 4.4 The figure leadership should focus on: break-even lift
The project recovers all build and first-year run costs if the **live** conversion lift is at least
**0.05–0.08 percentage points**, about **3% of the simulated +2.21 pp**. The investment case therefore holds even
if the offline simulation is wrong by more than an order of magnitude. The live A/B test (Section 8) only needs
to show that the real lift clears this bar.

Sensitivity (base scenario, `outputs/roi_sensitivity.csv`): halving traffic, the lift, the order value or the
margin still leaves a 12-month ROI of 432% and a payback of about 1.1 months. Costs move the result far less
than demand-side drivers.

## 5. Implementation Cost Considerations

| Cost category | Driver | Nature |
|---|---|---|
| Engineering build | Pipeline (Phases 4–11), API (12), integration with catalog feed and storefront | One-time (₹25 L assumed) |
| Infrastructure | API pods (CPU), Qdrant, Prometheus/Grafana; optional Elasticsearch | Recurring, scales with catalog and traffic |
| Model upkeep | Re-embed catalog on updates, refresh SymSpell/synonym vocab from new logs, retrain FastText | Recurring: needs an owner and a weekly cadence |
| Relevance labelling | Human judgments to validate the attribute-based labels and tune the gate | One-time + periodic |
| A/B testing | Experiment platform time and analyst effort | One-time per major change |

## 6. Risk Matrix

| Risk | Likelihood | Impact | Mitigation | Evidence from this project |
|---|---|---|---|---|
| Semantic search returns plausible-looking but wrong products | Medium | High (trust) | Relevance gate + head-noun rule; out-of-catalog logged, not hidden | Without the gate, 100% of out-of-catalog test queries showed products; with it, 35% did |
| Gate too strict: answerable queries get empty pages | Medium | Medium | Threshold tuned on dev, monitored via `zero_result_total{reason}` | 3.4% of answerable test queries return empty |
| Spelling "corrects" real words into wrong products | Low-Medium | High | Length-aware edit distance; clean log vocabulary learned | "saree", "drone" no longer corrected; typo accuracy 96.3% |
| Help question misrouted / product query routed to help | Low | High | Rules + FastText, product-word check | 100% of test help questions routed; no product query routed in test |
| Latency regression | Medium | Medium | 1 PyTorch thread, gRPC to Qdrant, p95 SLO panel | Docker p95 29.4 ms vs 30 ms target: little headroom |
| Offline lift does not hold live | Medium | High | Staged A/B test against the break-even bar | Break-even is ~3% of the offline estimate |
| Synthetic-data thresholds/weights do not transfer | High | Medium | Re-tune gate and weights on human-labelled real data before full rollout | Stated limitation |
| Purchase-rate signal amplifies popularity bias | Medium | Low-Medium | Bayesian smoothing, modest 15% weight, A/B test it separately | No measurable offline gain (−0.005 nDCG) |

## 7. ROI Framework

```
Incremental orders / month   = monthly searches × Δconversion (live) × realisation
Incremental contribution     = incremental orders × AOV × contribution margin
Net benefit / month          = incremental contribution − run cost
Payback (months)             = build cost / net benefit per month
12-month ROI                 = (12 × contribution − (build + 12 × run cost)) / (build + 12 × run cost)
Break-even lift (12 months)  = (build + 12 × run cost) / (12 × monthly searches × AOV × margin)
```
Implemented in `evaluation/business.py`; every input is in `outputs/roi_assumptions.csv`, so finance can replace
the illustrative values with real ones and re-run `python -m evaluation.run_evaluation`.

## 8. Recommendations

1. **Staged rollout, highest value first.** Spelling correction and constraint filters deliver most of the
   offline gain (+0.25 nDCG) at ~4 ms latency and low risk. Ship them first, then dense retrieval with the gate.
2. **Live A/B test against the break-even bar.** Primary metric: conversion per search. Success criterion: lift above
   0.08 pp (the conservative break-even). Guardrails: p95 latency < 30 ms, zero results on answerable queries.
3. **Route help questions to the help centre.** This is a CX win independent of ranking quality: 3.6% of
   historical traffic was help questions that previously ended on an empty product page.
4. **Turn out-of-catalog searches into a merchandising report.** "washing machine 9kg", "vr headset pro max" and "ps7 console"
   are recurring, unmet demand. Ship the out-of-catalog query log (`out_of_catalog_query` API log line) as a weekly
   report to category managers.
5. **Fix the vocabulary gap with data, not more rules.** Held-out colloquial words ("trainers", "chappals",
   "frock") are the weakest segment (0.48 nDCG). Mine real query logs for synonyms and fine-tune the embedding
   model on click pairs once live traffic exists.
6. **Invest in human relevance labels** (a few thousand judgments) to validate the attribute-based labels and
   re-tune the gate threshold on real data.
7. **Monitor continuously** with the Grafana dashboard: zero-result rate *by reason*, recovered share, p95 latency, intent mix.
