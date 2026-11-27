# Phase 17 — MBA Business Analysis
## Dynamic E-Commerce Search & Zero-Result Query Resolution System

> All figures in this document are drawn from the synthetic dataset and offline experiments in
> `notebooks/Capstone_Full_Pipeline.ipynb`. They are **illustrative of the method**, not a claim about
> any real company's revenue. No business improvement is asserted without a corresponding measured
> number from that notebook, and every such number is a **simulated/offline result**, not a live A/B test.

---

## 1. Business Problem

Search is the primary demand-capture mechanism on an e-commerce platform: a customer who cannot find
what they are looking for either buys nothing or buys from a competitor. Our baseline analysis
(Phase 3 EDA) found:

- **Zero-Result Rate: 7.75%** of all cleaned historical searches returned nothing.
- Of the *unique* zero-result queries, roughly a third were attributable to **spelling/vocabulary
  mismatches** (fixable by search technology), a third to **non-product/service intents** (customers
  looking for order-tracking or policy help, not a product — a routing problem, not a search-quality
  problem), and the remainder to **out-of-catalog demand** (the platform genuinely does not sell what
  was searched for — a merchandising signal, not an engineering one).

## 2. Root Causes (by segment)

| Root cause | Evidence | Who owns the fix |
|---|---|---|
| Spelling errors / typos | `likely_typo_or_vocab_gap` share of zero-result volume (Phase 3.5) | Search/NLP team (Phase 4: SymSpell) |
| Vocabulary mismatch (customer word ≠ catalog word) | Same segment; confirmed via embedding nearest-neighbor test (Phase 7) | Search/NLP team (Phases 6–9) |
| Query misclassified as product search when it is a service question | `non_product_service_query` segment | Search/NLP team (Phase 5) + CX/Support (routing target) |
| Genuine assortment gap | `out_of_catalog_demand` segment — recovery pipeline correctly returns nothing | Merchandising / category management |

## 3. Customer Impact

A failed search is a moment of friction at the top of the funnel. In the synthetic funnel (Phase 3.6):
searches → non-zero results → clicks → purchases. Every stage loses volume; a **higher Bounce Rate**
(33.9% in the baseline snapshot) signals that even when results are shown, a third of the time nothing
gets a click — a mix of ranking-quality and result-relevance issues that Phases 9–11 (hybrid ranking)
directly target.

## 4. Revenue Opportunity (Framework, Not a Claim)

We deliberately do **not** state a rupee/dollar revenue figure — that requires real traffic, real average
order value, and a live experiment, none of which exist in this synthetic project. Instead, here is the
**framework** a real team would populate with production numbers:

```
Recoverable Zero-Result Searches (per period)
  = Total Searches x Zero-Result Rate x Recovery Rate (Phase 10, measured)

Incremental Purchases (upper bound, assuming recovered searches convert at the platform's
existing average Search Conversion Rate)
  = Recoverable Zero-Result Searches x Search Conversion Rate

Incremental Revenue (upper bound)
  = Incremental Purchases x Average Order Value
```

On our synthetic data: Total Searches (cleaned) = 6,285; Zero-Result Rate = 7.75%; historical-log
Recovery Rate (Phase 10.1, measured on the actual zero-result queries in the log) = 13.0%; Search
Conversion Rate = 11.77%. Plugging in: 6,285 x 0.0775 x 0.130 = **~63 recoverable searches** ->
63 x 0.1177 = **~7 incremental purchases** over the logged period — a small absolute number *because the
synthetic dataset is small*, but the formula is what scales to real traffic volume. A production team
should re-run this exact formula with real search volume and a real, experimentally-measured recovery
rate (not the offline number here) before sizing an investment case.

**Note on the two different "recovery rate" numbers in this project**: Phase 10.1 reports recovery rate
computed on the *actual distribution* of historical zero-result queries (13.0%, dominated by
non-recoverable non-product/out-of-catalog queries by design). Phase 16 reports retrieval-quality metrics
on a *held-out, ground-truth-labeled* query sample, where the treatment system reaches 0% zero-result
rate. Both are correct — they answer different questions ("how much of our actual failure backlog gets
fixed" vs. "how good is the retrieval algorithm on answerable queries") — and both should be quoted with
their scope stated, to avoid an inflated business claim.

## 5. Implementation Cost Considerations

| Cost category | Driver | Notes |
|---|---|---|
| Engineering build | NLP pipeline (Phases 4–11) + API (Phase 12) | One-time; largest cost is integrating with existing catalog/search infra |
| Infrastructure | Vector DB hosting (Qdrant), compute for embeddings, Elasticsearch cluster (optional) | Recurring; scales with catalog size and query volume |
| Model maintenance | Retraining FastText intent model, refreshing SymSpell/synonym dictionaries, re-embedding catalog on updates | Recurring; needs an owner and a cadence (e.g. weekly re-index) |
| Monitoring | Prometheus/Grafana hosting | Small, but essential — Phase 14 |
| Human relevance labeling | To validate the rule-based relevance judgments used in Phase 16 | One-time + periodic refresh; currently a stated limitation |

## 6. Risk Matrix

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Over-aggressive query expansion returns irrelevant products | Medium | High (erodes trust) | Controlled expansion only (Phase 6): exact-dictionary match + similarity threshold, never free-form |
| Intent misclassification routes a real product query to "no results" | Low-Medium | High | Class-level precision/recall monitored (Phase 5.1/16.3), not just aggregate accuracy |
| Zero-result recovery masks a real assortment gap (looks "fixed" but isn't) | Medium | Medium | Recovery events are logged (Phase 10) and reviewed by merchandising, not silently declared success |
| Latency regression from the extra NLP steps | Low | Medium | p95 latency tracked continuously (Phase 14); Phase 16 shows treatment adds single-digit ms in this prototype |
| Offline eval doesn't hold up in a live A/B test | Medium | High | Explicitly flagged as the required next step before rollout (Section 8) |
| Synthetic-data-tuned thresholds (e.g. hybrid weights, relevance floor) don't transfer to real data | Medium | Medium | Treated as starting defaults; re-tune on a real, human-labeled sample before production |

## 7. ROI Framework

```
ROI = (Incremental Revenue - Total Implementation & Running Cost) / Total Implementation & Running Cost
```

A defensible business case requires, at minimum:
1. Real search volume and real Zero-Result Rate (Phase 3-style measurement on production logs).
2. A live A/B test measuring the *actual* recovery rate and conversion lift of the treatment vs. control
   group (not the offline numbers in this notebook).
3. A fully loaded cost estimate (engineering time, infra, ongoing maintenance) from Section 5.
4. Average Order Value from finance/product analytics.

This project supplies the **method and the formula**, not the inputs — those must come from the real
business before an ROI number is quoted to leadership.

## 8. Recommendations

1. **Ship as a staged rollout, not a big-bang launch**: start with typo correction + intent routing
   (Phases 4–5, lowest risk, immediately measurable) before enabling semantic recovery (Phases 7–10,
   higher complexity).
2. **Run a live A/B test** before claiming any conversion lift — offline Precision@K/NDCG improvements
   (Phase 16) are necessary but not sufficient evidence.
3. **Route `non_product_service_query` traffic to a help/FAQ surface**, not product search — this is a
   customer-experience win independent of search-algorithm quality.
4. **Feed `out_of_catalog_demand` queries to merchandising** as a standing report (already exported in
   Phase 15's Power BI CSVs) — this is free demand-signal the search team is uniquely positioned to surface.
5. **Invest in human relevance labeling** before trusting Phase 16's rule-based ground truth at scale.
6. **Monitor continuously** (Phase 14) — Zero-Result Rate and Recovery Rate should be dashboarded, not
   just measured once at launch.
