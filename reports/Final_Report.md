# Dynamic E-Commerce Search & Zero-Result Query Resolution System
## MBA Business Analytics Capstone — Final Report (Problem Statement 13)

> All data is synthetic and all results are offline/simulated (labelled **SIMULATED** throughout). They
> demonstrate the method and its expected direction of impact, not a measured business outcome.

---

## 1. Executive Summary
Shoppers who mistype, glue words together, use colloquial terms or ask for something the store does not sell
end up on **zero-result or irrelevant result pages**, a direct loss of demand. This project builds the search
stack Problem Statement 13 specifies (SymSpell, FastText, Sentence-Transformers dense retrieval, Qdrant, FastAPI,
Docker, Grafana) and evaluates it against the legacy keyword engine on an **independent, labelled test set**.

Key results (SIMULATED, test split, 495 queries):

| | Legacy keyword search | New pipeline |
|---|---|---|
| nDCG@10 | 0.585 | **0.879** (+0.29, 95% CI 0.26–0.33) |
| Precision@10 | 0.40 | **0.81** |
| Best result is an exact match | 54.6% | **89.1%** |
| Glued-word queries ("nikemen"), nDCG@10 | 0.10 | **0.89** |
| Help questions routed to help pages | 0% | **100%** |
| p95 latency (Docker + Qdrant server) | – | **29.4 ms** (target 30 ms) |

Replayed on historical traffic with a calibrated click model: **CTR 66.1% → 72.1%, bounce 33.9% → 27.9%,
conversion per search 11.8% → 14.0%** (SIMULATED). Under deliberately cautious assumptions (2M searches/month,
only 10–50% of the offline lift realised), the project pays back in **0.2–2.4 months**. It breaks even within
12 months if the live conversion lift is just **0.05–0.08 percentage points**, about 3% of the offline estimate.

## 2. Introduction
E-commerce search is the highest-intent surface on a shopping site: a shopper who searches has already decided
to look for something. This capstone treats search quality as a measurable business asset. Every technical
component is tied to a KPI, measured in isolation (ablation), and the combined effect is translated into
conversion, bounce rate and ROI.

## 3. Business Problem
The platform loses sales to zero-result and irrelevant searches caused by typos, colloquial terms and semantic
gaps (brief: up to 15% of potential sales). Phase 3 EDA of the historical log found a **7.75% zero-result rate**,
33.9% bounce and 11.8% conversion per search. Zero-result volume splits into three causes with different owners:
fixable typos/vocabulary gaps (search team), help questions typed into product search (CX routing), and
genuine assortment gaps (merchandising). See `reports/MBA_Business_Analysis.md` Sections 1–3.

## 4. Objectives
1. Quantify the zero-result problem and its causes (Phase 3).
2. Build each pipeline component and validate it in isolation (Phases 4–11).
3. Ship it as a deployable, monitored service meeting the sub-30 ms target (Phases 12–14).
4. Evaluate against the legacy engine with independent labels, ablations and significance tests, and translate
   the result into business KPIs and ROI (Phase 16–17).

## 5. Literature / Industry Context
Modern e-commerce search combines **lexical matching** (BM25: precise on brand/model terms) with **dense
retrieval** (bi-encoders such as DPR / Sentence-Transformers: robust to wording differences), preceded by query
understanding (spelling correction, intent classification, attribute extraction) and followed by business-aware
ranking. Offline evaluation uses graded relevance (nDCG); click models (position-based / cascade) link ranking
quality to user behaviour. This project implements that architecture at capstone scale.

## 6. Dataset & Variables
All synthetic and seeded (`reports/DATA_DICTIONARY.md`):
- **products.csv**: 743 rows (524 after cleaning: duplicates, invalid prices, missing brands/colours fixed).
- **search_logs.csv**: 6,285 searches after cleaning, with result count, click and purchase flags.
- **click_logs.csv (v2)**: 6,797 clicks. The original generator assigned clicks to *random* products, so only
  2.5% landed on a relevant product. `data/generate_click_logs.py` regenerates them with a position-based click
  model over what the legacy engine showed: 81% relevant. Search-level KPIs are unchanged.
- **query_intent_labels.csv**, **synonym_dictionary.csv**, **typo_test_set.csv**: component training/test data.
- **eval_queries.csv**: 971 labelled evaluation queries (Section 12), 50/50 dev/test split.

## 7. Methodology
- **One code base**: the notebook imports `app/search_engine.py`, the same module the API serves, so the
  evaluated system *is* the deployed system.
- **Independent ground truth**: relevance is computed from catalog attributes (brand, type, colour, gender,
  price) by `evaluation/oracle.py`, never by the system under test. Grades: 2 exact, 1 substitute, 0 irrelevant.
- **Realistic test set**: 8 query families × 6 perturbations (clean, typo, glued, dictionary synonym, held-out
  synonym, brand alias) + out-of-catalog and help-question negatives. Only 6.9% overlap with training logs.
- **Dev/test discipline**: the only tuned parameter (semantic gate threshold) is chosen on dev with a rule fixed
  in advance; every reported number comes from test.
- **Ablation**: components added one at a time and removed one at a time; paired-bootstrap 95% CIs.
- **Business translation**: a click model calibrated to the observed historical CTR and conversion converts
  ranking quality into KPIs on the historical traffic mix.

## 8. System Architecture
```
 Ingestion            Processing / Modeling                                   Serving            Monitoring / BI
 ---------            ---------------------                                   -------            ---------------
 products.csv  -->  catalog cleaning --> embeddings (Sentence-Transformers) --> Qdrant (vectors + payload)
 search_logs   -->  SymSpell dictionary (catalog + clean log vocabulary)
 click_logs    -->  purchase-rate signal (Bayesian-smoothed)
 intent labels -->  FastText intent model (quantized .ftz)
                                                                            FastAPI /search
 query --> normalize --> SymSpell correct/segment --> intent (FastText + rules) --+--> help redirect
                                                                                  |
          --> constraints (brand/colour/gender/price, aliases) as filters ------- +
          --> hybrid retrieval: Qdrant dense  +  BM25/coverage with synonyms
          --> relevance gate (cosine >= 0.35 or lexical head-noun match)
          --> recovery: relax price -> colour -> brand -> gender | else "out_of_catalog"
          --> rank: 0.7 relevance + 0.15 in-stock + 0.15 purchase rate
          --> JSON (products + corrections, intent, filters, recovery steps, reason)  --> Prometheus --> Grafana
                                                                                       evaluation/ --> Power BI CSVs
```
Deployment: `docker compose -f docker/docker-compose.yml --profile monitoring up --build` starts the API (CPU
PyTorch, embedding model baked into the image), Qdrant v1.20 over gRPC, Prometheus and a pre-provisioned Grafana dashboard.

## 9. EDA
Baseline (Phase 3): zero-result rate 7.75%, CTR 66.1%, conversion 11.8%, bounce 33.9%. The most frequent
zero-result queries are help questions ("delivery charges", "return policy"), out-of-catalog products
("washing machine 9kg", "iphone 20", "ps7 console") and typo/glued queries ("nikemen", "laptot under …").
Charts: `outputs/eda_*.png`.

## 10. NLP / ML Methods
- **Typo correction (SymSpell)**: catalog + clean query-log dictionary; length-aware edit distance; brand-glue and
  word segmentation. **96.3%** on the labelled typo set (was 91.5%); the 3 misses are ambiguous brand pairs.
- **Intent (FastText)**: supervised, word bigrams, quantized from 400 MB to 1.8 MB with unchanged **96.8%** test
  accuracy; rule overrides because the training set has only 8 help-question examples. Help questions routed: 100%.
- **Constraint extraction**: brand (incl. multi-word and aliases like "iphone" → Apple), colour, gender, price
  ("under 3k", "between 10k and 20k") applied as hard filters.
- **Query expansion**: controlled dictionary synonyms on the lexical side only.
- **Embeddings**: `multi-qa-MiniLM-L6-cos-v1` (DPR-style bi-encoder, 384-d). Queries are embedded without their
  filter words so constraints do not distort similarity.

## 11. Search Engine
- **Vector**: Qdrant with payload filters (server mode) or NumPy filtering (embedded mode).
- **Keyword**: BM25 + coverage; a lexical match must hit the query's head noun ("electric *scooter*" ≠ kettle).
- **Fusion**: `0.6 × cosine + 0.4 × keyword`, cosine kept raw so weak matches are not inflated.
- **Relevance gate**: threshold 0.35, tuned on dev (`outputs/threshold_tuning_dev.png`).
- **Recovery**: constraint relaxation with nearest-price ordering, otherwise an explicit `out_of_catalog` answer.
- **Ranking**: `0.7 × relevance + 0.15 × in-stock + 0.15 × smoothed purchase rate`.

## 12. Evaluation (SIMULATED / OFFLINE, test split, 495 queries)

### 12.1 Ablation
| System | P@10 | R@10 | MRR | nDCG@10 | Answerable → empty | Out-of-catalog → empty | Help routed | p95 ms |
|---|---|---|---|---|---|---|---|---|
| Legacy keyword (BM25, any word) | 0.402 | 0.577 | 0.641 | 0.585 | 21.1% | 64.7% | 0% | 1.0 |
| Lexical core | 0.395 | 0.567 | 0.624 | 0.562 | 22.8% | 70.6% | 0% | 3.8 |
| + Spelling (SymSpell) | 0.531 | 0.759 | 0.867 | 0.790 | 5.8% | 58.8% | 0% | 3.9 |
| + Intent & filters (FastText) | 0.815 | 0.748 | 0.869 | 0.812 | 10.0% | 70.6% | 100% | 4.0 |
| + Synonyms | 0.824 | 0.797 | 0.888 | 0.839 | 8.1% | 64.7% | 100% | 4.0 |
| + Dense retrieval (Qdrant) | 0.703 | 0.909 | 0.957 | 0.916 | 0.0% | 0.0% | 100% | 17.8 |
| + Relevance gate & relaxation | 0.812 | 0.848 | 0.932 | 0.885 | 3.4% | 64.7% | 100% | 17.8 |
| **Full pipeline** | **0.806** | **0.840** | **0.927** | **0.879** | **3.4%** | **64.7%** | **100%** | **17.8** |
| Full, TF-IDF/LSA embeddings instead | 0.838 | 0.779 | 0.890 | 0.840 | 8.1% | 64.7% | 100% | 6.9 |

Leave-one-out nDCG@10 (full = 0.879): without spelling 0.663, without filters 0.823, without dense retrieval
0.811, without synonyms 0.870, without the purchase-rate signal 0.885.

### 12.2 By query type (nDCG@10)
| Perturbation | Legacy | Full, TF-IDF | Full, no dense | **Full** | n |
|---|---|---|---|---|---|
| clean | 0.885 | 0.925 | 0.898 | **0.946** | 171 |
| typo | 0.526 | 0.891 | 0.858 | **0.901** | 164 |
| glued words | 0.101 | 0.825 | 0.824 | **0.890** | 67 |
| dictionary synonym | 0.529 | 0.915 | 0.933 | **0.929** | 20 |
| held-out synonym | 0.435 | 0.290 | 0.197 | **0.480** | 43 |
| brand alias ("iphone") | 0.223 | 0.961 | 0.961 | **0.988** | 4 |

### 12.3 Significance (paired bootstrap, 2,000 resamples)
Full vs. legacy: nDCG +0.294 [0.259, 0.332]; MRR +0.287 [0.248, 0.328]; P@10 +0.404 [0.368, 0.439].
Sentence-Transformers vs. TF-IDF/LSA: nDCG +0.039 [0.024, 0.055]. Dense retrieval on vs. off: nDCG +0.068 [0.051, 0.087].

### 12.4 Reading the results
- **Spelling correction is the biggest single lever** (+0.23 nDCG). Most failed searches were typing problems, not semantic ones.
- **Filters double precision** (0.53 → 0.82): "under 3000" and "for women" are now constraints, not keywords.
- **Dense retrieval adds +0.07 nDCG** and is the only component that helps on unseen wording, but it is also what
  would return *something* for every query. The **relevance gate** gives up 0.03 nDCG so that out-of-catalog
  queries get honest empty pages instead of irrelevant products.
- **Sentence-Transformers beat TF-IDF/LSA** on nDCG and recall (significant), most clearly on held-out synonyms.
- **Purchase-rate signal**: no measurable gain on attribute-based labels (−0.006 nDCG). Kept at 15% weight
  pending a live test, where its real value (popularity among relevant items) can be observed.
- **Weak spots**: held-out colloquial words (0.48 nDCG) and out-of-catalog detection on test (65%; 82% on dev),
  with only 17 negatives per split.

### 12.5 Components
SymSpell 96.3% (82 typos) · FastText 96.8% (94 queries) · help routing 100% (9 test queries) ·
historical zero-result volume now answered with products 34.5%, routed to help 34%, honest out-of-catalog 31%
(`outputs/zero_result_recovery_log.csv`) · latency p95 17.8 ms in-process, 29.4 ms on Docker + Qdrant server.

## 13. Business Impact
Calibrated click model on the historical traffic mix (SIMULATED; the legacy engine reproduces the observed 66.1% CTR and 11.8% conversion):

| KPI | Legacy | New pipeline | Change |
|---|---|---|---|
| CTR (searches with a click) | 66.1% | 72.1% | +6.0 pp |
| Bounce rate | 33.9% | 27.9% | −6.0 pp |
| Conversion per search | 11.77% | 13.98% | +2.21 pp (+18.8%) |
| Zero results on answerable queries | 2.70% | 2.07% | −0.6 pp |
| Irrelevant results shown for unanswerable queries | 4.90% | 3.17% | −1.7 pp |
| Honest empty page / help redirect | 5.76% / 0% | 7.49% / 3.58% | by design |

The *total* zero-result rate rises (8.5% → 9.6%) **by design**: help questions are routed and out-of-catalog
requests get an honest answer plus a demand log, instead of a page of unrelated products.
ROI scenarios and break-even analysis: Section 4 and 7 of `reports/MBA_Business_Analysis.md`.

## 14. Dashboard
- **Grafana** (`docker/grafana/`), provisioned automatically: request rate, zero-result rate by reason, recovered
  share, p50/p95 latency against the 30 ms SLO, intent mix, error rate.
- **Power BI** exports (`outputs/powerbi_*.csv`): KPI summary, zero-result analysis, search funnel, query
  performance, model/component evaluation, before/after experiment, business KPIs, ROI scenarios.

## 15. Limitations
1. Synthetic data: KPI levels are illustrative. The method transfers, the absolute numbers do not.
2. Relevance labels are attribute-based, not human-judged; style/quality preferences are not captured.
3. The click model is calibrated to two aggregate rates, not fitted to session-level click data.
4. Small negative sets (17 out-of-catalog, 9 help questions per split): wide uncertainty on those rates.
5. Offline only: no live A/B test. ROI depends on assumed traffic, margin and realisation (see sensitivity analysis).
6. The 30 ms target is met at p95 on the Docker stack with little headroom (29.4 ms on a laptop CPU).
7. The FastText model was trained on a small, imbalanced label set; rules compensate for the help-question class.

## 16. Recommendations
See `reports/MBA_Business_Analysis.md` Section 8: staged rollout starting with spelling and filters, a live A/B
test measuring conversion against the break-even threshold, help-query routing, a merchandising feedback loop on
out-of-catalog demand, human relevance labelling, and continuous monitoring.

## 17. Conclusion
The project delivers the stack named in Problem Statement 13 as one code base, used by the notebook, the API and
the evaluation alike. On an independent test set it raises nDCG@10 from 0.585 to 0.879. It stops showing junk
for products the store does not sell, routes help questions, and stays within the 30 ms latency target. Translated
through a calibrated click model, it raises simulated conversion per search by about 19%, and it pays back even if
only a small fraction of that survives a live test.

## 18. References
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009).
- Garbe, *SymSpell: Symmetric Delete spelling correction* (2012–).
- Joulin et al., *Bag of Tricks for Efficient Text Classification* (FastText), arXiv:1607.01759.
- Karpukhin et al., *Dense Passage Retrieval for Open-Domain Question Answering* (DPR), EMNLP 2020.
- Reimers & Gurevych, *Sentence-BERT*, EMNLP 2019; `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` model card.
- Craswell et al., *An Experimental Comparison of Click Position-Bias Models*, WSDM 2008.
- Järvelin & Kekäläinen, *Cumulated Gain-Based Evaluation of IR Techniques* (nDCG), TOIS 2002.
- Efron & Tibshirani, *An Introduction to the Bootstrap* (1993).
- Qdrant, FastAPI, Prometheus and Grafana documentation.

## 19. Appendix
- `notebooks/Capstone_Full_Pipeline.ipynb`: Phases 1–16, executed end to end with no errors.
- `app/main.py`, `app/search_engine.py`: production service; `app/search_engine_elasticsearch.py`: optional ES backend.
- `evaluation/`: oracle, test-set builder, threshold tuning, evaluation runner, business/ROI model.
- `data/generate_data.py`, `data/generate_click_logs.py`: reproducible synthetic data.
- `docker/`: Dockerfile, compose stack, Prometheus config, Grafana provisioning and dashboard.
- `outputs/`: every chart and CSV referenced in this report.
