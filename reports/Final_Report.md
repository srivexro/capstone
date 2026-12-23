# Dynamic e-commerce search and zero-result query resolution

MBA Business Analytics capstone, final report (Problem Statement 13)

> The product catalog is real: 16,000 products from the Amazon Products Dataset 2023 (US). Search and click logs
> are simulated from that catalog, because no shop publishes its own. Every business figure built on the logs is
> an offline estimate, not a measured result, and is marked "simulated" where it appears.

---

## 1. Executive summary

When shoppers mistype a word, type two words together, use an everyday word the catalog doesn't use, or ask for
something the shop doesn't sell, a basic keyword search shows an empty page or unrelated products, and the sale is
lost. This project builds the search that Problem Statement 13 describes (SymSpell, FastText,
Sentence-Transformers with Qdrant, FastAPI, Docker and Grafana) and tests it against the shop's old keyword search
on 327 held-out queries.

| Measure (test queries) | Old keyword search | New search |
|---|---|---|
| nDCG@10 (best products ranked first, 0 to 1) | 0.55 | 0.86 (gain +0.32, 95% interval 0.27 to 0.37) |
| Precision@10 (useful results in the top 10) | 0.61 | 0.92 |
| Empty pages for products the shop sells | 24.5% | 1.1% |
| Requests for unsold products answered "not sold here" | 40% | 80% |
| Help questions sent to the right help page | 0% | 97% |
| 95th-percentile latency in Docker | not applicable | 24.3 ms (target 30 ms) |

Replayed on the 50,000 logged searches with a calibrated click model, the new search raises click-through from
57.8% to 69.0%, lowers bounce from 42.2% to 31.0% and raises conversion per search from 9.6% to 12.0% (simulated).
The team assumes only 10%, 25% or 50% of that gain would appear in a live test. On that basis the project pays
back in 2.6, 0.6 or 0.2 months. In the Base case it breaks even within 12 months if conversion rises by just
0.06 percentage points, about 1/40 of the simulated gain.

## 2. Introduction

A shopper who searches has already decided to look for something, so search is where a shop captures most of
its intent to buy. Every part of the system is tied to a business measure, tested on its own and in combination,
and the combined effect is converted into clicks, purchases and return on investment.

## 3. Business problem

Problem Statement 13 says online stores lose up to 15% of sales to empty and irrelevant search results caused by
typos, everyday wording and gaps in meaning. In the simulated search log, the old keyword search showed an empty
page for 16.2% of the 50,000 searches; 57.8% of searches got a click and 9.6% ended in a purchase.

The 8,090 empty searches have different causes and therefore different owners:

| Cause | Share of empty searches | Example | Owner |
|---|---|---|---|
| Spelling mistake | 54% | "wathc", "headphnes" | search team |
| Help question typed into product search | 18% | "track my order" | customer service and search |
| Words typed together | 12% | "wirelessearbuds" | search team |
| Product the shop doesn't sell | 10% | "lawn mower", "graphics card" | buying team |
| Everyday word the catalog doesn't use | 3% | "billfold", "wellies" | search team |
| Combination of filters too narrow | 2% | "ivory toy" | search team |

About 70% of the empty pages are search problems. Showing products for the other two causes would be a false fix:
a help question needs the help page, and an unsold product needs an honest answer.

## 4. Research questions and objectives

- **RQ1.** Can open-source query understanding and hybrid retrieval remove most empty pages for products the shop
  sells, while still giving an honest answer for products it doesn't sell?
- **RQ2.** How much does ranking improve, and which part of the search is responsible for how much of it?
- **RQ3.** Does the gain pay for the system, and what is the smallest conversion lift that would?

Objectives:

1. Measure the zero-result problem and its causes (notebook Phase 3).
2. Build each part of the search and test it on its own (Phases 4 to 11).
3. Deliver it as a monitored web service that answers within 30 ms (Phases 12 to 15).
4. Test it against the old search with an independent judge, ablations and significance tests, and translate the
   result into business measures and ROI (Phases 16 and 17).

## 5. Industry context and literature

Modern shop search combines keyword matching (BM25, precise on brand and model names) with meaning-based
retrieval (bi-encoders such as DPR and Sentence-Transformers, which handle different wording). Query
understanding comes first: spelling correction, deciding what kind of search it is, and extracting attributes such
as brand and price. Ranking that weighs business signals such as stock and popularity comes last. Offline
evaluation uses graded relevance (nDCG), and click models link ranking quality to shopper behaviour. This project
implements that design at capstone scale.

Three findings from published work shaped the design. Large platforms fix misspelled and null queries with models
trained on huge query logs (Kakkar et al., 2023; Li et al., 2022; Peng et al., 2024), which a mid-size shop doesn't
have. On product search benchmarks, keyword and meaning-based retrieval combined beat keyword search, while
meaning-based retrieval alone doesn't (Necula & Sireteanu, 2026). And business studies of AI talk about value in
general terms without carrying one search change through to payback (Enholm et al., 2022). The gap this project
fills is a complete, open-source pipeline tested part by part, with honest empty pages counted as correct, and
priced through a break-even bar.

## 6. Data

Details of every field are in `reports/DATA_DICTIONARY.md`.

- **Catalog** (`data/products.csv`, real). Of 1,426,337 Amazon US listings in 248 categories, the team kept 16
  everyday categories (182,234 listings), removed listings with no price, titles under three words, non-English
  titles, duplicate titles and extreme prices (168,661 left), and drew a random sample of 1,000 per category:
  16,000 products. Brand and colour are read from titles, a short description is written from each product's
  attributes, and stock status is simulated.
- **Search and click logs** (simulated, `data/generate_search_logs.py`). 50,000 searches in 26,161 visits over 90
  days (4,649 different queries) and 48,645 product clicks. Queries are built from the real catalog and include
  typos, words typed together, everyday words, unsold products and help questions. Each search was really run
  through the old keyword search, so the logged result counts are computed, not assumed. Clicks follow a
  position-based click model.
- **Training and test data**: 6,374 labelled queries for the intent model, 410 misspellings for spelling
  correction, a 54-pair synonym list, and 651 evaluation queries split 50/50 into dev and test.

## 7. Method

- **One code base.** The notebook, the API, the dashboard and the evaluation all use `app/search_engine.py`, so
  the system that was tested is the system that is served.
- **Independent judge.** `evaluation/oracle.py` grades each product against what the shopper asked for (2 exactly
  right, 1 partly right, 0 wrong), using only catalog facts. It never looks at either search's output.
- **Second judge.** An AI (Claude) graded the top 5 results of 150 test queries without seeing the automatic
  judge's grades (Section 12.5).
- **Realistic test set.** Every kind of query in the log, plus held-out queries that appear in no log or word
  list: new everyday words, new unsold products and new help questions.
- **Dev and test kept apart.** The relevance gate was tuned on the dev half with a rule fixed in advance; every
  reported number comes from the test half.
- **Ablation.** Parts are added one at a time and removed one at a time. Differences are tested with a paired
  bootstrap (2,000 resamples).
- **Business translation.** A click model calibrated to the click-through and conversion seen in the log turns
  ranking quality into business measures on the logged traffic.

## 8. System architecture

![System architecture](../docs/architecture.png)

```
Ingestion             Processing and models                       Serving              Users and monitoring
---------             ---------------------                       -------              --------------------
Amazon catalog  -->   cleaning --> embeddings (Sentence-Transformers) --> Qdrant
search logs     -->   SymSpell dictionary, synonym list             |
labelled queries -->  FastText intent model                         v
                                                               FastAPI /search  -->  Streamlit dashboard
                                                                     |          -->  Prometheus --> Grafana
offline evaluation (judge, click model, ROI) --> outputs/*.csv -------------------->  Streamlit dashboard

One request:
query --> clean up --> fix spelling and split words (SymSpell) --> kind of search (FastText + rules)
      --> help question? send to the help page
      --> filters: brand, colour, gender, price
      --> find candidates: Qdrant (meaning) + BM25 with synonyms (keywords), score = 0.6 x meaning + 0.4 x keywords
      --> relevance gate (similarity 0.55, keyword coverage 0.67)
      --> nothing left? relax price, then colour, brand, gender; else answer "not sold here"
      --> rank: 0.70 x relevance + 0.15 x in stock + 0.15 x popularity
      --> JSON answer with corrections, intent, filters, recovery steps and the reason for an empty page
```

`docker compose -f docker/docker-compose.yml --profile monitoring up --build` starts the API, the Qdrant server,
the Streamlit dashboard, Prometheus and a ready-made Grafana dashboard.

## 9. Exploratory analysis

Full charts are in notebook Phase 3.

- **Cheap, well-rated products sell most.** Products under $10 rated 4.5 or more sell about 680 units a month on average;
  products over $100 rated below 4.0 sell about 3.
- **Discounts go with sales.** Products more than 40% off average about 520 units a month against about 210 with
  no discount. This is a correlation: sellers may discount what already sells.
- **Best sellers are rare and strong.** 1.3% of products carry the badge and sell about 11 times more than the rest.
- **Brands are rarely in fashion titles.** A brand was found in the title of 45% of headphones but 3% or less of
  clothing and shoes; 82% of products have no detectable brand.
- **A long tail of queries.** The top 1% of queries (46) make up 35% of searches, and 1,579 queries were searched
  only once, so hand-fixing popular queries is not enough.
- **Traffic** peaks in the evening and is about 15% higher at weekends.

## 10. Language and machine-learning methods

- **Spelling correction (SymSpell).** Dictionary built from the catalog, edit distance up to 2, word segmentation
  for words typed together. Common English words are never changed ("crib" stays "crib"). 95.1% of 410
  misspellings corrected; most misses are brand names and typos that are real words.
- **Kind of search (FastText).** Five classes: product, brand, product with colour or gender, price limit, and
  customer-service question. The model sees the brand replaced by a placeholder so it learns patterns, not brand
  names. Accuracy 98.3%, macro F1 0.93 on 1,275 test queries. Help questions are the weak class for the model
  alone (6 of 11), so a rule layer catches them; the full pipeline routes 97% of help questions.
- **Filters.** Brand (learned from the first words of titles), colour, gender and price phrases ("under 30",
  "between 50 and 100") become hard filters.
- **Synonyms.** A checked list of 54 everyday words and their catalog words ("rucksack" to "backpack").
- **Embeddings.** `multi-qa-MiniLM-L6-cos-v1`, a DPR-style bi-encoder producing 384 numbers per text. Queries are
  embedded without their filter words, so "black" doesn't pull in black products of the wrong kind.

## 11. Search engine

- **Meaning-based search** in Qdrant with the filters applied inside the search (server mode in Docker; the same
  exact search in NumPy when no server runs).
- **Keyword search**: BM25 plus keyword coverage, with synonyms. A keyword match must hit what the product is, so
  "iphone" doesn't return screen protectors. The rule doesn't cover matches by meaning: "laptop" still shows laptop
  stands and backpacks, although the shop sells no laptops.
- **Fusion**: 0.6 x meaning + 0.4 x keywords.
- **Relevance gate**: similarity 0.55 and keyword coverage 0.67, tuned on the dev half.
- **Recovery**: relax filters one at a time (price first, preferring the nearest prices); otherwise answer "not
  sold here" and log the query as unmet demand.
- **Ranking**: 0.70 x relevance + 0.15 x in stock + 0.15 x popularity. Popularity combines units bought last
  month (50%), reviews (30%) and star rating (20%), ranked within each category.

## 12. Evaluation (offline, test half, 327 queries)

### 12.1 Adding and removing parts

| System | P@10 | R@10 | MRR | nDCG@10 | Answerable but empty | Unsold, honest empty | Help routed | p95 ms (laptop) |
|---|---|---|---|---|---|---|---|---|
| Old keyword search (every word must match) | 0.610 | 0.517 | 0.693 | 0.547 | 24.5% | 40% | 0% | 1.6 |
| Keyword core (any word, ranked by coverage) | 0.735 | 0.735 | 0.814 | 0.701 | 9.5% | 8% | 0% | 5.9 |
| + spelling correction | 0.858 | 0.862 | 0.938 | 0.836 | 0.7% | 8% | 0% | 3.9 |
| + intent and filters | 0.868 | 0.798 | 0.938 | 0.850 | 0.7% | 8% | 97% | 4.3 |
| + synonyms | 0.881 | 0.822 | 0.942 | 0.868 | 0.0% | 8% | 97% | 4.2 |
| + meaning-based search | 0.852 | 0.835 | 0.960 | 0.872 | 0.0% | 0% | 97% | 24.7 |
| + relevance gate and relaxation | 0.923 | 0.817 | 0.950 | 0.868 | 1.1% | 80% | 97% | 23.3 |
| New search (full, with popularity) | 0.920 | 0.813 | 0.955 | 0.864 | 1.1% | 80% | 97% | 24.4 |
| Full, TF-IDF embeddings instead | 0.890 | 0.810 | 0.932 | 0.844 | 0.0% | 8% | 97% | 52.8 |

Removing one part from the full search (nDCG@10, full = 0.864): without spelling correction 0.693, without filters
0.782, without synonyms 0.826, without the relevance gate 0.864, without popularity 0.868, without meaning-based
search 0.871. Laptop latencies vary with background load (24.4 ms at p95 for the full search in the latest run); the Docker
figure of 24.3 ms measures the running service and is the one reported.

### 12.2 By kind of query (nDCG@10, or share answered correctly)

| Kind of query | n | Old search | Full, TF-IDF | Full, no meaning search | Full |
|---|---|---|---|---|---|
| product type | 20 | 0.84 | 0.92 | 1.00 | 0.97 |
| type with gender | 20 | 0.62 | 0.88 | 0.99 | 0.97 |
| type with price limit | 20 | 0.71 | 0.84 | 0.94 | 0.90 |
| several filters | 20 | 0.58 | 0.82 | 0.83 | 0.80 |
| typo | 40 | 0.00 | 0.94 | 0.89 | 0.91 |
| words typed together | 20 | 0.00 | 0.94 | 0.93 | 0.92 |
| known synonym | 26 | 0.30 | 0.65 | 0.83 | 0.77 |
| unseen synonym | 8 | 0.17 | 0.29 | 0.05 | 0.17 |
| unsold product (share answered "not sold here") | 20 | 35% | 5% | 100% | 75% |
| unsold, unseen | 5 | 60% | 20% | 100% | 100% |
| help question (share routed) | 21 | 0% | 100% | 100% | 100% |
| help question, unseen | 8 | 0% | 88% | 88% | 88% |

The other kinds (longer phrase, category, type with colour, brand, brand with type) score between 0.79 and 1.00
for both searches; the full table is `outputs/eval_by_family.csv`.

### 12.3 Significance (paired bootstrap, 2,000 resamples of the 273 product queries, two-sided)

- New search against the old one: nDCG +0.317 (95% interval 0.272 to 0.368), MRR +0.262 (0.212 to 0.318),
  Precision@10 +0.309 (0.260 to 0.362); p < 0.001 for all three.
- Sentence-Transformers against TF-IDF embeddings: nDCG +0.020 (−0.003 to 0.042, p = 0.09, not
  significant), Precision@10 +0.030 (0.003 to 0.057, p = 0.03).
- Meaning-based search on against off: nDCG −0.007 (−0.019 to 0.007, not significant), MRR +0.019 (0.006 to
  0.035).

### 12.4 Reading the results

- **Spelling correction is the biggest lever.** Removing it costs 0.17 nDCG. Most failed searches were typing
  problems, not problems of meaning.
- **Filters** add precision: "under 40" and "for women" become conditions instead of words to match.
- **Meaning-based search** doesn't raise nDCG on this attribute-based judge, but it cuts empty pages for
  products the shop sells (2.6% to 1.1%) and finds products for wording outside the synonym list.
- **The relevance gate** costs almost no nDCG and turns requests for unsold products into honest answers (0% to
  80%). Without it, every such request showed products.
- **Popularity** shows no offline gain because the judge doesn't reward popular products. It stays at 15% weight
  until a live test can measure it.
- **Weak spots**: unseen everyday words (nDCG 0.17 on 8 queries) and unsold products that share a word with
  something the shop sells (75% caught). Both negative sets are small (25 unsold products and 29 help questions
  in the test half), so those rates carry wide uncertainty.

### 12.5 Checking the judge

An AI (Claude) graded 540 products (top 5 results of 117 test queries that returned products) and 33 empty pages,
in three sets of 50 queries by kind of query. Agreement with the automatic judge: 94% on relevant or not
(Cohen's kappa 0.59), 81% on the exact grade (kappa 0.32). Kappa is held down because almost every result is
relevant, so two judges often agree by chance. The AI accepted 88% of the empty pages as the right answer. Most
disagreements are words with the wrong meaning that the automatic judge accepts, such as a VR headset for "blue
headset" or an AirPods case for "phone case". Offline precision is therefore slightly too high. Every disagreement
is listed in `docs/label_check/disagreements.md`. These labels came from an AI, not from people.

### 12.6 Each part, mapped to a business measure

| Part | Measure | Result | Test size | Business measure it moves |
|---|---|---|---|---|
| SymSpell spelling correction | accuracy | 95.1% | 410 | empty pages on typo queries, conversion |
| FastText intent | macro F1 / accuracy | 0.93 / 98.3% | 1,275 | help questions answered, filter precision |
| Retrieval and ranking | nDCG@10 / Precision@10 | 0.86 / 0.92 | 273 | click-through, conversion, bounce |
| Relevance gate | unsold products answered honestly | 80% | 25 | trust, demand list for buyers |
| Help routing | routed to the right help page | 97% | 29 | support contacts avoided |
| Whole service | p95 latency in Docker | 24.3 ms | 600 searches | page speed |

Of the 8,090 searches that showed nothing with the old search, the new search answers 69.7% with relevant
products, sends 18.1% to the help page and answers 7.6% with "not sold here"; 4.6% still end badly
(`outputs/zero_result_recovery_log.csv`).

### 12.7 Why a result ranks where it does

Every product's score is a weighted sum, so it can be split into its parts: 0.7 × 0.6 × meaning similarity,
0.7 × 0.4 × keyword score, 0.15 for being in stock and 0.15 × popularity. For "wireles headphnes" (corrected to
"wireless headphones") the meaning and keyword parts carry the top five results and popularity separates near
ties. For "running shoes for women under 60" the filters do most of the work and popularity orders products that
already meet both. For "billfold" the keyword part comes only from the synonym "wallet" and meaning scores are low,
which flags this kind of query as fragile. The dashboard's detailed view shows each result's relevance and score.

## 13. Business impact

The click model was calibrated so that the old search, replayed on the logged queries, reproduces the logged
click-through (57.8%) and conversion (9.6%). The same model then scores the new search's results for the same
queries (simulated):

| Measure | Old search | New search | Change |
|---|---|---|---|
| Click-through (searches with a click) | 57.8% | 69.0% | +11.2 pp |
| Bounce | 42.2% | 31.0% | −11.2 pp |
| Conversion per search | 9.60% | 11.97% | +2.37 pp (+25%) |
| Empty pages for products the shop sells | 11.6% | 0.4% | −11.2 pp |
| Unrelated products shown | 4.2% | 0.8% | −3.3 pp |
| Honest "not sold here" / help redirect | 4.6% / 0% | 5.0% / 3.0% | intended |

The total zero-result rate falls from 16.2% to 8.3%. It doesn't fall to zero, by design: help questions go to the
help page and unsold products get an honest answer instead of unrelated products. ROI, break-even and the risk matrix
(likelihood against impact, with the control and the evidence for each risk) are in
`reports/MBA_Business_Analysis.md`.

## 14. Dashboards

- **Streamlit** (`frontend/`), for business users: Overview, Try it (old and new search side by side), Money (with
  a payback calculator), Quality, Missed searches (with the unmet-demand list) and Under the hood. Every page
  starts in plain language; a "Detailed view" switch adds the technical charts.
- **Grafana** (`docker/grafana/`), for operations, set up automatically: searches per second, zero-result rate by
  reason, recovered searches, latency against the 30 ms target, the mix of search kinds and the error rate.

## 15. Limitations

1. Shopper behaviour is simulated. The catalog and both searches' results are real computations; the clicks and
   purchases are a model, so absolute business figures are estimates.
2. Relevance comes from catalog attributes, not from people. It can accept a word with the wrong meaning and can't
   judge taste or quality (Section 12.5).
3. The click model is calibrated to two overall rates, not fitted to session-level behaviour.
4. The sets of unsold products (25) and help questions (29) in the test half are small.
5. Offline only: no live A/B test. The ROI depends on assumed traffic, margin and the share of the gain that is
   real (see the sensitivity analysis in the business analysis).
6. 82% of products have no brand in their title, so brand filters help only in some categories. Stock status is
   simulated.
7. The 30 ms target is met on a laptop CPU in performance mode (24.3 ms in Docker). Slower settings use up that
   margin: an earlier version took 29.2 ms in performance mode and 35 to 36 ms in the laptop's quiet mode.

## 16. Recommendations

See `reports/MBA_Business_Analysis.md` Section 8. In short: roll out spelling correction and filters first, run
a live A/B test with the break-even lift as the bar, send help questions to the help pages, give the buying team a
weekly unmet-demand report, grow the synonym list from the empty-search log, and get human relevance labels before
the full rollout.

## 17. Conclusion

The project delivers the system named in Problem Statement 13 as one code base, used by the notebook, the API,
the dashboard and the evaluation. On held-out test queries it raises nDCG@10 from 0.55 to 0.86 and cuts empty
pages for products the shop sells from 24.5% to 1.1%. It also stops showing unrelated products for things the shop
doesn't sell, sends help questions to the help pages, and answers within the 30 ms target. Through a calibrated
click model it raises simulated conversion per search by about a quarter, and it pays back even if only a small
part of that gain holds up in a live test.

## 18. References

APA 7th edition. The full list of 45 works used for the literature review is in the final report.

- Cohen, J. (1960). A coefficient of agreement for nominal scales. *Educational and Psychological Measurement,
  20*(1), 37–46. https://doi.org/10.1177/001316446002000104
- Craswell, N., Zoeter, O., Taylor, M., & Ramsey, B. (2008). An experimental comparison of click position-bias
  models. In *Proceedings of the International Conference on Web Search and Data Mining* (pp. 87–94). ACM.
  https://doi.org/10.1145/1341531.1341545
- Enholm, I. M., Papagiannidis, E., Mikalef, P., & Krogstie, J. (2022). Artificial intelligence and business value:
  A literature review. *Information Systems Frontiers, 24*(5), 1709–1734. https://doi.org/10.1007/s10796-021-10186-w
- Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on
  Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418
- Joulin, A., Grave, E., Bojanowski, P., & Mikolov, T. (2017). Bag of tricks for efficient text classification. In
  *Proceedings of EACL 2017, Volume 2* (pp. 427–431). https://doi.org/10.18653/v1/E17-2068
- Kakkar, V., Sharma, C., Pande, M., & Kumar, S. (2023). Search query spell correction with weak supervision in
  e-commerce. In *Proceedings of ACL 2023, Industry Track* (pp. 687–694). https://doi.org/10.18653/v1/2023.acl-industry.66
- Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense passage
  retrieval for open-domain question answering. In *Proceedings of EMNLP 2020* (pp. 6769–6781).
  https://doi.org/10.18653/v1/2020.emnlp-main.550
- Li, S., Lv, F., Jin, T., Li, G., Zheng, Y., Zhuang, T., Liu, Q., Zeng, X., Kwok, J., & Ma, Q. (2022). Query
  rewriting in TaoBao search. In *Proceedings of CIKM 2022* (pp. 3262–3271). https://doi.org/10.1145/3511808.3557068
- Malkov, Y. A., & Yashunin, D. A. (2020). Efficient and robust approximate nearest neighbor search using
  hierarchical navigable small world graphs. *IEEE Transactions on Pattern Analysis and Machine Intelligence,
  42*(4), 824–836. https://doi.org/10.1109/tpami.2018.2889473
- Necula, S., & Sireteanu, N. (2026). AI-based semantic search improves e-commerce product search more consistently
  when augmenting keyword matching than when replacing it. *Scientific Reports, 16*(1), 39809.
  https://doi.org/10.1038/s41598-026-72778-3
- Peng, W., Li, G., Jiang, Y., Wang, Z., Ou, D., Zeng, X., Xu, D., Xu, T., & Chen, E. (2024). Large language model
  based long-tail query rewriting in Taobao search. In *Companion Proceedings of the ACM Web Conference 2024*
  (pp. 20–28). https://doi.org/10.1145/3589335.3648298
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using siamese BERT-networks. In
  *Proceedings of EMNLP-IJCNLP 2019* (pp. 3980–3990). https://doi.org/10.18653/v1/D19-1410
- Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and
  Trends in Information Retrieval, 4*(1–2), 1–174. https://doi.org/10.1561/1500000019
- Data and software: Amazon Products Dataset 2023 (US), asaniczka, Kaggle, ODC-By licence; SymSpell (Garbe);
  `sentence-transformers/multi-qa-MiniLM-L6-cos-v1`; documentation of Qdrant, FastAPI, Prometheus, Grafana and
  Streamlit.

## 19. Appendix

- `notebooks/Capstone_Full_Pipeline.ipynb`: Phases 1 to 17, run end to end without errors.
- `app/main.py`, `app/search_engine.py`: the search service; `app/legacy_search.py`: the old keyword search;
  `app/search_engine_elasticsearch.py`: optional Elasticsearch keyword index.
- `data/prepare_catalog.py`, `data/generate_search_logs.py`: the catalog and the simulated logs (fixed seeds).
- `evaluation/`: judge, test-set builder, gate tuning, evaluation runner, click model and ROI, label check.
- `frontend/`: the Streamlit dashboard. `docker/`: Dockerfiles, compose stack, Prometheus and Grafana.
- `tests/`: 102 automated tests. `docs/API.md`: API reference.
- `outputs/`: every chart and table referred to in this report.
