# Build plan: rebuilding the capstone on the Amazon US 2023 dataset

**Status**: plan v2, approved; all phases (0–8) done (v2 changes: no Power BI, a derived description field to meet the
"Title, Description, Category" requirement, the 150-query check labelled by AI, F1 reported explicitly)
**Goal**: the same system as today (it already meets every requirement of Problem Statement 13), rebuilt on a
real product catalog. The team ends up with study material so all three members can explain every part in the viva.

---

## 1. Decisions already made

| Topic | Decision |
|---|---|
| Catalog | **Amazon Products Dataset 2023 (US)**, Kaggle, by asaniczka: 1,426,337 products, 248 categories, scraped 2023 |
| Market | No country focus; prices stay in **US dollars**, and the ROI is in dollars too |
| Queries | **English only.** Typos, glued words, synonyms, price phrases ("under 50"), brand / colour / gender filters, and plain-English help questions ("track my order", "return policy"). No Hinglish, no COD questions. |
| Architecture | Kept as built: SymSpell → FastText intent → filters → Sentence-Transformers + Qdrant + BM25 hybrid → relevance gate → relaxation → ranking; FastAPI, Docker, Prometheus/Grafana, Streamlit |
| Dashboards | **Streamlit** is the frontend and the business dashboard, and **Grafana** is the monitoring dashboard. Problem Statement 13 names Grafana, and the academic standards ask for a "Frontend / Dashboard" layer; neither mentions Power BI, so we dropped it. Streamlit and Grafana run in the same Docker stack and read the live API, so nothing has to be exported to files. |
| Description field | PS13 asks for catalog ingestion of **Title, Description, Category**; the dataset has no description. We build a **derived description** per product from its real attributes (category, brand, gender, colour, price band, rating, reviews, best-seller flag), clearly labelled as derived in the data dictionary. |
| Hand-labelled check | **Labelled by AI (me)**: 150 queries in 3 sets of 50, one set per member to own and explain. Disclosed as AI-labelled in the report. |
| Behaviour data | Search and click logs **remain simulated** (no retailer publishes them), generated from the real catalog and labelled as simulated everywhere |
| Way of working | New git branch; `main` (public) stays untouched until the rebuild is finished and checked |

## 2. What the dataset gives us (measured)

| Field | Use in the project |
|---|---|
| `title` | Main searchable text, the embedding input, and the source of brand, colour and gender |
| `category_name` (via `category_id`) | Category filter, product type, gender ("Men's Shoes") |
| `price`, `listPrice` | Price filters, discount % for EDA; 2.3% have price 0 and are dropped |
| `stars`, `reviews` | Quality signal (85–99% of products are rated in most everyday categories) |
| `boughtInLastMonth` | **Real popularity signal**; replaces the simulated purchase rate in ranking |
| `isBestSeller` | EDA and ranking tie-breaker |
| *(missing)* brand, colour, description, stock | Brand and colour extracted from titles; description derived from attributes (see §1); stock simulated (labelled) |

Findings that shape the design:
- **Brands are often left out of fashion titles** ("Men's Paonia Clog"), while electronics usually start with the brand
  (HP 2,251 titles, Dell 1,608, Lenovo 1,551, Logitech 608, LEGO 3,767). Brand filters work where brands exist; everything
  else is "unbranded". The report states this as a data limitation.
- "Apple"/"Samsung" mostly appear as *"compatible with Apple"*. Brand extraction only uses the **first words** of a title,
  so accessories aren't mistaken for Apple products.
- Categories are clean and English, with gender built in ("Men's Shoes", "Women's Clothing").

## 3. Requirement checklist (Problem Statement 13 → where it is delivered)

| Requirement | Delivered by |
|---|---|
| Data: catalog ingestion (Title, Description, Category) + search and click logs | Amazon catalog sample with real title and category, derived description; simulated search/click logs (`data/`) |
| Typo correction: SymSpell | `app/search_engine.py` → notebook Phase 4 |
| Intent classification: FastText | Retrained on the new labels → Phase 5 |
| Vector search: DPR-style dense retrieval, HuggingFace Sentence-Transformers | `multi-qa-MiniLM-L6-cos-v1` → Phase 7 |
| Vector DB: Qdrant | Embedded locally; server in Docker → Phase 8 |
| Deployment: FastAPI, sub-30 ms | `app/main.py`; latency measured on Docker → Phases 12–13 |
| "Integrated with ElasticSearch/Pinecone" | Optional Elasticsearch BM25 service in the Docker stack (`elasticsearch` profile); Qdrant is the vector DB |
| Docker, Grafana | `docker/` stack with a provisioned dashboard → Phases 13–14 |
| Goal: higher search conversion, lower bounce | Before/after conversion, CTR and bounce in the business evaluation |
| Executive summary: financial impact, cost-benefit, ROI, risk matrix | `reports/MBA_Business_Analysis.md`, `reports/Final_Report.md` §1 |
| Architecture diagram: Ingestion → Processing → Modeling → API → Frontend/Dashboard | Report §8 + Streamlit "System" page |
| EDA: business insights from feature interactions and domain variables | Notebook Phase 3 on the real catalog: e.g. price × rating × units bought last month, discount vs. sales, best-seller vs. reviews by category; plus search-log EDA (zero-result reasons, long tail) |
| Model metrics (F1 etc.) mapped to business KPIs | Intent **F1** (macro and per class), typo-correction accuracy, retrieval P@10 / MRR / nDCG, each mapped to a KPI in the KPI tree (Phase 16) |
| Production repo: requirements, Docker, unit tests, API docs | `requirements*.txt`, `docker/`, `tests/`, `docs/API.md` |

## 4. Phases

Every phase ends with something runnable and a checkpoint. **(YOU)** marks where the team's input is needed.

### Phase 0: Setup (½ session)
- New branch `rebuild-amazon-us`.
- Raw files are unzipped from `Downloads\Amazon_Products_2023.zip` (received, 2 files, 376 MB) into `data/raw/`
  (git-ignored); only the sampled catalog (~15k rows, a few MB) is committed.
- `data/raw/README.md`: where to download the dataset, and its licence: **ODC Attribution License (ODC-By)**,
  verified from Kaggle's dataset metadata (use and adaptation allowed with credit to the source).

**Status: done.**

### Phase 1: Catalog (`data/prepare_catalog.py`)
1. Load the products and join the category names.
2. Keep **16 everyday categories** (list below), so search problems are relatable and demonstrable.
3. Clean, logging every rule's effect for the EDA (`data/catalog_cleaning_log.csv`):
   - drop price 0, titles under 3 words, non-English titles and duplicate titles
   - drop prices above the 99.5th percentile of the category
4. Random sample of **1,000 per category: 16,000 products**. Big enough to be realistic; small enough for the
   30 ms latency target on a laptop.
5. Derived fields:
   - **brand**: learned from titles. A first word that starts 5+ titles, and is the first word in at least 60% of the
     titles containing it, is a brand. Also: capitalised maker names (AGPTEK) and a short hand-checked list of
     two-word brands. Result: `data/brand_vocabulary.csv`, brand found for 18% of products.
   - **colour** (colour words in the title), **gender** (the title first, else the category; toys are "any")
   - **product type**: the head noun, i.e. the last product word in the title's first phrase
     ("Refrigerator Water Filter, ..." gives "filter")
   - **discount %**, **popularity** (within-category rank: 50% bought last month, 30% reviews, 20% stars)
   - **in_stock** (simulated 92% in stock, labelled)
   - **description** (derived from the fields above, e.g. *"Peeler. Category: Kitchen & Dining. Priced at $8.45,
     15% off the list price. Rated 4.4 out of 5. 2,000+ bought in the past month."*)

**Status: done** (`data/prepare_catalog.py`; two runs give identical files).

Final categories (median price in brackets). Home Appliances was replaced by **Toys & Games**: it was mostly
replacement filters and parts, while toys have clear brands (LEGO, Fisher-Price, VTech) and relatable searches.

| Fashion | Bags & travel | Electronics & watches | Home & personal | Toys & leisure |
|---|---|---|---|---|
| Men's Shoes ($75) | Women's Handbags ($34) | Headphones & Earbuds ($26) | Kitchen & Dining ($16) | Toys & Games ($20) |
| Women's Shoes ($59) | Backpacks ($33) | Phone Accessories ($13) | Skin Care Products ($16) | Sports & Fitness ($18) |
| Men's Clothing ($32) | Luggage ($65) | Laptop Accessories ($24) | | |
| Women's Clothing ($30) | | Men's / Women's Watches ($65 / $39) | | |

Kept on purpose as viva talking points: Amazon's "Cell Phones & Accessories" category has no phones (3 refurbished
phones in 1.4M products, none sampled), so it is shown as **Phone Accessories** and a search for "iphone" gets an
honest "not sold here"; Laptop Accessories is ~20% stickers (real marketplace noise).

### Phase 2: Simulated behaviour data
- **`data/generate_search_logs.py`:** about 50,000 searches over 90 days. Queries are built from the real catalog:
  - type ("running shoes")
  - brand + type ("logitech mouse")
  - type + price ("backpack under 40")
  - colour/gender + type ("black dress for women")
- **Query variations:**
  - typos ("headphnes")
  - glued words ("bluetoothspeaker")
  - synonyms ("sneakers" ↔ "trainers", "earbuds" ↔ "earphones")
  - help questions
  - requests for products outside the chosen categories ("lawn mower", "gaming chair")
- **Popularity:** a few queries are very frequent, most are rare (a Zipf "long tail"), as in real stores.
- **Result counts are real, not random:** every logged query is run through the *old keyword search* on the real
  catalog, so the baseline zero-result rate *emerges* from actual matching. Aim: roughly the 10–15% the problem
  statement describes, which is a check rather than a forced number.
- Click and purchase logs: the position-based click model already used (people click top results more, relevant ones
  more), calibrated to stated assumptions (CTR ~65%, conversion ~10%).
- Regenerated: `query_intent_labels.csv`, `synonym_dictionary.csv` (~60 curated pairs), and `typo_test_set.csv`
  (realistic typos of catalog words).
- **(YOU)** Skim 30 random generated queries and the synonym list: "would a shopper type this?"
  → `docs/review/phase2_queries.md`

**Status: done** (team review pending). Results: 50,000 searches, 4,621 distinct queries, 26,291 sessions
(1 June – 29 August 2023). The old keyword search returns nothing for **17.9%** of searches; 56% of searches get a
click and 9.2% end in a purchase. 95% of clicks go to exactly-right products and attention falls from 22% of clicks
at position 1 to 3% at position 10. Also built: `app/legacy_search.py` (the "before" system, shared with the
evaluation), `evaluation/oracle.py` (the relevance judge) and `data/simulation_truth/query_specs.csv` (what each
simulated shopper wanted; used only for evaluation). The old generators (`generate_data.py`,
`generate_click_logs.py`) are removed. Note: small changes to the generator move the zero-result rate between
about 15.5% and 18% (random variation), which the report states as a range.

### Phase 3: Adapting the search pipeline (`app/search_engine.py`)
- Replace vocabulary hard-coded for the old synthetic catalog (product types, brand aliases) with vocabulary
  **learned from the data**: brand list, product types, category words.
- Ranking: `0.70 × relevance + 0.15 × popularity (real) + 0.15 × in stock`.
- Retrain and quantize FastText on the new intent labels.
- Re-check latency at 15k products. If it goes over 30 ms, reduce the candidate pool or the catalog size, not the design.

**Done.** Results:
- Vocabulary learned from the catalog: brands (a one-word brand only filters when it is distinctive in titles),
  colours incl. "rose gold", product words. Rare seller typos ("headphnes") are kept out of the spelling dictionary.
- Ranking uses the real popularity column (bought last month, reviews, stars). "Recovered" = the old keyword
  search (`app/legacy_search.py`) shows nothing for the query.
- Intent model: `app/train_intent.py` (split grouped by clean query, brands replaced by a placeholder).
  Test accuracy 98.3 %, macro F1 0.94; help questions are also caught by rules before the model.
- Latency in-process, 16,000 products, 2,000 logged queries: p50 19 ms, **p95 22 ms**. Typo test set 95.6 %.
- Dense retrieval: Qdrant server under Docker; without a server the same exact cosine search runs in NumPy.
- The relevance gate let most out-of-catalog queries through; fixed in Phase 4.

### Phase 4: Evaluation and business case
- Rebuild the test set (query families × variations, out-of-catalog, help questions) with the same dev/test split
  discipline, and retune the relevance threshold on dev only.
- **Independent label check (done by me, AI):** 150 test queries with their top-5 results each, 750 judgements,
  labelled relevant / partly / not relevant against a written rubric. They come in three sets of 50, one per member,
  matched to their area:
  - Member 1, business & data: head (very frequent) queries and price/brand-filter queries.
  - Member 2, search intelligence: typos, glued words, synonyms and vague wording.
  - Member 3, system & evaluation: out-of-catalog, help questions and long-tail queries.

  I judge each result without seeing the automatic grade, then we report the agreement (Cohen's kappa) between my
  labels and the automatic oracle, and list the disagreements. This answers "how do you know your ground truth is
  right?" with a second, independent judge. The report states plainly that these labels came from AI, not people.
  *Optional (10 min each):* each member reads the disagreements in their set and notes whether they side with me or the
  oracle, so they can talk about real examples in the viva.
- Model metrics: intent classifier **F1** (macro and per class, with confusion matrix), typo-correction accuracy,
  retrieval P@10 / MRR / nDCG, zero-result rate, latency p95.
- Business KPIs: CTR, bounce, conversion, zero results by reason, before vs. after.
- ROI in USD. Agreed assumptions: 5M searches/month, build cost $60k, run cost $5k/month, contribution margin
  scenarios 8/12/15%, average order value from the simulated purchases.
  - **Realisation factor:** only part of the improvement measured offline is assumed to show up in real use (live A/B
    tests usually show smaller gains than offline tests): **10%** Conservative, **25%** Base, **50%** Optimistic
    (the team chose this cautious set in Phase 4 over 25/50/50%, which is still reported for comparison).

**Done.** Results (test split, 327 queries; `python -m evaluation.run_evaluation`):
- Test set: 651 queries from every logged query family plus held-out synonyms, unsold products and help
  questions that appear in no log or dictionary; 50/50 dev/test split within each family.
- Relevance gate tuned on dev only (`evaluation/tune_threshold.py`): semantic threshold 0.55, keyword coverage
  0.67. Rule: at most 1% of answerable dev queries may come back empty, then the most honest empty pages.
  Two fixes found on the way: the query's head noun must match what a product *is* (its type or category, so
  "laptop" no longer returns laptop stands), and common English words are no longer "corrected" ("crib" → "rib").
- Old keyword search → new pipeline: nDCG@10 0.55 → 0.86, Precision@10 0.61 → 0.92, answerable queries with an
  empty page 24.5% → 1.1%, unsold products with an honest empty page 40% → 80%, help questions routed 0% → 97%.
  Difference significant (paired bootstrap, nDCG +0.32, 95% CI 0.27–0.37, p < 0.001).
- Latency p95: 25 ms in-process when the laptop is idle, 31–38 ms when it is busy (the old and the new code measured
  back to back give the same numbers, so this is the machine, not the code); 28.8 ms in Docker (Phase 5).
- Honest findings: dense retrieval adds no significant nDCG on this attribute-based ground truth; it mainly cuts
  false empty pages (2.6% → 1.1%). Sentence-Transformers beat TF-IDF embeddings only slightly (nDCG +0.02,
  p = 0.04). Held-out synonyms stay the weakest family (nDCG 0.17).
- Business KPIs on the logged traffic (calibrated click model): CTR 57.8% → 69.0%, bounce 42.2% → 31.0%,
  conversion 9.6% → 12.0%, zero results on answerable queries 11.6% → 0.4%.
- Model metrics: intent macro F1 0.93 (accuracy 98.3%), typo accuracy 95.1%. The macro F1 is pulled down by help
  questions: the model alone recognises 6 of the 11 in its test set ("track package" and "delivery time" are
  missed); the rule layer catches them, so the pipeline still routes 97% of help questions.
- AI label check (Claude, 150 queries, 540 product judgements + 33 empty pages): agreement with the oracle on
  relevant vs. not 94% (Cohen's κ 0.59), on the three grades 81% (κ 0.32); κ is held down by the high share of
  relevant results. Disagreements (`docs/label_check/disagreements.md`) show the oracle's weak spot: word
  matches with the wrong meaning (a VR headset for "blue headset", an AirPods case for "phone case").
- ROI (USD, average order $29.53, simulated lift 2.37 pp, realisation 10/25/50%): payback 2.6 / 0.6 / 0.2 months,
  12-month ROI 180% / 950% / 2,525% (Conservative / Base / Optimistic). Lead with break-even: the system pays
  for itself within 12 months with a 0.06 pp conversion lift (Base), against 2.37 pp simulated.

### Catalog corrections (after Phase 5)
- Amazon's "Cell Phones & Accessories" holds no phones, so it is shown as **Phone Accessories**
  (`DISPLAY_NAMES` in `data/prepare_catalog.py`). "iphone" and "galaxy" now get an honest "not sold here";
  "iphone case" and "apple watch band" find accessories; "apple watch" finds real Apple Watches.
- Product types: a phrase after "for" / "compatible with" names the device a product fits, not the product
  ("Designed for Apple Watch … Case" is a case, not a watch). Bike parts are typed as parts (the catalog has no
  bicycles). 537 of 16,000 products (3.4%) changed type.
- A query's head noun now matches only a category's head word ("Laptop Accessories" are accessories, not laptops).
- Everything downstream was regenerated: logs, intent model, test set, threshold (unchanged: 0.55 / 0.67),
  evaluation, log insights. The label check kept 136 earlier AI labels and added 404 new ones for changed results.

### Phase 5: Applications and monitoring
- The API contract stays the same (only examples and docs change); Grafana is unchanged.
- The Streamlit dashboard is the business dashboard. Its pages are updated for the new categories and dollar figures:
  Executive overview / Business impact with the ROI what-if calculator, Search quality, Zero results & unmet demand,
  and System.
- The `powerbi_*.csv` exports are dropped; the dashboard reads the evaluation outputs directly.

**Done.** Results:
- API v3.0.0: same contract plus `image_url` and `product_url` per product; examples, `docs/API.md` and
  `docs/openapi.json` regenerated from real responses ("lgo under 30", "lawn mower").
- Streamlit rewritten for USD and the new outputs: product cards with images and Amazon links; Business impact
  (log baseline + funnel, ROI calculator defaulting to the Base scenario, cautious 10/25/50% team scenarios);
  Search quality (ablation, query families, embeddings, gate tuning, new **Label check** tab); Zero results
  (new `evaluation/log_insights.py`: of 8,090 zero-result searches in the log, 69% now get relevant products,
  18% go to the help centre, 8% get an honest "not sold here", 5% still end badly); System (architecture
  without Power BI, component metrics, live API counters).
- Grafana dashboard unchanged (same metric names); `evaluation/replay_traffic.py` feeds it logged searches.
- Docker: the API container ran at p95 78 ms because the math libraries started one thread per core for each
  tiny operation. With `OMP/OPENBLAS/MKL_NUM_THREADS=1` in the image: **p95 28.8 ms** in the pipeline, 33 ms
  round trip, on 600 replayed searches with the Qdrant server.
- Removed: the 10 `powerbi_*.csv` exports and the outputs of the old dataset (perturbation charts, old EDA
  charts, old embeddings, cleaned copies). The notebook regenerates what it still needs in Phase 6.
- README rewritten for the Amazon catalog, USD results and the AI/data disclosure.

### Phase 6: Notebook and reports
- Re-execute the notebook on the new data. Every phase gets four short labels: **What · Why the business cares ·
  Result · Viva tip**.
- Rewrite the reports with the new numbers: final report, business analysis (cost-benefit, ROI, break-even, risk
  matrix), data dictionary, README.
- New **AI-assistance disclosure** section: what AI helped with, and what the team decided, checked and interpreted.
  **(YOU)** Review its wording, and check it against your institute's AI policy.

**Done.** Results:
- Notebook rebuilt from scratch on the Amazon data: 17 phases, each opening with What, Why the business cares,
  Result and Viva tip, 11 charts, run end to end without errors in about a minute (it reads the script outputs and
  names the command that regenerates each). New catalog EDA: price and rating against units sold, discounts,
  best sellers, brand coverage by category, the query long tail and traffic by hour and weekday.
- Reports rewritten with the current numbers: `reports/Final_Report.md`, `reports/MBA_Business_Analysis.md`
  (scenarios, break-even, sensitivity, risk matrix with evidence) and `reports/DATA_DICTIONARY.md` (every field
  marked real, derived or simulated). Every figure checked against `outputs/`.
- AI-assistance disclosure: Section 18 of the final report, with a short version at the end of the notebook.

### Phase 7: Learning pack (`docs/learning/`)
Written for business students: plain language, a picture or table per concept, no unexplained jargon.

| File | Content |
|---|---|
| `01_big_picture.md` | The problem in money terms, the KPIs, the architecture in one diagram, a glossary |
| `02_data.md` | The dataset, cleaning decisions, why logs are simulated and how |
| `03_understanding_the_query.md` | Normalising, SymSpell, FastText, extracting filters |
| `04_finding_and_ranking.md` | Embeddings explained without maths, Qdrant, BM25, hybrid score, relevance gate, relaxation, ranking |
| `05_one_query_end_to_end.md` | One real query traced through every step, with the actual intermediate values |
| `06_system.md` | API, Docker, Prometheus/Grafana, Streamlit: what each is and why it's there |
| `07_evaluation_and_business.md` | Each metric in one sentence, the ablation, the click model, the ROI maths by hand |
| `08_viva_questions.md` | 73 likely questions with model answers, grouped by owner, plus "tricky" questions |
| `09_demo_script.md` | 5-minute live demo with a fallback plan |
| `10_team_split.md` | Who owns what (below) and a 1-week study plan |

**Team split** (everyone learns the big picture and the end-to-end query trace):

| Member | Owns | Explains in the viva |
|---|---|---|
| **1: Business & data** | Phases 1–3, business case, Streamlit business dashboard | Problem, KPIs, dataset and EDA, simulated logs, ROI and risks, recommendations |
| **2: Search intelligence** | Phases 4–11 | SymSpell, FastText, filters, synonyms, embeddings, Qdrant, hybrid ranking, zero-result recovery |
| **3: System & evaluation** | Phases 12–16 | API, Docker, monitoring, frontend, tests, evaluation method and results |

**Done.** Results:
- All 10 guides written, plus an index (`docs/learning/README.md`), linked from the main README.
- Guide 05 traces "Blak backpak for women under $40" through every step with the values the engine produced:
  791 products pass the filters, 93 keyword and 100 meaning candidates, 98 pass the gate, top score 0.774
  worked out by hand, 18.8 ms.
- Guide 08 has 73 questions with model answers (by owner, plus tricky ones). Guide 09's demo queries were all run
  on the final system, and the results it describes are the ones the system gives.
- Facts checked against the code and `outputs/`; the spelling-miss examples come from the 21 real misses.

Teaching sessions with me, after the pack is written:
1. Big picture (all three).
2. One session per member on their area, where you ask anything.
3. A mock viva: I play the examiner, mixing questions across all areas, and point out weak answers.

### Phase 8: Verify and release
- Update the tests for the new data and run them all.
- Run the notebook end to end, run the Docker stack, and check latency on Docker.
- Check every number in the reports against `outputs/`.
- **(YOU)** Final review, then merge into `main` and push.

**Done.** Results:
- 100 tests pass (13 added for the fixes below). The notebook runs end to end with no errors and 11 charts.
- Docker stack: all five containers healthy, live API answers checked, Prometheus collecting and the Grafana
  dashboard loaded. p95 28.7 ms at 10 searches a second against the 30 ms target (about 32 ms when sent as fast as
  possible right after start-up).
- No secrets in the repository; the largest file is `data/products.csv` (6.8 MB). Grafana's default `admin`/`admin`
  password is for local use only.
- Bugs found and fixed during the final check: Detailed view changed little that was visible (now says what it
  adds, and Missed searches has its own detail); its label was cut short on narrow windows; spelling correction
  turned typos into filler words ("wath" to "with"); queries with nothing to search for ("the") listed random
  products; a reversed price range dropped the filter; a repeated colour emptied the results; the payback
  calculator crashed with zero costs.
- Evaluation re-run after the spelling fix: ranking quality unchanged; typo accuracy 95.1%, simulated conversion
  11.97%, Base ROI 950%. Every report and guide updated to match.
- Merged into `main` (fast-forward) and pushed.

## 5. Risks and how we handle them

| Risk | Handling |
|---|---|
| Brand missing from many fashion titles | Brand filters demonstrated on brands that exist; stated as a data limitation |
| Simulated behaviour logs | Labelled everywhere; zero-result rate comes from real matching on the real catalog |
| No real product descriptions | Derived description from real attributes, labelled as derived; stated as a data limitation |
| Ground-truth check labelled by AI, not people | Disclosed in the report; agreement with the rule-based oracle reported; optional team review of disagreements |
| Latency above 30 ms with 15k products | Measured early (Phase 3); shrink candidate pool or catalog if needed |
| Dataset licence | Checked in Phase 0 and cited in the report |
| Team can't explain advanced parts | Learning pack, one-query trace, three teaching sessions, mock viva |

## 6. Inputs needed from the team (summary)

| When | Input | Effort |
|---|---|---|
| Now | ~~Approve this plan, the categories and the ROI assumptions~~ (done) | |
| Phase 2 | Skim 30 generated queries and the synonym list | 15 min |
| Phase 4 | *(Optional)* read the label disagreements in your set of 50 | ~10 min each |
| Phase 6 | Review the AI-assistance disclosure | 10 min |
| Phase 7 | Attend the teaching sessions and the mock viva | ~1 h each |
| Phase 8 | Final review before merging | 30 min |
