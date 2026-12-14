# Dynamic E-Commerce Search & Zero-Result Query Resolution System
### MBA Business Analytics Capstone, Problem Statement 13

[![tests](https://github.com/srivexro/capstone/actions/workflows/tests.yml/badge.svg)](https://github.com/srivexro/capstone/actions/workflows/tests.yml)

Shoppers type "lgo under 30", "jblheadphones", "rucksack" or "track my order". A strict keyword search returns
nothing for about a quarter of queries the store could have answered, and those shoppers leave. This project
builds a search pipeline that fixes and answers such queries in under 30 ms, then estimates what that is worth
in US dollars.

**Data.** 16,000 real products in 16 categories from the *Amazon Products Dataset 2023* (Kaggle, asaniczka,
ODC-By licence). Amazon's phone category holds only accessories, so the app calls it *Phone Accessories*.
No retailer publishes its search logs, so the search and click logs are **simulated** on this catalog. Every KPI
and ROI figure is therefore an offline estimate, and the app and docs say so wherever one appears.

## What's in this project

```
capstone/
├── data/
│   ├── prepare_catalog.py             <- Phase 1: Kaggle file -> 16,000-product catalog (data/raw/README.md)
│   ├── generate_search_logs.py        <- Phase 2: simulated searches, clicks, intent labels, synonyms
│   ├── products.csv, search_logs.csv, click_logs.csv, catalog_cleaning_log.csv
│   ├── query_intent_labels.csv, synonym_dictionary.csv, typo_test_set.csv, brand_vocabulary.csv
│   ├── eval_queries.csv               <- 651 evaluation queries, dev 324 / test 327
│   ├── label_check/                   <- AI (Claude) relevance labels for 150 test queries
│   └── simulation_truth/              <- what each simulated query really asked for (used only to evaluate)
├── app/
│   ├── main.py                        <- FastAPI service
│   ├── search_engine.py               <- the search pipeline
│   ├── legacy_search.py               <- the old keyword search, as a baseline
│   ├── train_intent.py                <- trains the FastText intent model
│   └── search_engine_elasticsearch.py <- optional Elasticsearch backend
├── evaluation/
│   ├── oracle.py                      <- relevance grades from catalog attributes (not from the engine)
│   ├── build_test_set.py              <- evaluation queries per query family, dev/test split
│   ├── tune_threshold.py              <- relevance-gate settings, tuned on dev only
│   ├── run_evaluation.py              <- ablation, significance, business KPIs, ROI (test split)
│   ├── log_insights.py                <- log baseline, funnel, zero-result recovery for the dashboard
│   ├── label_check.py                 <- AI label check: export and agreement (Cohen's kappa)
│   ├── replay_traffic.py              <- sends logged searches to the API so Grafana shows live traffic
│   └── common.py, metrics.py, business.py
├── frontend/                          <- Streamlit: search demo + business dashboard (6 pages)
├── docker/                            <- API + Qdrant + Streamlit (+ Prometheus + Grafana)
├── tests/                             <- 100 pytest tests, run by GitHub Actions on every push
├── docs/
│   ├── API.md, openapi.json           <- API reference
│   ├── BUILD_PLAN.md                  <- rebuild plan and results per phase
│   ├── learning/                      <- study pack for the team: 10 plain-language guides, viva questions, demo script
│   └── label_check/disagreements.md   <- where the AI labels and the oracle disagree
├── models/fasttext_intent.ftz         <- quantized intent model (the .bin is git-ignored)
├── notebooks/                         <- Capstone_Full_Pipeline.ipynb: the whole project in 17 phases
├── reports/                           <- final report, business analysis, data dictionary
└── outputs/                           <- every CSV and chart the scripts produce
```

## How to run it

### 1. Install
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU-only torch
pip install -r requirements-dev.txt                                 # API + tests
```
The prepared catalog and logs are in git. To rebuild them from the Kaggle download, see `data/raw/README.md`.

### 2. The API
```bash
uvicorn app.main:app --port 8000          # first start embeds the catalog (a few minutes), then ~20 s
curl "http://localhost:8000/search?query=lgo%20under%2030&top_k=5"
```
Reference: [`docs/API.md`](docs/API.md), interactive docs at `http://localhost:8000/docs`.

### 3. The frontend (search demo + business dashboard)
```bash
pip install -r frontend/requirements.txt
streamlit run frontend/streamlit_app.py   # http://localhost:8501
```
It calls the API at `SEARCH_API_URL` (default `http://localhost:8000`). If no API is running, it builds the
search engine inside the app instead. Pages: Overview, Try it (old and new search side by side), Money (with a
payback calculator), Quality, Missed searches and Under the hood. Every page starts in plain language; the
"Detailed view" switch adds the technical charts and tables, and the Glossary button explains each term.

### 4. Everything in Docker, with monitoring
```bash
docker compose -f docker/docker-compose.yml --profile monitoring up --build
# frontend :8501 · API docs :8000/docs · Grafana :3000 (dashboard pre-loaded) · Prometheus :9090
python -m evaluation.replay_traffic --n 600 --rate 10    # live traffic for the Grafana dashboard
```

### 5. Tests and evaluation
```bash
pytest                                     # 86 tests, ~2 minutes
python -m app.train_intent                 # FastText intent model
python -m evaluation.build_test_set        # data/eval_queries.csv
python -m evaluation.tune_threshold        # dev split only
python -m evaluation.run_evaluation        # test split -> outputs/eval_*, business_kpi_*, roi_* (~4 min)
python -m evaluation.log_insights          # outputs/log_kpis, search_funnel, zero_result_recovery_log
python -m evaluation.label_check score     # AI label agreement
```

## Tech stack: brief vs. implementation

| Problem Statement 13 asks for | Implemented with |
|---|---|
| Typo correction (SymSpell) | `symspellpy` with a catalog + query-log dictionary and word segmentation ("jblheadphones"); common English words are never "corrected" |
| Intent classification (FastText) | `fasttext`, quantized model (brands replaced by a placeholder so it generalises) + rules for help questions |
| Dense (DPR-style) vector search, HuggingFace | Sentence-Transformers `multi-qa-MiniLM-L6-cos-v1` (384-d), hybrid with BM25 and synonyms |
| Qdrant / Pinecone | Qdrant server in Docker (`QDRANT_HOST`); exact NumPy search locally |
| FastAPI, sub-30 ms | FastAPI; p95 28.8 ms in Docker with the Qdrant server, about 25 ms in-process on an idle laptop |
| Docker, Grafana | Compose stack with Prometheus + Grafana (provisioned dashboard); Streamlit is the business dashboard |

## Results (OFFLINE, 327 held-out test queries)

| | Old keyword search | New pipeline |
|---|---|---|
| nDCG@10 | 0.55 | **0.86** (+0.32, 95% CI 0.27–0.37) |
| Precision@10 | 0.61 | **0.92** |
| Answerable queries returning nothing | 24.5% | **1.1%** |
| Unsold products given an honest empty page | 40% | **80%** |
| Help questions routed to a help page | 0% | **97%** |

We replayed all 50,000 logged searches through a click model calibrated to the log. CTR rose from 57.8% to
69.0% and conversion from 9.6% to 12.0% (SIMULATED). If only 10%, 25% or 50% of that lift holds up in a live
test, the system pays back in 2.6, 0.6 or 0.2 months. To break even within a year it needs a conversion lift of
just 0.056 percentage points. Details are in `reports/Final_Report.md` and `reports/MBA_Business_Analysis.md`.

New to the project? Start with the learning pack in [`docs/learning/`](docs/learning/README.md).

## Data and AI disclosure

The catalog is real Amazon US product listings from September 2023, credited above under ODC-By. The search
and click logs come from `data/generate_search_logs.py`. Relevance in the evaluation is judged by an oracle that
reads catalog attributes. We checked the oracle against relevance labels an AI model (Claude) wrote for 150 test
queries; those labels came from AI, not from people.
