# Dynamic E-Commerce Search & Zero-Result Query Resolution System
### MBA Business Analytics Capstone — Problem Statement 13

[![tests](https://github.com/srivexro/capstone/actions/workflows/tests.yml/badge.svg)](https://github.com/srivexro/capstone/actions/workflows/tests.yml)

## What's in this project

```
capstone/
├── README.md                          <- you are here
├── requirements.txt                   <- Python dependencies for the API
├── requirements-dev.txt               <- + pytest (tests)
├── pytest.ini
├── data/
│   ├── generate_data.py               <- synthetic data generator (seeded, reproducible)
│   ├── generate_click_logs.py         <- query-aware click logs (v2, position-based click model)
│   ├── products.csv, search_logs.csv, click_logs.csv
│   ├── query_intent_labels.csv, synonym_dictionary.csv, typo_test_set.csv
│   └── eval_queries.csv               <- 971 labelled evaluation queries (dev/test split)
├── notebooks/
│   └── Capstone_Full_Pipeline.ipynb   <- MAIN DELIVERABLE: Phases 1-16, fully executed, zero errors
├── app/
│   ├── main.py                        <- FastAPI service (Phase 12)
│   ├── search_engine.py               <- core pipeline logic (Phases 4-11), production-shaped
│   └── search_engine_elasticsearch.py <- reference Elasticsearch backend (optional, Phase 9)
├── frontend/                          <- Streamlit app: search demo + business/quality dashboard
│   ├── streamlit_app.py               <- entry point (pages in frontend/views/)
│   └── views/                         <- search, business impact + ROI calculator, search quality,
│                                         zero results & unmet demand, system status
├── evaluation/                        <- independent evaluation (Phase 16)
│   ├── oracle.py                      <- relevance grades from catalog attributes (not from the engine)
│   ├── build_test_set.py              <- query families x perturbations + negatives
│   ├── tune_threshold.py              <- relevance-gate threshold, tuned on dev only
│   ├── run_evaluation.py              <- ablations, bootstrap CIs, business KPIs, ROI (test split)
│   ├── metrics.py, business.py        <- IR metrics; click model + ROI scenarios
├── tests/                             <- pytest: query understanding, search behaviour, API contract,
│                                         evaluation metrics/oracle/ROI model
├── docs/
│   ├── API.md                         <- API reference: endpoints, fields, errors, metrics, config
│   └── openapi.json                   <- generated OpenAPI spec
├── .github/workflows/tests.yml        <- CI: runs the test suite on every push and pull request
├── docker/
│   ├── Dockerfile                     <- search API image
│   ├── Dockerfile.frontend            <- Streamlit image (no ML dependencies)
│   ├── docker-compose.yml             <- API + Qdrant + frontend (+ optional Elasticsearch/Prometheus/Grafana)
│   ├── prometheus.yml
│   └── grafana/                       <- provisioning + dashboard JSON (Phase 14 monitoring)
├── models/
│   └── fasttext_intent.ftz            <- quantized FastText intent model used by the API (1.7 MB);
│                                          the full ~400 MB .bin from notebook Phase 5 is git-ignored
├── outputs/                           <- every chart/CSV the notebook and evaluation produce, incl. Power BI exports
└── reports/
    ├── Final_Report.md                <- Phase 18: full 19-section written report
    ├── MBA_Business_Analysis.md       <- Phase 17: business case, ROI framework, risk matrix
    └── DATA_DICTIONARY.md             <- field-level data dictionary
```

## How to run it

### 1. The notebook (everything, Phases 1-16)
```bash
cd notebooks
jupyter notebook Capstone_Full_Pipeline.ipynb
# or, to re-run headless:
jupyter nbconvert --to notebook --execute --inplace Capstone_Full_Pipeline.ipynb
```

### 2. The API, locally (no Docker)
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU-only torch
pip install -r requirements.txt
DATA_DIR=data uvicorn app.main:app --reload --port 8000             # first start downloads the model
# then:
curl "http://localhost:8000/search?query=nik%20shose%20under%203000&top_k=5"
curl "http://localhost:8000/health"
```

API reference: [`docs/API.md`](docs/API.md), or the interactive docs at `http://localhost:8000/docs`.

### 3. Tests
```bash
pip install -r requirements-dev.txt
pytest                      # ~2 minutes; most of it is building the index once
```
64 tests cover spelling correction (including words that must *not* be corrected), constraint
extraction, help-question routing, search behaviour (filters, relaxation, out-of-catalog answers),
the API contract (validation, metrics, the dev-only rebuild endpoint) and the evaluation/ROI maths.
GitHub Actions runs them on every push.

### 4. The frontend (search demo + dashboard)
```bash
pip install -r frontend/requirements.txt
streamlit run frontend/streamlit_app.py          # http://localhost:8501
```
It calls the API at `SEARCH_API_URL` (default `http://localhost:8000`). If no API is running it builds the
search engine in-process, so the demo also works on its own. Dashboard pages read the CSVs in `outputs/`.

### 5. Evaluation only (~4 minutes)
```bash
python -m evaluation.build_test_set     # data/eval_queries.csv
python -m evaluation.tune_threshold     # dev split only
python -m evaluation.run_evaluation     # test split -> outputs/eval_*, business_kpi_*, roi_*, powerbi_*
```

### 6. Everything, via Docker (API + Qdrant server)
```bash
docker compose -f docker/docker-compose.yml up --build
# frontend http://localhost:8501 · API docs http://localhost:8000/docs
# add monitoring (Prometheus :9090, Grafana :3000 with the dashboard pre-loaded):
docker compose -f docker/docker-compose.yml --profile monitoring up --build
```

## Tech stack: brief vs. implementation

| Problem Statement 13 asks for | Implemented with | Notes |
|---|---|---|
| Typo correction (SymSpell) | `symspellpy`, catalog + cleaned query-log dictionary, word segmentation for glued queries ("nikemen") | 96.3% on `data/typo_test_set.csv` |
| Intent classification (FastText) | `fasttext`, quantized model `models/fasttext_intent.ftz` (1.7 MB) + rule overrides for service queries | Service queries are routed to help pages |
| Dense (DPR-style) vector search with HuggingFace Sentence-Transformers | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` bi-encoder (384-d) | Set `EMBEDDING_BACKEND=tfidf` for an offline fallback |
| Qdrant / Pinecone | Qdrant: embedded `:memory:` locally, real server via docker-compose (`QDRANT_HOST`) | Brand/colour/price/gender filters pushed down as payload filters in server mode |
| FastAPI + Elasticsearch/Pinecone, sub-30 ms | FastAPI; in-process BM25 for the keyword side (`app/search_engine_elasticsearch.py` is an optional ES backend) | p95 ~18 ms in-process; 29.4 ms on the Docker stack with a Qdrant server |
| Docker, Grafana | `docker/` compose stack: API + Qdrant + Streamlit frontend (+ Prometheus + Grafana with an auto-provisioned dashboard) | |
| Frontend / dashboard (architecture: … → API → Frontend/Dashboard) | Streamlit (`frontend/`): shopper search page showing what the pipeline did, plus business-impact, ROI-calculator, search-quality and unmet-demand dashboards | Power BI CSV exports in `outputs/powerbi_*.csv` as well |

### Search pipeline (`app/search_engine.py`)
normalize → SymSpell correction / segmentation → FastText intent (service queries → `redirect`) →
constraint extraction (brand, colour, gender, price range; brand aliases like "iphone") →
hybrid retrieval (Qdrant dense + BM25/coverage with synonym expansion) → relevance gate →
recovery chain (relax price → colour → brand → gender; otherwise `zero_result_reason="out_of_catalog"`) →
ranking `0.7·relevance + 0.15·in_stock + 0.15·smoothed purchase rate`.

Every response explains itself: `corrections`, `intent`, `constraints`, `relaxed_constraints`,
`recovery_applied`, `recovery_steps`, `zero_result_reason`, `redirect`. Interactive docs: `/docs`.

## Results (SIMULATED / OFFLINE, test split of 495 queries)

| | Legacy keyword search | New pipeline |
|---|---|---|
| nDCG@10 | 0.585 | **0.879** (+0.29, 95% CI 0.26–0.33) |
| Precision@10 / MRR | 0.40 / 0.64 | **0.80 / 0.93** |
| Answerable queries returning nothing | 21.1% | **3.4%** |
| Help questions routed to help pages | 0% | **100%** |
| Out-of-catalog queries given an honest empty page | 64.7% | 64.7% (82% on dev; below target, see report) |
| Simulated conversion per search (calibrated click model) | 11.8% | **14.0%** |

Break-even needs a live conversion lift of only ~0.05–0.08 pp. Details: `reports/Final_Report.md` §12–13,
`reports/MBA_Business_Analysis.md` §4.

## Data & results disclaimer

All data is synthetic (see `data/generate_data.py`, `data/generate_click_logs.py` and `reports/DATA_DICTIONARY.md`). All reported
metrics are computed from that synthetic data by the notebook and `evaluation/` and are explicitly labeled
**SIMULATED / EXAMPLE RESULTS** throughout — they demonstrate the method, not a real business outcome. No
revenue or conversion-lift claim is made anywhere without a specific, reproducible number from the notebook.
