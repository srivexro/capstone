# Dynamic E-Commerce Search & Zero-Result Query Resolution System
### MBA Business Analytics Capstone — Problem Statement 13

## What's in this project

```
capstone/
├── README.md                          <- you are here
├── requirements.txt                   <- Python dependencies for the API
├── data/
│   ├── generate_data.py               <- synthetic data generator (seeded, reproducible)
│   ├── products.csv, search_logs.csv, click_logs.csv
│   ├── query_intent_labels.csv, synonym_dictionary.csv, typo_test_set.csv
├── notebooks/
│   └── Capstone_Full_Pipeline.ipynb   <- MAIN DELIVERABLE: Phases 1-16, fully executed, zero errors
├── app/
│   ├── main.py                        <- FastAPI service (Phase 12)
│   ├── search_engine.py               <- core pipeline logic (Phases 4-11), production-shaped
│   └── search_engine_elasticsearch.py <- reference Elasticsearch backend (optional, Phase 9)
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml             <- FastAPI + Qdrant (+ optional Elasticsearch/Prometheus/Grafana)
│   ├── prometheus.yml
│   └── grafana/                       <- provisioning + dashboard JSON (Phase 14 monitoring)
├── models/
│   └── fasttext_intent.ftz            <- quantized FastText intent model used by the API (1.7 MB);
│                                          the full ~400 MB .bin from notebook Phase 5 is git-ignored
├── outputs/                           <- every chart/CSV the notebook produced, incl. 6 Power BI exports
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

### 3. The API, via Docker (API + Qdrant server)
```bash
docker compose -f docker/docker-compose.yml up --build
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
| FastAPI + Elasticsearch/Pinecone, sub-30 ms | FastAPI; in-process BM25 for the keyword side (`app/search_engine_elasticsearch.py` is an optional ES backend) | Pipeline p95 = 22.6 ms on 500 logged queries (CPU laptop) |
| Docker, Grafana | `docker/` compose stack: API + Qdrant (+ Prometheus + Grafana with an auto-provisioned dashboard) | |

### Search pipeline (`app/search_engine.py`)
normalize → SymSpell correction / segmentation → FastText intent (service queries → `redirect`) →
constraint extraction (brand, colour, gender, price range; brand aliases like "iphone") →
hybrid retrieval (Qdrant dense + BM25/coverage with synonym expansion) → relevance gate →
recovery chain (relax price → colour → brand → gender; otherwise `zero_result_reason="out_of_catalog"`) →
ranking `0.7·relevance + 0.15·in_stock + 0.15·smoothed purchase rate`.

Every response explains itself: `corrections`, `intent`, `constraints`, `relaxed_constraints`,
`recovery_applied`, `recovery_steps`, `zero_result_reason`, `redirect`. Interactive docs: `/docs`.

## Data & results disclaimer

All data is synthetic (see `data/generate_data.py` and `reports/DATA_DICTIONARY.md`). All reported
metrics are computed from that synthetic data inside the notebook and are explicitly labeled
**SIMULATED / EXAMPLE RESULTS** throughout — they demonstrate the method, not a real business outcome. No
revenue or conversion-lift claim is made anywhere without a specific, reproducible number from the notebook.
