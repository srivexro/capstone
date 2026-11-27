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
│   └── grafana_dashboard.json         <- Phase 14 monitoring
├── models/                            <- created by the notebook (Phase 5) when you run it;
│                                          not pre-bundled here — the trained FastText .bin file is
│                                          ~400MB (mostly n-gram hash buckets) and is fully reproducible
│                                          in seconds by re-running the notebook's Phase 5 cells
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
pip install -r requirements.txt
DATA_DIR=data uvicorn app.main:app --reload --port 8000
# then:
curl -X POST "http://localhost:8000/search?query=nik%20shose%20under%203000&top_k=5"
curl "http://localhost:8000/health"
```

### 3. The API, via Docker (requires Docker installed — not available in the sandbox this was built in)
```bash
docker compose -f docker/docker-compose.yml up --build
# add monitoring:
docker compose -f docker/docker-compose.yml --profile monitoring up --build
```

## Important: what's real vs. substituted, and why

This project was built in a sandboxed environment with **no internet access to model hubs**
(`huggingface.co` is network-blocked) and **no Docker daemon**. Two components use locally-trainable,
functionally equivalent substitutes so the *entire pipeline actually runs and is measured*, rather than
being left as unrun pseudocode:

| Spec asks for | Used here | Why | How to switch to the spec'd tool |
|---|---|---|---|
| HuggingFace Sentence-Transformers | TF-IDF + Truncated SVD (LSA) embeddings | No route to huggingface.co in this sandbox | One function change — see `notebooks/...ipynb` Phase 7 and the comment in `app/search_engine.py::_build_embeddings` |
| Elasticsearch | `rank_bm25` (BM25Okapi) — same ranking algorithm | No Docker/Java service in this sandbox | `app/search_engine_elasticsearch.py` is a ready-to-use real ES client; swap it into `SearchEngine.keyword_search()` |

Everything else — **SymSpell, FastText (really trained), Qdrant (real client, embedded mode), FastAPI,
Docker files, Prometheus/Grafana config** — is the real, specified tool.

## Data & results disclaimer

All data is synthetic (see `data/generate_data.py` and `reports/DATA_DICTIONARY.md`). All reported
metrics are computed from that synthetic data inside the notebook and are explicitly labeled
**SIMULATED / EXAMPLE RESULTS** throughout — they demonstrate the method, not a real business outcome. No
revenue or conversion-lift claim is made anywhere without a specific, reproducible number from the notebook.
