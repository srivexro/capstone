"""
FastAPI microservice for the Dynamic E-Commerce Search & Zero-Result Query Resolution System.

Run locally:
    uvicorn app.main:app --reload --port 8000

Run in Docker:
    docker compose -f docker/docker-compose.yml up --build

Endpoints:
    POST /search           -> main search endpoint (typo correction, intent routing, hybrid retrieval,
                               zero-result recovery, ranking)
    GET  /health            -> liveness/readiness probe
    POST /index/rebuild      -> DEV ONLY. Re-embeds and re-upserts the catalog into Qdrant.

Notes on swapping sandbox substitutes for production components (see notebook Phase 7/9 for details):
    - Embeddings: replace `embed()` with a HuggingFace Sentence-Transformers call.
    - Keyword search: replace `keyword_search()` with an Elasticsearch client call (see search_engine.py).
    - Vector DB: change `QdrantClient(":memory:")` to `QdrantClient(host="qdrant", port=6333)`.
"""
import os
import re
import time
import logging
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter

from app.search_engine import SearchEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("search-api")

app = FastAPI(
    title="Dynamic E-Commerce Search & Zero-Result Query Resolution API",
    description="MBA Capstone — Problem Statement 13",
    version="1.0.0",
)

# Prometheus /metrics endpoint (Phase 14 monitoring)
Instrumentator().instrument(app).expose(app)
ZERO_RESULT_COUNTER = Counter("search_zero_result_total", "Searches that returned zero results")
RECOVERY_COUNTER = Counter("search_recovery_applied_total", "Searches where zero-result recovery fired")
REQUEST_COUNTER = Counter("search_requests_total", "Total /search requests")

DATA_DIR = os.getenv("DATA_DIR", "data")
engine: Optional[SearchEngine] = None


@app.on_event("startup")
def startup_event():
    global engine
    products_path = os.path.join(DATA_DIR, "products.csv")
    if not os.path.exists(products_path):
        raise RuntimeError(f"products.csv not found at {products_path}. Set DATA_DIR env var correctly.")
    products = pd.read_csv(products_path)
    engine = SearchEngine(products)
    engine.build_index()
    logger.info("Search engine initialized with %d products.", len(products))


class ProductOut(BaseModel):
    product_id: str
    title: str
    category: str
    brand: str
    price: float
    in_stock: int


class SearchResponse(BaseModel):
    original_query: str
    corrected_query: str
    recovery_applied: bool
    result_count: int
    products: List[ProductOut]
    latency_ms: float


@app.get("/health")
def health():
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return {"status": "ok", "products_indexed": engine.n_products}


@app.post("/search", response_model=SearchResponse)
def search(query: str, top_k: int = 10):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    REQUEST_COUNTER.inc()
    t0 = time.time()
    result = engine.search(query, top_k=top_k)
    latency_ms = (time.time() - t0) * 1000

    if result["result_count"] == 0:
        ZERO_RESULT_COUNTER.inc()
    if result["recovery_applied"]:
        RECOVERY_COUNTER.inc()

    return SearchResponse(
        original_query=query,
        corrected_query=result["corrected_query"],
        recovery_applied=result["recovery_applied"],
        result_count=result["result_count"],
        products=[ProductOut(**p) for p in result["products"]],
        latency_ms=round(latency_ms, 2),
    )


@app.post("/index/rebuild")
def rebuild_index():
    """DEV ONLY — guard with auth/env check before exposing in production."""
    if os.getenv("ENV", "dev") != "dev":
        raise HTTPException(status_code=403, detail="Index rebuild is disabled outside dev environment")
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    engine.build_index()
    return {"status": "rebuilt", "n_products": engine.n_products}
