"""
FastAPI microservice for the Dynamic E-Commerce Search & Zero-Result Query Resolution System.

Run locally:
    uvicorn app.main:app --reload --port 8000
    # interactive API docs: http://localhost:8000/docs

Run in Docker (API + Qdrant server):
    docker compose -f docker/docker-compose.yml up --build

Endpoints:
    GET/POST /search        main search endpoint (typo correction, intent routing, constraint filters,
                            hybrid dense+keyword retrieval, zero-result recovery, ranking)
    GET  /health            liveness/readiness probe
    GET  /metrics           Prometheus metrics (scraped by Prometheus, shown in Grafana)
    POST /index/rebuild     DEV ONLY: re-embed and re-index the catalog
"""
import os
import time
import logging
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Counter, Histogram

from app.search_engine import SearchEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("search-api")

DATA_DIR = os.getenv("DATA_DIR", "data")
engine: Optional[SearchEngine] = None

REQUEST_COUNTER = Counter("search_requests_total", "Total /search requests")
ZERO_RESULT_COUNTER = Counter("search_zero_result_total", "Searches that returned zero products",
                              ["reason"])
RECOVERY_COUNTER = Counter("search_recovery_applied_total",
                           "Searches a strict keyword engine would have failed but the pipeline answered")
INTENT_COUNTER = Counter("search_intent_total", "Searches by predicted intent", ["intent"])
SEARCH_LATENCY = Histogram("search_engine_latency_seconds", "Time spent inside the search pipeline",
                           buckets=(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global engine
    products_path = os.path.join(DATA_DIR, "products.csv")
    if not os.path.exists(products_path):
        raise RuntimeError(f"products.csv not found at {products_path}. Set DATA_DIR correctly.")
    t0 = time.time()
    engine = SearchEngine(pd.read_csv(products_path), data_dir=DATA_DIR)
    engine.build_index()
    engine.search("warm up")   # first inference is slower; keep it out of user latency
    logger.info("Search engine ready: %d products, embeddings=%s, intent model=%s, %.1fs",
                engine.n_products, engine.embedding_model_name,
                "fasttext" if engine.intent_model else "rules", time.time() - t0)
    yield


app = FastAPI(
    title="Dynamic E-Commerce Search & Zero-Result Query Resolution API",
    description="MBA Capstone, Problem Statement 13. Semantic search (Sentence-Transformers + Qdrant) "
                "with SymSpell typo correction, FastText intent routing and zero-result recovery.",
    version="2.0.0",
    lifespan=lifespan,
)
Instrumentator().instrument(app).expose(app)


class ProductOut(BaseModel):
    product_id: str
    title: str
    category: str
    brand: str
    color: str
    price: float
    in_stock: int
    relevance: float = Field(description="Hybrid semantic + keyword relevance (0-1)")
    score: float = Field(description="Final ranking score (relevance + availability + purchase rate)")


class SearchResponse(BaseModel):
    original_query: str
    normalized_query: str
    corrected_query: str
    corrections: Dict[str, str] = Field(description="token -> correction applied by SymSpell")
    intent: str
    intent_confidence: float
    intent_source: str = Field(description="'fasttext' or 'rules'")
    constraints: Dict[str, object] = Field(description="Filters extracted from the query")
    relaxed_constraints: List[str] = Field(description="Filters dropped to avoid an empty page")
    recovery_applied: bool = Field(description="True if a strict keyword engine would have returned "
                                               "nothing for this query but the pipeline found results")
    recovery_steps: List[str]
    zero_result_reason: Optional[str] = Field(description="'service_query' or 'out_of_catalog'")
    redirect: Optional[str] = Field(description="Help-centre route for service queries")
    result_count: int
    products: List[ProductOut]
    latency_ms: float


@app.get("/health")
def health():
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    return {"status": "ok", "products_indexed": engine.n_products,
            "embedding_model": engine.embedding_model_name,
            "intent_model": "fasttext" if engine.intent_model else "rules"}


def _search(query: str, top_k: int) -> SearchResponse:
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    if not query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")
    REQUEST_COUNTER.inc()
    t0 = time.perf_counter()
    result = engine.search(query, top_k=top_k)
    elapsed = time.perf_counter() - t0
    SEARCH_LATENCY.observe(elapsed)

    INTENT_COUNTER.labels(intent=result["intent"]).inc()
    if result["result_count"] == 0:
        ZERO_RESULT_COUNTER.labels(reason=result["zero_result_reason"] or "unknown").inc()
        if result["zero_result_reason"] == "out_of_catalog":
            # demand signal for merchandising: what customers want that the catalog lacks
            logger.info("out_of_catalog_query query=%r corrected=%r", query, result["corrected_query"])
    if result["recovery_applied"]:
        RECOVERY_COUNTER.inc()
    return SearchResponse(original_query=query, latency_ms=round(elapsed * 1000, 2), **result)


@app.get("/search", response_model=SearchResponse)
def search_get(query: str = Query(..., min_length=1, max_length=200),
               top_k: int = Query(10, ge=1, le=50)):
    return _search(query, top_k)


@app.post("/search", response_model=SearchResponse)
def search_post(query: str = Query(..., min_length=1, max_length=200),
                top_k: int = Query(10, ge=1, le=50)):
    return _search(query, top_k)


@app.post("/index/rebuild")
def rebuild_index():
    """DEV ONLY: guard with auth before exposing outside dev."""
    if os.getenv("ENV", "dev") != "dev":
        raise HTTPException(status_code=403, detail="Index rebuild is disabled outside dev environment")
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    engine.build_index()
    return {"status": "rebuilt", "n_products": engine.n_products}
