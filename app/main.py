"""
FastAPI microservice for the Dynamic E-Commerce Search & Zero-Result Query Resolution System.

Run locally:
    uvicorn app.main:app --reload --port 8000
    # interactive API docs: http://localhost:8000/docs

Run in Docker (API + Qdrant server):
    docker compose -f docker/docker-compose.yml up --build

Endpoints:
    GET  /search            main search endpoint (typo correction, intent routing, constraint filters,
                            hybrid dense+keyword retrieval, zero-result recovery, ranking)
    POST /search            same, with a JSON body {"query": ..., "top_k": ...}
    GET  /search/baseline   the old keyword search, for side-by-side comparisons
    GET  /health            liveness/readiness probe
    GET  /metrics           Prometheus metrics (scraped by Prometheus, shown in Grafana)
    POST /index/rebuild     re-embed and re-index the catalog; only when ENV=dev

Full reference: docs/API.md (generated OpenAPI spec: docs/openapi.json)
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
    engine = SearchEngine(pd.read_csv(products_path, keep_default_na=False), data_dir=DATA_DIR)
    engine.build_index()
    engine.search("warm up")   # first inference is slower; keep it out of user latency
    logger.info("Search engine ready: %d products, embeddings=%s, intent model=%s, %.1fs",
                engine.n_products, engine.embedding_model_name,
                "fasttext" if engine.intent_model else "rules", time.time() - t0)
    yield


API_DESCRIPTION = """
Product search for queries with typos, words stuck together, everyday words or filters such as a price
limit. When the store doesn't sell what was asked for, it says so instead of showing unrelated products.

**Pipeline**: normalize → SymSpell spelling correction and word segmentation → intent
(FastText + rules; help questions get a `redirect`) → brand / colour / gender / price filters →
hybrid retrieval (Sentence-Transformers in Qdrant + BM25 with synonyms) → relevance gate →
filter relaxation or an `out_of_catalog` answer → ranking.

Every response explains what happened: `corrections`, `intent`, `constraints`,
`relaxed_constraints`, `recovery_steps`, `zero_result_reason`, `redirect`.

Catalog: 16,000 real products from the Amazon US 2023 dataset (16 categories, ODC-By licence); search and click logs are simulated (MBA capstone, Problem Statement 13).
"""

TAGS = [
    {"name": "search", "description": "Product search with zero-result recovery"},
    {"name": "operations", "description": "Health, metrics and index management"},
]

app = FastAPI(
    title="Dynamic E-Commerce Search & Zero-Result Query Resolution API",
    description=API_DESCRIPTION,
    version="3.0.0",
    openapi_tags=TAGS,
    lifespan=lifespan,
)
Instrumentator().instrument(app).expose(app, tags=["operations"],
                                        summary="Prometheus metrics (scraped by Prometheus, shown in Grafana)")


class ProductOut(BaseModel):
    product_id: str
    title: str
    category: str
    brand: str
    color: str
    price: float
    in_stock: int
    relevance: float = Field(description="Hybrid semantic + keyword relevance (0-1)")
    score: float = Field(description="Final ranking score: 0.70 relevance + 0.15 in stock + 0.15 popularity")
    image_url: Optional[str] = Field(None, description="Product image (Amazon CDN)")
    product_url: Optional[str] = Field(None, description="Product page on amazon.com")


QUERY_EXAMPLES = {
    "typo": {"summary": "Typo + price", "value": "lgo under 30"},
    "glued": {"summary": "Glued words", "value": "jblheadphones"},
    "filters": {"summary": "Colour + gender", "value": "black backpack for men"},
    "synonym": {"summary": "Everyday word", "value": "rucksack"},
    "service": {"summary": "Help question", "value": "track my order"},
    "out_of_catalog": {"summary": "Not sold here", "value": "lawn mower"},
}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=200, description="Raw query as the shopper typed it")
    top_k: int = Field(10, ge=1, le=50, description="Maximum number of products to return")

    model_config = {"json_schema_extra": {"examples": [{"query": "lgo under 30", "top_k": 5}]}}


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
    zero_result_reason: Optional[str] = Field(
        description="'service_query', 'out_of_catalog' or 'no_search_terms' (nothing to search for, e.g. \"the\")")
    redirect: Optional[str] = Field(description="Help-centre route for service queries")
    result_count: int
    products: List[ProductOut]
    latency_ms: float


@app.get("/health", tags=["operations"], summary="Readiness probe")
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


SEARCH_RESPONSES = {
    422: {"description": "Invalid input: empty or whitespace query, query over 200 characters, top_k outside 1-50"},
    503: {"description": "Search index not ready yet (startup still running)"},
}


@app.get("/search", response_model=SearchResponse, tags=["search"], summary="Search products",
         responses=SEARCH_RESPONSES)
def search_get(query: str = Query(..., min_length=1, max_length=200, openapi_examples=QUERY_EXAMPLES,
                                  description="Raw query as the shopper typed it"),
               top_k: int = Query(10, ge=1, le=50, description="Maximum number of products to return")):
    """Runs the full pipeline. A query can end in one of four ways:

    - **products**: `result_count > 0`. `corrections` and `relaxed_constraints` say whether the query was
      corrected or a filter had to be dropped to avoid an empty page.
    - **help redirect**: `zero_result_reason = "service_query"`, `redirect` holds the help-centre route.
    - **not sold here**: `zero_result_reason = "out_of_catalog"`; the query is logged as unmet demand.
    - **nothing to search for**: `zero_result_reason = "no_search_terms"` ("the", "$$$"): no product words,
      brand, colour or price.
    """
    return _search(query, top_k)


@app.post("/search", response_model=SearchResponse, tags=["search"], summary="Search products (JSON body)",
          responses=SEARCH_RESPONSES)
def search_post(req: SearchRequest):
    """Same as `GET /search`, with the parameters in a JSON body."""
    return _search(req.query, req.top_k)


class BaselineProduct(BaseModel):
    product_id: str
    title: str
    category: str
    brand: str
    price: float
    in_stock: int
    image_url: Optional[str] = None
    product_url: Optional[str] = None


class BaselineResponse(BaseModel):
    original_query: str
    result_count: int = Field(description="How many products the old search matched in total")
    products: List[BaselineProduct]


@app.get("/search/baseline", response_model=BaselineResponse, tags=["search"],
         summary="Old keyword search, for comparison", responses=SEARCH_RESPONSES)
def search_baseline(query: str = Query(..., min_length=1, max_length=200, description="Raw query as typed"),
                    top_k: int = Query(10, ge=1, le=50, description="Maximum number of products to return")):
    """The keyword search the store used before: every query word must appear in the product's title, brand
    or category, with no spelling correction or synonyms. The dashboard shows it next to `/search`."""
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    if not query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")
    return BaselineResponse(original_query=query, **engine.baseline_search(query, top_k=top_k))


@app.post("/index/rebuild", tags=["operations"], summary="Rebuild the search index (ENV=dev only)",
          responses={403: {"description": "Disabled: ENV is not 'dev'"}})
def rebuild_index():
    """Re-embeds and re-indexes the catalog. Disabled unless the environment variable `ENV=dev` is set;
    put it behind authentication before enabling it anywhere else."""
    if os.getenv("ENV") != "dev":
        raise HTTPException(status_code=403, detail="Index rebuild is disabled outside dev environment")
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")
    engine.build_index()
    return {"status": "rebuilt", "n_products": engine.n_products}
