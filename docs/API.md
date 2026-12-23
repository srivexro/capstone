# Search API reference

FastAPI service in `app/main.py`. Version 3.0.0. Catalog: 16,000 products from the Amazon US 2023 dataset; prices in US dollars.

- Interactive docs (Swagger UI): `http://localhost:8000/docs` · ReDoc: `http://localhost:8000/redoc`
- Machine-readable spec: [`docs/openapi.json`](openapi.json). Regenerate it after changing the API:
  ```bash
  python -c "import json; from app.main import app; json.dump(app.openapi(), open('docs/openapi.json','w'), indent=2)"
  ```

| Method | Path | Purpose |
|---|---|---|
| GET | `/search` | Search products (query parameters) |
| POST | `/search` | Search products (JSON body) |
| GET | `/search/baseline` | The old keyword search, for side-by-side comparisons |
| GET | `/health` | Readiness probe |
| GET | `/metrics` | Prometheus metrics |
| POST | `/index/rebuild` | Re-embed and re-index the catalog (only when `ENV=dev`) |

No authentication: the service is meant to sit behind the storefront's backend or an API gateway.

---

## `GET /search`

| Parameter | Type | Required | Rules | Description |
|---|---|---|---|---|
| `query` | string | yes | 1–200 characters, not only whitespace | The query as the shopper typed it |
| `top_k` | integer | no (default 10) | 1–50 | Maximum number of products returned |

```bash
curl "http://localhost:8000/search?query=lgo%20under%2030&top_k=2"
```

## `POST /search`

Same behaviour, with a JSON body:

```bash
curl -X POST http://localhost:8000/search \
     -H "Content-Type: application/json" \
     -d '{"query": "lgo under 30", "top_k": 2}'
```

### Response (`SearchResponse`)

```json
{
  "original_query": "lgo under 30",
  "normalized_query": "lgo under 30",
  "corrected_query": "lego under 30",
  "corrections": {"lgo": "lego"},
  "intent": "price_filter",
  "intent_confidence": 1.0,
  "intent_source": "fasttext",
  "constraints": {"brand": "lego", "price_max": 30.0},
  "relaxed_constraints": [],
  "recovery_applied": true,
  "recovery_steps": ["spelling_correction"],
  "zero_result_reason": null,
  "redirect": null,
  "result_count": 2,
  "products": [
    {"product_id": "P15449",
     "title": "LEGO Classic Creative Monsters 11017 Building Toy Set for Kids, Boys, and Girls Ages 4+ (140 Pieces)",
     "category": "Toys & Games", "brand": "LEGO", "color": "Unknown", "price": 9.99, "in_stock": 1,
     "relevance": 0.5518, "score": 0.6823,
     "image_url": "https://m.media-amazon.com/images/I/81fKCnyADsL._AC_UL320_.jpg",
     "product_url": "https://www.amazon.com/dp/B09JKWVNTZ"},
    {"product_id": "P15725",
     "title": "LEGO DREAMZzz Mateo and Z-Blob The Robot 71454 Building Toy Set, ...",
     "category": "Toys & Games", "brand": "LEGO", "color": "Unknown", "price": 19.95, "in_stock": 1,
     "relevance": 0.5174, "score": 0.6471,
     "image_url": "https://m.media-amazon.com/images/I/81O522KeZNL._AC_UL320_.jpg",
     "product_url": "https://www.amazon.com/dp/B0BSRDDJX1"}
  ],
  "latency_ms": 15.2
}
```

| Field | Type | Meaning |
|---|---|---|
| `original_query` | string | Query as received |
| `normalized_query` | string | Lower-cased, punctuation removed, possessives joined (`women's` → `womens`), letters and digits split (`under30` → `under 30`) |
| `corrected_query` | string | After spelling correction and word segmentation |
| `corrections` | object | Each changed token → its correction |
| `intent` | string | `product_search`, `brand_search`, `price_filter`, `attribute_search` or `non_product_service_query` |
| `intent_confidence` | number | Classifier confidence (0–1) |
| `intent_source` | string | `fasttext` (model) or `rules` (rule override) |
| `constraints` | object | Filters applied: `brand`, `color`, `gender`, `price_min`, `price_max` |
| `relaxed_constraints` | string[] | Filters dropped because nothing matched them, in the order dropped (price → color → brand → gender) |
| `recovery_applied` | boolean | A strict keyword engine would have returned nothing for this query, but the pipeline found products |
| `recovery_steps` | string[] | What helped: `spelling_correction` (incl. word segmentation), `synonym_expansion`, `semantic_match`, `constraint_relaxation` |
| `zero_result_reason` | string \| null | `service_query`, `out_of_catalog` or `no_search_terms` when no products are returned |
| `redirect` | string \| null | Help-centre route for service questions |
| `result_count` | integer | Number of products returned |
| `products[]` | array | Ranked products (below) |
| `latency_ms` | number | Time spent in the search pipeline |

Product fields: `product_id`, `title`, `category`, `brand`, `color`, `price` (USD), `in_stock` (0/1),
`relevance` (hybrid semantic + keyword match, 0–1), `score` (final ranking score:
`0.70 × relevance + 0.15 × in_stock + 0.15 × popularity`, where popularity comes from the catalog's units bought
last month, reviews and stars), and `image_url` / `product_url` (Amazon links, may be null).

### The four ways a search ends

| Outcome | How to recognise it | What the storefront should show |
|---|---|---|
| Products | `result_count > 0` | Results. If `corrections` is non-empty: "Showing results for *corrected_query*". If `relaxed_constraints` is non-empty: "No exact match; closest products shown". |
| Help question | `zero_result_reason = "service_query"`, `redirect` set | A link or redirect to the help page in `redirect` (`/help/orders`, `/help/returns`, `/help/refunds`, `/help/payments`, `/help/delivery`, `/help/exchange`, `/help/account`, `/help/contact`) |
| Not sold here | `zero_result_reason = "out_of_catalog"` | An honest "we don't sell this yet" page. The API logs the query (`out_of_catalog_query`) as unmet demand for merchandising. |
| Nothing to search for | `zero_result_reason = "no_search_terms"` | A prompt to type a product name. The query had no product words, brand, colour or price ("the", "$$$"). |

Example of an out-of-catalog answer:
```json
{"original_query": "lawn mower", "corrected_query": "lawn mower", "corrections": {},
 "intent": "product_search", "constraints": {}, "relaxed_constraints": [], "recovery_applied": false,
 "zero_result_reason": "out_of_catalog", "redirect": null, "result_count": 0, "products": [], "...": "..."}
```

### Errors

| Status | When |
|---|---|
| 422 | `query` missing, empty, only whitespace or over 200 characters; `top_k` outside 1–50; malformed JSON body |
| 503 | The index is still being built (startup takes about 20 seconds with cached embeddings, a few minutes the first time) |

---

## `GET /search/baseline`

The keyword search the store used before: every query word must appear in the product's title, brand or
category, with no spelling correction or synonyms. The dashboard shows it next to `/search`. It takes the same
`query` and `top_k` parameters and returns `original_query`, `result_count` (all matches) and `products`.

```bash
curl "http://localhost:8000/search/baseline?query=lgo%20under%2030"
# {"original_query": "lgo under 30", "result_count": 0, "products": []}
```

---

## `GET /health`

```json
{"status": "ok", "products_indexed": 16000,
 "embedding_model": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", "intent_model": "fasttext"}
```
Returns 503 until the index is ready. Docker uses it as the container health check.

## `GET /metrics`

Prometheus text format. Besides the default HTTP metrics from `prometheus-fastapi-instrumentator`:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `search_requests_total` | counter | | `/search` calls |
| `search_zero_result_total` | counter | `reason` = `out_of_catalog` / `service_query` / `no_search_terms` | Searches that returned no products |
| `search_recovery_applied_total` | counter | | Searches a strict keyword engine would have failed |
| `search_intent_total` | counter | `intent` | Searches by predicted intent |
| `search_engine_latency_seconds` | histogram | | Time inside the pipeline; buckets around the 30 ms target |

The Grafana dashboard (`docker/grafana/dashboards/search_dashboard.json`) is built on these.

## `POST /index/rebuild`

Re-embeds the loaded catalog and rebuilds every index (useful after changing
the embedding model or the synonym list). Returns `{"status": "rebuilt", "n_products": 16000}`.
Returns **403 unless `ENV=dev`**. The Docker stack runs with `ENV=prod`; set `ENV=dev` in the shell before
`docker compose up` to open it on your own machine. Put it behind authentication
before enabling it anywhere else.

---

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `DATA_DIR` | `data` | Folder with `products.csv`, logs, synonyms |
| `EMBEDDING_BACKEND` | `sentence-transformers` | `tfidf` for an offline fallback without the model |
| `EMBEDDING_MODEL` | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` | Any Sentence-Transformers model |
| `INTENT_MODEL_PATH` | `models/fasttext_intent.ftz` | FastText intent model |
| `QDRANT_HOST` / `QDRANT_PORT` / `QDRANT_GRPC_PORT` | unset / 6333 / 6334 | Qdrant server; unset → embedded in-memory Qdrant |
| `QDRANT_PREFER_GRPC` | `true` | gRPC is faster than REST for single queries |
| `SEMANTIC_THRESHOLD` | `0.55` | Relevance gate: minimum meaning similarity (tuned on the dev split, `evaluation/tune_threshold.py`) |
| `MIN_KEYWORD_COVERAGE` | `0.67` | Relevance gate: share of query words a product must match on the keyword route (tuned with the threshold) |
| `TORCH_NUM_THREADS` | `1` | More threads increase latency under concurrent load |
| `ENV` | unset | `dev` enables `/index/rebuild` |
