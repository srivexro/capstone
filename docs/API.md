# Search API reference

FastAPI service in `app/main.py`. Version 2.1.0.

- Interactive docs (Swagger UI): `http://localhost:8000/docs` · ReDoc: `http://localhost:8000/redoc`
- Machine-readable spec: [`docs/openapi.json`](openapi.json). Regenerate it after changing the API:
  ```bash
  python -c "import json; from app.main import app; json.dump(app.openapi(), open('docs/openapi.json','w'), indent=2)"
  ```

| Method | Path | Purpose |
|---|---|---|
| GET | `/search` | Search products (query parameters) |
| POST | `/search` | Search products (JSON body) |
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
curl "http://localhost:8000/search?query=nik%20shose%20under%203000&top_k=2"
```

## `POST /search`

Same behaviour, with a JSON body:

```bash
curl -X POST http://localhost:8000/search \
     -H "Content-Type: application/json" \
     -d '{"query": "nik shose under 3000", "top_k": 2}'
```

### Response (`SearchResponse`)

```json
{
  "original_query": "nik shose under 3000",
  "normalized_query": "nik shose under 3000",
  "corrected_query": "nike shoes under 3000",
  "corrections": {"nik": "nike", "shose": "shoes"},
  "intent": "price_filter",
  "intent_confidence": 1.0,
  "intent_source": "fasttext",
  "constraints": {"brand": "nike", "price_max": 3000.0},
  "relaxed_constraints": [],
  "recovery_applied": true,
  "recovery_steps": ["spelling_correction", "synonym_expansion"],
  "zero_result_reason": null,
  "redirect": null,
  "result_count": 2,
  "products": [
    {"product_id": "P00028", "title": "Nike Sports Shoes - Blue", "category": "Footwear-Men",
     "brand": "Nike", "color": "Blue", "price": 2960.0, "in_stock": 1, "relevance": 0.7435, "score": 0.7261},
    {"product_id": "P00043", "title": "Nike Casual Shoes - Grey", "category": "Footwear-Men",
     "brand": "Nike", "color": "Grey", "price": 1800.0, "in_stock": 1, "relevance": 0.7311, "score": 0.7205}
  ],
  "latency_ms": 17.4
}
```

| Field | Type | Meaning |
|---|---|---|
| `original_query` | string | Query as received |
| `normalized_query` | string | Lower-cased, punctuation removed, letters and digits split (`under3000` → `under 3000`) |
| `corrected_query` | string | After spelling correction and word segmentation |
| `corrections` | object | Each changed token → its correction |
| `intent` | string | `product_search`, `category_search`, `brand_search`, `price_filter`, `attribute_search` or `non_product_service_query` |
| `intent_confidence` | number | Classifier confidence (0–1) |
| `intent_source` | string | `fasttext` (model) or `rules` (rule override) |
| `constraints` | object | Filters applied: `brand`, `color`, `gender`, `price_min`, `price_max` |
| `relaxed_constraints` | string[] | Filters dropped because nothing matched them, in the order dropped (price → color → brand → gender) |
| `recovery_applied` | boolean | A strict keyword engine would have returned nothing for this query, but the pipeline found products |
| `recovery_steps` | string[] | What helped: `spelling_correction` (incl. word segmentation), `brand_alias`, `synonym_expansion`, `semantic_match`, `constraint_relaxation` |
| `zero_result_reason` | string \| null | `service_query` or `out_of_catalog` when no products are returned |
| `redirect` | string \| null | Help-centre route for service questions |
| `result_count` | integer | Number of products returned |
| `products[]` | array | Ranked products (below) |
| `latency_ms` | number | Time spent in the search pipeline |

Product fields: `product_id`, `title`, `category`, `brand`, `color`, `price`, `in_stock` (0/1),
`relevance` (hybrid semantic + keyword match, 0–1) and `score` (final ranking score:
`0.70 × relevance + 0.15 × in_stock + 0.15 × smoothed purchase rate`).

### The three ways a search ends

| Outcome | How to recognise it | What the storefront should show |
|---|---|---|
| Products | `result_count > 0` | Results. If `corrections` is non-empty: "Showing results for *corrected_query*". If `relaxed_constraints` is non-empty: "No exact match; closest products shown". |
| Help question | `zero_result_reason = "service_query"`, `redirect` set | A link or redirect to the help page in `redirect` (`/help/orders`, `/help/returns`, `/help/refunds`, `/help/payments`, `/help/delivery`, `/help/exchange`, `/help/contact`) |
| Not sold here | `zero_result_reason = "out_of_catalog"` | An honest "we don't sell this yet" page. The API logs the query (`out_of_catalog_query`) as unmet demand for merchandising. |

Example of an out-of-catalog answer:
```json
{"original_query": "washing machine 9kg", "corrected_query": "washing machine 9kg", "corrections": {},
 "intent": "product_search", "constraints": {}, "relaxed_constraints": [], "recovery_applied": false,
 "zero_result_reason": "out_of_catalog", "redirect": null, "result_count": 0, "products": [], "...": "..."}
```

### Errors

| Status | When |
|---|---|
| 422 | `query` missing, empty, only whitespace or over 200 characters; `top_k` outside 1–50; malformed JSON body |
| 503 | The index is still being built (startup takes about a minute while the embedding model loads) |

---

## `GET /health`

```json
{"status": "ok", "products_indexed": 524,
 "embedding_model": "sentence-transformers/multi-qa-MiniLM-L6-cos-v1", "intent_model": "fasttext"}
```
Returns 503 until the index is ready. Docker uses it as the container health check.

## `GET /metrics`

Prometheus text format. Besides the default HTTP metrics from `prometheus-fastapi-instrumentator`:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `search_requests_total` | counter | | `/search` calls |
| `search_zero_result_total` | counter | `reason` = `out_of_catalog` / `service_query` | Searches that returned no products |
| `search_recovery_applied_total` | counter | | Searches a strict keyword engine would have failed |
| `search_intent_total` | counter | `intent` | Searches by predicted intent |
| `search_engine_latency_seconds` | histogram | | Time inside the pipeline; buckets around the 30 ms target |

The Grafana dashboard (`docker/grafana/dashboards/search_dashboard.json`) is built on these.

## `POST /index/rebuild`

Re-embeds the loaded catalog and rebuilds every index (useful after changing
the embedding model or the synonym list). Returns `{"status": "rebuilt", "n_products": 524}`.
Returns **403 unless `ENV=dev`** (set in `docker-compose.yml` for local use). Put it behind authentication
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
| `SEMANTIC_THRESHOLD` | `0.35` | Relevance gate (tuned on the dev split, `evaluation/tune_threshold.py`) |
| `TORCH_NUM_THREADS` | `1` | More threads increase latency under concurrent load |
| `ENV` | unset | `dev` enables `/index/rebuild` |
