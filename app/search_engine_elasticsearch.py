"""
Reference Elasticsearch keyword-search backend for Phase 9 (production deployment).

This is NOT wired into app/main.py by default because this sandbox cannot run an
Elasticsearch server (no Docker daemon here). It is provided as a drop-in replacement
for `SearchEngine.keyword_search()` (rank_bm25 substitute) — the BM25 ranking algorithm
is the same either way; this class simply delegates it to a real ES cluster instead of
computing it in-process.

Usage once an Elasticsearch server is available (e.g. via `docker compose --profile
elasticsearch up`):

    from app.search_engine_elasticsearch import ElasticsearchKeywordIndex
    es_index = ElasticsearchKeywordIndex(host="http://elasticsearch:9200")
    es_index.build_index(products_df)
    results = es_index.search("nike running shoes", top_k=10)

Then in SearchEngine, replace the `self.bm25` based `keyword_search()` method's body
with a call to `es_index.search(...)`.
"""
from typing import Optional
import pandas as pd

try:
    from elasticsearch import Elasticsearch
except ImportError:  # pragma: no cover - optional dependency
    Elasticsearch = None

INDEX_NAME = "products"

INDEX_MAPPING = {
    "mappings": {
        "properties": {
            "product_id": {"type": "keyword"},
            "title": {"type": "text"},
            "description": {"type": "text"},
            "category": {"type": "keyword"},
            "brand": {"type": "keyword"},
            "price": {"type": "float"},
            "in_stock": {"type": "integer"},
        }
    }
}


class ElasticsearchKeywordIndex:
    def __init__(self, host: str = "http://localhost:9200"):
        if Elasticsearch is None:
            raise ImportError("Install the `elasticsearch` package to use this backend.")
        self.client = Elasticsearch(host)

    def build_index(self, products: pd.DataFrame):
        if self.client.indices.exists(index=INDEX_NAME):
            self.client.indices.delete(index=INDEX_NAME)
        self.client.indices.create(index=INDEX_NAME, body=INDEX_MAPPING)

        actions = []
        for _, row in products.iterrows():
            actions.append({"index": {"_index": INDEX_NAME, "_id": row["product_id"]}})
            actions.append({
                "product_id": row["product_id"], "title": row["title"],
                "description": row.get("description", ""), "category": row["category"],
                "brand": row["brand"], "price": float(row["price"]),
                "in_stock": int(row.get("in_stock", 1)),
            })
        self.client.bulk(body=actions, refresh=True)

    def search(self, query: str, top_k: int = 10) -> pd.DataFrame:
        # multi_match with field boosting mirrors the "title + description + category + brand"
        # product_text weighting used by the BM25 substitute, so ranking behavior is comparable.
        body = {
            "size": top_k,
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["title^3", "brand^2", "category^2", "description"],
                    "fuzziness": "AUTO",  # ES-native typo tolerance, complements SymSpell (Phase 4)
                }
            },
        }
        resp = self.client.search(index=INDEX_NAME, body=body)
        hits = resp["hits"]["hits"]
        rows = [{**h["_source"], "es_score": h["_score"]} for h in hits]
        return pd.DataFrame(rows)
