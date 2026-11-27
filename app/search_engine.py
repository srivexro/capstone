"""
SearchEngine: wraps typo correction (SymSpell), intent classification (FastText),
query expansion, embeddings, vector search (Qdrant), keyword search (BM25 / optionally
Elasticsearch), zero-result recovery, and ranking into one class used by app/main.py.

This mirrors the logic developed and validated interactively in
notebooks/Capstone_Full_Pipeline.ipynb (Phases 4-11) but is refactored into a
production-shaped module.
"""
import os
import re
import math
from typing import Optional

import numpy as np
import pandas as pd
from symspellpy import SymSpell, Verbosity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize as sk_normalize
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

EMBED_DIM = 128
QDRANT_HOST = os.getenv("QDRANT_HOST")   # e.g. "qdrant" when running via docker-compose
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION = "products"

BRAND_COLORS = {"black", "white", "blue", "red", "grey", "pink", "gold", "beige",
                 "maroon", "yellow", "silver", "green", "navy", "olive"}
NON_PRODUCT_PHRASES = {"return policy", "track my order", "how to cancel order",
                        "customer care number", "refund status", "delivery charges",
                        "exchange offer", "emi options"}


def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _minmax(arr):
    arr = np.array(arr, dtype=float)
    if len(arr) == 0:
        return arr
    if arr.max() == arr.min():
        return np.ones_like(arr) if arr.max() > 0 else np.zeros_like(arr)
    return (arr - arr.min()) / (arr.max() - arr.min())


class SearchEngine:
    def __init__(self, products: pd.DataFrame):
        self.products = products.copy()
        self._clean_products()
        self.n_products = len(self.products)
        self.qdrant = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT) if QDRANT_HOST else QdrantClient(":memory:")

    # ------------------------------------------------------------------ setup
    def _clean_products(self):
        p = self.products
        p = p.drop_duplicates(subset=["title", "brand", "category"])
        p = p[(p["price"] > 0) & (p["price"] <= 300000)]
        p["brand"] = p["brand"].fillna("Unknown").astype(str).str.strip().str.title()
        p["description"] = p["description"].fillna("")
        p["title_norm"] = p["title"].apply(normalize_text)
        p["product_text"] = (
            p["title"].astype(str) + " " + p["description"].astype(str) + " " +
            p["category"].astype(str) + " " + p["brand"].astype(str)
        ).apply(normalize_text)
        self.products = p.reset_index(drop=True)
        self.brand_vocab = set(self.products["brand"].str.lower().unique())
        self.category_vocab = {c.split("-")[-1].lower() for c in self.products["category"].unique()}

    def build_index(self):
        self._build_symspell()
        self._build_embeddings()
        self._build_bm25()
        self._build_qdrant()
        self._build_synonyms()

    def _build_symspell(self):
        # IMPORTANT: the SymSpell dictionary must cover more than just product/catalog vocabulary,
        # or it will "correct" legitimate non-product words (e.g. "track", "order", "policy") into
        # the nearest catalog term, producing nonsense. We therefore also load historical query
        # vocabulary (search_logs.csv) when available, and explicitly seed known service-query
        # phrases at high frequency so they are never overwritten.
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        vocab_source = " ".join(self.products["product_text"])

        search_logs_path = os.path.join(os.getenv("DATA_DIR", "data"), "search_logs.csv")
        if os.path.exists(search_logs_path):
            try:
                logs = pd.read_csv(search_logs_path)
                vocab_source += " " + " ".join(logs["query"].dropna().astype(str))
            except Exception:
                pass

        tokens = re.findall(r"[a-z0-9]+", vocab_source.lower())
        freq = pd.Series(tokens).value_counts()
        freq = freq[freq.index.str.len() > 1]
        for term, count in freq.items():
            self.sym_spell.create_dictionary_entry(term, int(count))

        # Seed service-query vocabulary at high frequency so SymSpell never "corrects" these away.
        for phrase in NON_PRODUCT_PHRASES:
            for tok in phrase.split():
                self.sym_spell.create_dictionary_entry(tok, 100000)

    def _build_embeddings(self):
        # SANDBOX SUBSTITUTE for HuggingFace Sentence-Transformers (see notebook Phase 7 for rationale).
        # To use real sentence-transformers instead:
        #   from sentence_transformers import SentenceTransformer
        #   self._st_model = SentenceTransformer("all-MiniLM-L6-v2")
        #   self.embed = lambda texts: self._st_model.encode(texts, normalize_embeddings=True)
        self.tfidf = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), min_df=1)
        tfidf_matrix = self.tfidf.fit_transform(self.products["product_text"])
        self.svd = TruncatedSVD(n_components=min(EMBED_DIM, tfidf_matrix.shape[1] - 1), random_state=42)
        self.product_embeddings = sk_normalize(self.svd.fit_transform(tfidf_matrix))

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        norm_texts = [normalize_text(t) for t in texts]
        vecs = self.svd.transform(self.tfidf.transform(norm_texts))
        return sk_normalize(vecs)

    def _build_bm25(self):
        # SANDBOX SUBSTITUTE for Elasticsearch (same BM25 algorithm; see search_engine_elasticsearch.py
        # in this folder for a real ES client implementation).
        self.corpus_tokens = self.products["product_text"].str.split().tolist()
        self.bm25 = BM25Okapi(self.corpus_tokens)

    def _build_qdrant(self):
        self.qdrant.recreate_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=self.product_embeddings.shape[1], distance=Distance.COSINE),
        )
        points = [
            PointStruct(
                id=i,
                vector=self.product_embeddings[i].tolist(),
                payload={
                    "product_id": row["product_id"], "title": row["title"], "category": row["category"],
                    "brand": row["brand"], "price": float(row["price"]),
                    "in_stock": int(row.get("in_stock", 1)),
                },
            )
            for i, (_, row) in enumerate(self.products.iterrows())
        ]
        self.qdrant.upsert(collection_name=COLLECTION, points=points)

    def _build_synonyms(self, path: Optional[str] = None):
        self.synonym_map = {}
        path = path or os.path.join(os.getenv("DATA_DIR", "data"), "synonym_dictionary.csv")
        if os.path.exists(path):
            syn_df = pd.read_csv(path)
            for _, r in syn_df.iterrows():
                self.synonym_map.setdefault(str(r["term"]).lower(), set()).add(str(r["canonical_synonym"]).lower())
                self.synonym_map.setdefault(str(r["canonical_synonym"]).lower(), set()).add(str(r["term"]).lower())

    # --------------------------------------------------------------- pipeline
    def correct_query(self, query: str) -> str:
        corrected = []
        for tok in query.lower().split():
            if tok.isdigit():
                corrected.append(tok)
                continue
            suggestions = self.sym_spell.lookup(tok, Verbosity.CLOSEST, max_edit_distance=2)
            corrected.append(suggestions[0].term if suggestions else tok)
        return " ".join(corrected)

    def predict_intent(self, query: str) -> str:
        # Lightweight rule-based fallback used when no FastText model file is bundled at deploy time;
        # see notebooks/Capstone_Full_Pipeline.ipynb Phase 5 to train and load a real fasttext .bin model
        # (models/fasttext_intent.bin) via `fasttext.load_model(...)` instead.
        q = query.lower()
        if q in NON_PRODUCT_PHRASES:
            return "non_product_service_query"
        if "under" in q:
            return "price_filter"
        has_brand = any(b in q for b in self.brand_vocab)
        has_cat = any(c in q for c in self.category_vocab)
        if has_brand and has_cat:
            return "product_search"
        if has_brand:
            return "brand_search"
        if has_cat:
            return "category_search"
        if any(c in q for c in BRAND_COLORS):
            return "attribute_search"
        return "product_search"

    def extract_constraints(self, query: str) -> dict:
        q = normalize_text(query)
        tokens = q.split()
        constraints = {"brand": None, "category": None, "color": None, "price_max": None}
        for t in tokens:
            if t in self.brand_vocab and constraints["brand"] is None:
                constraints["brand"] = t
            if t in self.category_vocab and constraints["category"] is None:
                constraints["category"] = t
            if t in BRAND_COLORS and constraints["color"] is None:
                constraints["color"] = t
        m = re.search(r"under\s+(\d+)", q)
        if m:
            constraints["price_max"] = int(m.group(1))
        return constraints

    def expand_query(self, query: str, max_expansions: int = 3):
        tokens = normalize_text(query).split()
        expansions = set()
        for t in tokens:
            expansions |= self.synonym_map.get(t, set())
        expansions = list(expansions)[:max_expansions]
        if not expansions:
            return query
        return query + " " + " ".join(expansions)

    def vector_search(self, query: str, top_k: int = 10) -> pd.DataFrame:
        qvec = self.embed(query)[0]
        hits = self.qdrant.query_points(collection_name=COLLECTION, query=qvec.tolist(), limit=top_k).points
        if not hits:
            return pd.DataFrame(columns=["product_id", "title", "category", "brand", "price", "in_stock", "score"])
        return pd.DataFrame([{**h.payload, "score": h.score} for h in hits])

    def keyword_search(self, query: str, top_k: int = 10) -> pd.DataFrame:
        scores = self.bm25.get_scores(normalize_text(query).split())
        top_idx = np.argsort(-scores)[:top_k]
        result = self.products.iloc[top_idx][["product_id", "title", "category", "brand", "price"]].copy()
        result["in_stock"] = self.products.iloc[top_idx].get("in_stock", 1)
        result["bm25_score"] = scores[top_idx]
        return result[result["bm25_score"] > 0].reset_index(drop=True)

    def hybrid_search(self, query: str, top_k: int = 10, w_semantic: float = 0.6, w_keyword: float = 0.4,
                       candidate_pool: int = 50) -> pd.DataFrame:
        sem_df = self.vector_search(query, top_k=candidate_pool)
        kw_df = self.keyword_search(query, top_k=candidate_pool)
        merged = pd.merge(
            sem_df.rename(columns={"score": "sem_score"})[["product_id", "sem_score"]] if len(sem_df) else
            pd.DataFrame(columns=["product_id", "sem_score"]),
            kw_df[["product_id", "bm25_score"]] if len(kw_df) else pd.DataFrame(columns=["product_id", "bm25_score"]),
            on="product_id", how="outer",
        )
        if len(merged) == 0:
            return pd.DataFrame(columns=["product_id", "title", "category", "brand", "price", "in_stock", "hybrid_score"])
        merged["sem_score"] = merged["sem_score"].fillna(0)
        merged["bm25_score"] = merged["bm25_score"].fillna(0)
        merged = merged.merge(self.products[["product_id", "title", "category", "brand", "price"]], on="product_id", how="left")
        merged["hybrid_score"] = w_semantic * _minmax(merged["sem_score"]) + w_keyword * _minmax(merged["bm25_score"])
        merged["in_stock"] = 1
        return merged.sort_values("hybrid_score", ascending=False).head(top_k).reset_index(drop=True)

    def zero_result_recovery(self, raw_query: str, top_k: int = 10):
        q = normalize_text(raw_query)
        q_corrected = self.correct_query(q)
        intent = self.predict_intent(q_corrected)
        if intent == "non_product_service_query":
            return pd.DataFrame(), False
        q_expanded = self.expand_query(q_corrected)
        sem_results = self.vector_search(q_expanded, top_k=top_k)
        if len(sem_results):
            sem_results = sem_results[sem_results["score"] > 0.15]
        if len(sem_results) == 0:
            kw_results = self.keyword_search(q_expanded, top_k=top_k)
            return kw_results, len(kw_results) > 0
        return sem_results, True

    def search(self, raw_query: str, top_k: int = 10) -> dict:
        q_corrected = self.correct_query(normalize_text(raw_query))
        intent = self.predict_intent(q_corrected)

        if intent == "non_product_service_query":
            return {"corrected_query": q_corrected, "recovery_applied": False, "result_count": 0, "products": []}

        baseline = self.keyword_search(q_corrected, top_k=top_k)
        recovery_applied = False
        if len(baseline) == 0:
            results, recovered = self.zero_result_recovery(raw_query, top_k=top_k)
            recovery_applied = recovered
        else:
            results = self.hybrid_search(q_corrected, top_k=top_k)

        products_out = []
        for _, r in results.iterrows():
            products_out.append({
                "product_id": str(r["product_id"]), "title": str(r["title"]), "category": str(r["category"]),
                "brand": str(r["brand"]), "price": float(r["price"]), "in_stock": int(r.get("in_stock", 1)),
            })
        return {
            "corrected_query": q_corrected,
            "recovery_applied": recovery_applied,
            "result_count": len(products_out),
            "products": products_out,
        }
