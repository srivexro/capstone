"""
SearchEngine: the production pipeline behind app/main.py.

    raw query
      -> normalize (lowercase, split glued tokens like "under11244")
      -> SymSpell typo correction + word segmentation ("nikemen" -> "nike men")
      -> intent classification (FastText, with rule overrides for service queries)
      -> constraint extraction (brand, colour, gender, price range) -> hard filters
      -> hybrid retrieval
           * dense:   Sentence-Transformers bi-encoder (DPR-style) embeddings in Qdrant,
                      queried with the constraint filters as Qdrant payload filters
           * lexical: BM25 + token coverage, with controlled synonym expansion
      -> relevance gate (semantic similarity threshold / lexical coverage)
      -> zero-result recovery chain (constraint relaxation, out-of-catalog detection)
      -> ranking: relevance + availability + smoothed historical purchase rate

Every step is reported back in the response so the API, the notebook and the dashboard can
show *why* a result set looks the way it does.
"""
import os
from functools import lru_cache
import re
import math
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from symspellpy import SymSpell, Verbosity
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient, models

logger = logging.getLogger("search-engine")

# ----------------------------------------------------------------------------- configuration
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")   # or "tfidf"
# multi-qa-MiniLM is a bi-encoder trained on query->passage pairs, i.e. the DPR retrieval setup,
# small enough for sub-30ms CPU inference.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
INTENT_MODEL_PATH = os.getenv("INTENT_MODEL_PATH", os.path.join("models", "fasttext_intent.ftz"))
QDRANT_HOST = os.getenv("QDRANT_HOST")    # e.g. "qdrant" under docker-compose; unset -> in-memory
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_GRPC_PORT = int(os.getenv("QDRANT_GRPC_PORT", "6334"))
# gRPC is faster than REST per call (~6 ms vs ~9 ms in Docker), which matters for the 30 ms budget
QDRANT_PREFER_GRPC = os.getenv("QDRANT_PREFER_GRPC", "true").lower() == "true"
# A small bi-encoder on one short query gains nothing from intra-op parallelism; extra threads
# only add contention. Measured in Docker over 500 logged queries (end-to-end p95):
# 8 threads 90 ms, 2 threads 48 ms, 1 thread 29 ms.
TORCH_THREADS = int(os.getenv("TORCH_NUM_THREADS", "1"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "products")

MAX_VALID_PRICE = 300_000
# Minimum cosine similarity for a dense-only hit to count as relevant. Below this the query is
# treated as out-of-catalog demand instead of returning unrelated products. Tuned on the dev split
# of data/eval_queries.csv (evaluation/tune_threshold.py): best dev nDCG@10 while still answering
# >= 80% of out-of-catalog queries with an honest empty result.
SEMANTIC_THRESHOLD = float(os.getenv("SEMANTIC_THRESHOLD", "0.35"))
MIN_KEYWORD_COVERAGE = 0.5
CANDIDATE_POOL = 100

W_SEMANTIC, W_KEYWORD = 0.6, 0.4                         # hybrid relevance fusion
W_RELEVANCE, W_AVAILABILITY, W_BEHAVIOR = 0.7, 0.15, 0.15  # final ranking

COLORS = {"black", "white", "blue", "red", "grey", "gray", "pink", "gold", "beige", "maroon",
          "yellow", "silver", "green", "navy", "olive"}
GENDER_WORDS = {"men": "men", "mens": "men", "man": "men", "male": "men", "boys": "men",
                "women": "women", "womens": "women", "woman": "women", "ladies": "women",
                "female": "women", "girls": "women"}
# Product-line names that imply a brand: "iphone" -> brand=apple + "smartphone".
BRAND_ALIASES = {"iphone": ("apple", "smartphone"), "macbook": ("apple", "laptop"),
                 "ipad": ("apple", "tablet"), "airpods": ("apple", "earbuds"),
                 "galaxy": ("samsung", "smartphone"), "thinkpad": ("lenovo", "laptop"),
                 "pavilion": ("hp", "laptop"), "inspiron": ("dell", "laptop")}
STOPWORDS = {"for", "with", "and", "the", "of", "in", "a", "an", "to", "on", "best", "new", "buy",
             "cheap", "online", "latest", "good", "top", "price", "rs", "inr", "rupees", "me", "my"}
PRICE_WORDS = {"under", "below", "less", "than", "upto", "up", "within", "max", "maximum",
               "above", "over", "more", "min", "minimum", "starting", "from", "between", "budget"}

# Service (non-product) intent: routed to help pages instead of the product index.
SERVICE_ROUTES = [
    ({"track", "tracking", "order", "orders", "cancel", "cancellation"}, "/help/orders"),
    ({"refund", "refunds"}, "/help/refunds"),
    ({"return", "returns", "policy"}, "/help/returns"),
    ({"emi", "payment", "payments", "cod", "cash"}, "/help/payments"),
    ({"delivery", "shipping", "charges"}, "/help/delivery"),
    ({"exchange"}, "/help/exchange"),
    ({"customer", "care", "support", "helpline", "contact"}, "/help/contact"),
]
SERVICE_TOKENS = set().union(*(toks for toks, _ in SERVICE_ROUTES))
SERVICE_TOKENS -= {"care"}  # "care" alone is ambiguous with skincare-style product queries


COMMON_ENGLISH_MIN_COUNT = 100_000_000   # corpus count in symspellpy's bundled English frequency list


@lru_cache(maxsize=1)
def common_english_words() -> frozenset:
    """Very frequent English words ("card", "machine", "camera"). A shopper who types one of these
    meant it, so it is never "corrected" into a catalog word one edit away ("card" -> "car")."""
    import symspellpy
    path = os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt")
    if not os.path.exists(path):
        return frozenset()
    with open(path, encoding="utf-8") as fh:
        return frozenset(w for w, c in (line.split() for line in fh) if int(c) >= COMMON_ENGLISH_MIN_COUNT)


def normalize_text(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9&\s\-\.]", " ", s)
    s = re.sub(r"(?<=[a-z])\.(?=\s|$)", " ", s)            # trailing dots, keep "2.5"
    # split glued words and numbers ("under11244" -> "under 11244"); keep "5g", "9kg", "m5"
    s = re.sub(r"([a-z]{3,})(\d{3,})", r"\1 \2", s)
    s = re.sub(r"(\d{3,})([a-z]{3,})", r"\1 \2", s)
    s = re.sub(r"[\-\s]+", " ", s)
    return s.strip()


def _tokens(s: str):
    return re.findall(r"[a-z0-9&]+", s.lower())


def _human_category(cat: str) -> str:
    return cat.replace("-", " ").lower()


@dataclass(frozen=True)
class Features:
    """Pipeline switches, used for ablation studies (all on in production)."""
    spelling: bool = True          # SymSpell correction + word segmentation
    intent_routing: bool = True    # service queries -> help-centre redirect
    filters: bool = True           # brand/colour/gender/price constraints as hard filters
    synonyms: bool = True          # controlled synonym expansion (lexical side)
    dense: bool = True             # Sentence-Transformers / Qdrant semantic retrieval
    relevance_gate: bool = True    # refuse weak matches -> "out_of_catalog" instead of junk
    relaxation: bool = True        # drop filters one by one when nothing matches
    behavior: bool = True          # purchase-rate signal in the final ranking


ALL_FEATURES = Features()


@dataclass
class Constraints:
    brand: Optional[str] = None          # canonical lowercase brand
    color: Optional[str] = None
    gender: Optional[str] = None         # "men" / "women"
    price_min: Optional[float] = None
    price_max: Optional[float] = None

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class ParsedQuery:
    raw: str
    normalized: str
    corrected: str
    corrections: dict
    constraints: Constraints
    core_tokens: list                    # tokens left after removing constraint words
    intent: str = "product_search"
    intent_confidence: float = 0.0
    intent_source: str = "rules"
    route: Optional[str] = None
    steps: list = field(default_factory=list)


class SearchEngine:
    def __init__(self, products: pd.DataFrame, data_dir: Optional[str] = None,
                 behavior_cutoff: Optional[str] = None, embedding_backend: str = EMBEDDING_BACKEND):
        """
        behavior_cutoff: ISO timestamp. If given, the click/purchase ranking signal only uses
        searches before it (avoids leakage when evaluating on a later time window).
        """
        self.data_dir = data_dir or os.getenv("DATA_DIR", "data")
        self.behavior_cutoff = behavior_cutoff
        self.embedding_backend = embedding_backend
        self.products = self._clean_products(products)
        self.n_products = len(self.products)
        self.semantic_threshold = SEMANTIC_THRESHOLD
        self.qdrant_server_mode = bool(QDRANT_HOST)
        self.qdrant = (QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, grpc_port=QDRANT_GRPC_PORT,
                                    prefer_grpc=QDRANT_PREFER_GRPC) if QDRANT_HOST
                       else QdrantClient(":memory:"))
        self.intent_model = None
        self._st_model = None
        self._indexed = False

    # ======================================================================= catalog cleaning
    def _clean_products(self, products: pd.DataFrame) -> pd.DataFrame:
        p = products.copy()
        p["title"] = p["title"].fillna("").astype(str).str.strip()
        p["description"] = p.get("description", "").fillna("").astype(str)
        p["category"] = p["category"].fillna("Other").astype(str).apply(
            lambda c: "-".join(w.capitalize() for w in re.split(r"[\s\-]+", c.strip()) if w))
        p["price"] = pd.to_numeric(p["price"], errors="coerce")
        p = p[(p["price"] > 0) & (p["price"] <= MAX_VALID_PRICE)]
        p["in_stock"] = pd.to_numeric(p.get("in_stock", 1), errors="coerce").fillna(1).astype(int)

        # Canonical brand spelling: the most frequent raw casing per lowercase brand.
        raw_brands = p["brand"].dropna().astype(str).str.strip()
        raw_brands = raw_brands[raw_brands != ""]
        canonical = (raw_brands.groupby(raw_brands.str.lower())
                     .agg(lambda s: s.value_counts().index[0]).to_dict())
        brands_by_len = sorted(canonical, key=len, reverse=True)

        def fix_brand(row):
            b = row["brand"]
            if isinstance(b, str) and b.strip():
                return canonical.get(b.strip().lower(), b.strip())
            t = row["title"].lower()
            for cand in brands_by_len:              # infer missing brand from the title prefix
                if t.startswith(cand + " "):
                    return canonical[cand]
            return "Unknown"

        p["brand"] = p.apply(fix_brand, axis=1)

        def fix_color(row):
            c = row.get("color")
            if isinstance(c, str) and c.strip():
                return c.strip().title()
            m = re.search(r"-\s*([A-Za-z]+)\s*$", row["title"])
            return m.group(1).title() if m and m.group(1).lower() in COLORS else "Unknown"

        p["color"] = p.apply(fix_color, axis=1)

        def product_type(row):
            t = re.sub(r"\s*-\s*[A-Za-z]+\s*$", "", row["title"])
            if t.lower().startswith(row["brand"].lower() + " "):
                t = t[len(row["brand"]) + 1:]
            return t.strip()

        p["product_type"] = p.apply(product_type, axis=1)
        p["gender"] = p["category"].str.extract(r"-(Men|Women)$", expand=False).str.lower().fillna("")

        p = p.drop_duplicates(subset=["title", "brand", "category"]).reset_index(drop=True)

        p["match_text"] = (p["title"] + " " + p["brand"] + " " + p["product_type"] + " " +
                           p["category"].apply(_human_category) + " " + p["color"]).apply(normalize_text)
        p["product_text"] = (p["match_text"] + " " + p["description"].apply(normalize_text))
        p["embed_text"] = p.apply(
            lambda r: f"{r['title']}. {r['product_type']} by {r['brand']}. "
                      f"Category: {_human_category(r['category'])}. Colour: {r['color']}.", axis=1)

        self.brand_canonical = {b.lower(): b for b in p["brand"].unique() if b != "Unknown"}
        # single-letter brands (e.g. "W") are too ambiguous to detect inside free text
        self.detectable_brands = sorted((b for b in self.brand_canonical if len(b) > 1),
                                        key=len, reverse=True)
        # brand as typed without spaces -> canonical brand ("uspolo" -> "us polo")
        self.glued_brands = {b.replace(" ", ""): b for b in self.detectable_brands if len(b) >= 2}
        self.title_vocab = set(_tokens(" ".join(p["match_text"])))
        self.catalog_vocab = set(_tokens(" ".join(p["product_text"])))
        self.match_token_sets = [set(_tokens(t)) for t in p["match_text"]]
        return p

    # ======================================================================= index building
    def build_index(self):
        self._build_synonyms()
        self._build_symspell()
        self._load_intent_model()
        self._build_embeddings()
        self._build_bm25()
        self._build_qdrant()
        self._build_behavior_signal()
        self._indexed = True

    def _build_symspell(self):
        """Dictionary = catalog vocabulary + query/price/service words + *clean* query-log vocabulary.

        Query-log tokens are only added when they are frequent and are NOT within edit distance of a
        catalog word (otherwise they are typos, e.g. "laptot"). This teaches SymSpell real but
        out-of-catalog demand words ("drone", "saree") so they are not "corrected" into catalog words.
        """
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        # Title/brand/type/category words outweigh templated description filler, so ties between
        # equally-distant candidates go to product words ("bse" -> "bose", not "use").
        freq = (pd.Series(_tokens(" ".join(self.products["match_text"]))).value_counts() * 10).add(
            pd.Series(_tokens(" ".join(self.products["description"].map(normalize_text)))).value_counts(),
            fill_value=0)
        for term, count in freq.items():
            if len(term) > 1 or term.isdigit():
                self.sym_spell.create_dictionary_entry(term, int(count))

        self.known_vocab = set(self.sym_spell.words)
        logs_path = os.path.join(self.data_dir, "search_logs.csv")
        if os.path.exists(logs_path):
            logs = pd.read_csv(logs_path, usecols=["query"])
            log_freq = pd.Series(_tokens(" ".join(logs["query"].dropna().astype(str).map(normalize_text))))
            log_freq = log_freq.value_counts()
            for term, count in log_freq.items():
                if count < 10 or term in self.known_vocab or term.isdigit() or len(term) < 3:
                    continue
                # a log word one edit away from a catalog word ("laptot") or a glued pair of known
                # words ("nikemen") is a typo, not new vocabulary
                self.known_vocab = set(self.sym_spell.words)
                _, kind = self._correct_token(term, allow_far=False)
                if kind is None:
                    self.sym_spell.create_dictionary_entry(term, int(count))

        # Query/service/price words must exist so they're never "corrected", but with a low count so
        # they don't win ties against catalog words ("acre" -> "acer", not "care").
        protected = (STOPWORDS | PRICE_WORDS | SERVICE_TOKENS | set(GENDER_WORDS) | COLORS |
                     set(BRAND_ALIASES) | {"care", "k", "g", "5g", "4g"})
        for term in self.synonym_map:
            protected |= set(_tokens(term))
        for t in protected:
            if t not in self.sym_spell.words:
                self.sym_spell.create_dictionary_entry(t, 5)
        self.known_vocab = set(self.sym_spell.words)

    @staticmethod
    def _max_ed(token: str) -> int:
        # Short words get edit distance 1 only: at distance 2 "saree" -> "care", "flux" -> "blue".
        return 1 if len(token) <= 5 else 2

    def _build_synonyms(self):
        self.synonym_map = {}
        path = os.path.join(self.data_dir, "synonym_dictionary.csv")
        if os.path.exists(path):
            syn = pd.read_csv(path)
            for _, r in syn.iterrows():
                a, b = normalize_text(str(r["term"])), normalize_text(str(r["canonical_synonym"]))
                if a and b and a != b:
                    self.synonym_map.setdefault(a, set()).add(b)
                    self.synonym_map.setdefault(b, set()).add(a)

    def _load_intent_model(self):
        self.intent_model = None
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidates = [INTENT_MODEL_PATH,
                      os.path.join(project_root, "models", "fasttext_intent.ftz"),
                      os.path.join(project_root, "models", "fasttext_intent.bin")]
        for path in candidates:
            if os.path.exists(path):
                try:
                    import fasttext
                    fasttext.FastText.eprint = lambda *a, **k: None   # silence load warning
                    self.intent_model = fasttext.load_model(path)
                    self.intent_model_path = path
                    logger.info("Loaded FastText intent model from %s", path)
                    return
                except Exception as exc:  # pragma: no cover - depends on environment
                    logger.warning("Could not load FastText model %s: %s", path, exc)
        logger.warning("No FastText intent model found; using rule-based intent only.")

    def _build_embeddings(self):
        texts = self.products["embed_text"].tolist()
        if self.embedding_backend == "sentence-transformers":
            try:
                import torch
                from sentence_transformers import SentenceTransformer
                torch.set_num_threads(TORCH_THREADS)
                self._st_model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
                self.embedding_model_name = EMBEDDING_MODEL
                self.product_embeddings = self._st_model.encode(
                    texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
                return
            except Exception as exc:
                logger.warning("Sentence-Transformers unavailable (%s); falling back to TF-IDF+SVD.", exc)
                self.embedding_backend = "tfidf"
        # Offline fallback (no model download possible): LSA embeddings.
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize as sk_normalize
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        m = self._tfidf.fit_transform([normalize_text(t) for t in texts])
        self._svd = TruncatedSVD(n_components=min(128, m.shape[1] - 1), random_state=42)
        self.product_embeddings = sk_normalize(self._svd.fit_transform(m))
        self.embedding_model_name = "tfidf-svd-128"

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        if self._st_model is not None:
            return self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        from sklearn.preprocessing import normalize as sk_normalize
        return sk_normalize(self._svd.transform(self._tfidf.transform([normalize_text(t) for t in texts])))

    def _build_bm25(self):
        self.bm25 = BM25Okapi([_tokens(t) for t in self.products["product_text"]])

    def _build_qdrant(self):
        if self.qdrant.collection_exists(COLLECTION):
            self.qdrant.delete_collection(COLLECTION)
        self.qdrant.create_collection(
            collection_name=COLLECTION,
            vectors_config=models.VectorParams(size=self.product_embeddings.shape[1],
                                               distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=i,
                vector=self.product_embeddings[i].tolist(),
                payload={
                    "product_id": r.product_id, "title": r.title, "category": r.category,
                    "brand": r.brand, "brand_lc": r.brand.lower(), "color_lc": r.color.lower(),
                    "gender": r.gender, "price": float(r.price), "in_stock": int(r.in_stock),
                },
            )
            for i, r in enumerate(self.products.itertuples(index=False))
        ]
        self.qdrant.upsert(collection_name=COLLECTION, points=points, wait=True)

    def _build_behavior_signal(self):
        """Laplace/Bayesian-smoothed purchase rate per product from click logs."""
        self.behavior = np.zeros(self.n_products)
        clicks_path = os.path.join(self.data_dir, "click_logs.csv")
        logs_path = os.path.join(self.data_dir, "search_logs.csv")
        if not os.path.exists(clicks_path):
            return
        clicks = pd.read_csv(clicks_path)
        if self.behavior_cutoff and os.path.exists(logs_path):
            logs = pd.read_csv(logs_path, usecols=["search_id", "timestamp"])
            clicks = clicks.merge(logs, on="search_id", how="left")
            clicks = clicks[pd.to_datetime(clicks["timestamp"]) < pd.Timestamp(self.behavior_cutoff)]
        clicks = clicks[clicks["clicked"] == 1]
        if clicks.empty:
            return
        agg = clicks.groupby("product_id").agg(n=("clicked", "size"), buys=("purchased", "sum"))
        prior = agg["buys"].sum() / agg["n"].sum()
        m = 5.0  # prior strength (pseudo-clicks)
        rate = (agg["buys"] + m * prior) / (agg["n"] + m)
        rates = self.products["product_id"].map(rate).fillna(prior).to_numpy()
        lo, hi = rates.min(), rates.max()
        self.behavior = (rates - lo) / (hi - lo) if hi > lo else np.zeros_like(rates)

    # ======================================================================= query understanding
    def _correct_token(self, tok: str, _depth: int = 0, allow_far: bool = True):
        if tok in self.known_vocab or tok.isdigit() or len(tok) <= 2 or re.search(r"\d", tok):
            return tok, None
        if tok in common_english_words():
            return tok, None
        hits = self.sym_spell.lookup(tok, Verbosity.TOP, max_edit_distance=self._max_ed(tok))
        if hits and hits[0].distance <= 1:
            return hits[0].term, "spelling"
        if tok in self.glued_brands:                 # multi-word brand typed without spaces
            return self.glued_brands[tok], "segmentation"
        # brand glued to the next word: "nikemen", "h&mjwomen", "pondsdskincare"
        if _depth == 0:
            for glued, b in sorted(self.glued_brands.items(), key=lambda kv: -len(kv[0])):
                if tok.startswith(glued) and len(tok) - len(glued) >= 3:
                    rest, _ = self._correct_token(tok[len(glued):], _depth=1)
                    if all(w in self.known_vocab for w in rest.split()):
                        return f"{b} {rest}", "segmentation"
        # other glued words: "metroosandals" -> "metro sandals"
        if len(tok) >= 7:
            seg = self.sym_spell.word_segmentation(tok, max_edit_distance=1)
            words = seg.corrected_string.split()
            if len(words) >= 2 and all(w in self.known_vocab and len(w) >= 3 for w in words) \
                    and seg.distance_sum <= len(words):
                return " ".join(words), "segmentation"
        if hits and allow_far:
            return hits[0].term, "spelling"
        return tok, None

    def correct_query(self, query: str):
        out, changes = [], {}
        for tok in normalize_text(query).split():
            fixed, kind = self._correct_token(tok)
            out.append(fixed)
            if kind and fixed != tok:
                changes[tok] = fixed
        return " ".join(out), changes

    def extract_constraints(self, q: str):
        """Returns (Constraints, remaining_core_tokens). q must be normalized/corrected."""
        c = Constraints()
        text = f" {q} "

        def num(s, k):
            v = float(s)
            return v * 1000 if k else v

        m = re.search(r"\bbetween\s+(\d+(?:\.\d+)?)\s*(k)?\s+(?:and|to)\s+(\d+(?:\.\d+)?)\s*(k)?\b", text)
        if m:
            c.price_min, c.price_max = num(m.group(1), m.group(2)), num(m.group(3), m.group(4))
            text = text.replace(m.group(0), " ")
        m = re.search(r"\b(?:under|below|less than|upto|up to|within|max|maximum|budget)\s+"
                      r"(?:rs\s*|inr\s*)?(\d+(?:\.\d+)?)\s*(k)?\b", text)
        if m:
            c.price_max = num(m.group(1), m.group(2))
            text = text.replace(m.group(0), " ")
        m = re.search(r"\b(?:above|over|more than|min|minimum|starting|from)\s+"
                      r"(?:rs\s*|inr\s*)?(\d+(?:\.\d+)?)\s*(k)?\b", text)
        if m:
            c.price_min = num(m.group(1), m.group(2))
            text = text.replace(m.group(0), " ")

        for b in self.detectable_brands:
            if re.search(rf"(?<![a-z0-9&]){re.escape(b)}(?![a-z0-9&])", text):
                c.brand = b
                text = re.sub(rf"(?<![a-z0-9&]){re.escape(b)}(?![a-z0-9&])", " ", text, count=1)
                break

        core = []
        for t in text.split():
            if t in BRAND_ALIASES:
                alias_brand, product_word = BRAND_ALIASES[t]
                if c.brand is None and alias_brand in self.brand_canonical:
                    c.brand = alias_brand
                core.append(product_word)
            elif t in COLORS and c.color is None:
                c.color = "grey" if t == "gray" else t
            elif t in GENDER_WORDS and c.gender is None:
                c.gender = GENDER_WORDS[t]
            elif t in STOPWORDS or t in PRICE_WORDS:
                continue
            else:
                core.append(t)
        return c, core

    def _service_route(self, tokens):
        toks = set(tokens)
        if not toks & SERVICE_TOKENS:
            return None
        # Only a service query if it has no product-ish content (brand / product word).
        product_words = {t for t in toks if t in self.title_vocab and t not in SERVICE_TOKENS
                         and t not in STOPWORDS and t not in {"care", "offer", "status", "number",
                                                               "options", "charges", "how"}}
        if product_words:
            return None
        for keys, route in SERVICE_ROUTES:
            if toks & keys:
                return route
        return "/help"

    def predict_intent(self, q: str, constraints: Constraints, core_tokens):
        route = self._service_route(_tokens(q))
        if route:
            return "non_product_service_query", 1.0, "rules", route
        label, conf, source = None, 0.0, "rules"
        if self.intent_model is not None:
            labels, probs = self.intent_model.predict(q)
            label, conf, source = labels[0].replace("__label__", ""), float(min(probs[0], 1.0)), "fasttext"
            # The classifier has seen very few service examples; never route a query with product
            # content away from the catalog on the model's word alone.
            if label == "non_product_service_query" and (core_tokens or constraints.brand):
                label, source = None, "rules"
            elif conf < 0.6:
                label, source = None, "rules"
            # the label must agree with what was actually extracted from the query
            elif label == "brand_search" and not constraints.brand:
                label, source = None, "rules"
            elif label == "price_filter" and constraints.price_min is None and constraints.price_max is None:
                label, source = None, "rules"
        if label is None:
            if constraints.price_min is not None or constraints.price_max is not None:
                label = "price_filter"
            elif constraints.brand and not core_tokens:
                label = "brand_search"
            elif constraints.color and not core_tokens:
                label = "attribute_search"
            else:
                label = "product_search"
            conf = conf if source == "fasttext" else 1.0
        return label, conf, source, None

    def parse(self, raw_query: str, f: Features = ALL_FEATURES) -> ParsedQuery:
        normalized = normalize_text(raw_query)
        corrected, corrections = self.correct_query(normalized) if f.spelling else (normalized, {})
        constraints, core = self.extract_constraints(corrected)
        intent, conf, source, route = self.predict_intent(corrected, constraints, core)
        if not f.intent_routing and route:
            intent, route = "product_search", None
        if not f.filters:
            # no query understanding: every word is just a keyword
            constraints = Constraints()
            core = [t for t in corrected.split() if t not in STOPWORDS and t not in PRICE_WORDS
                    and not t.isdigit()]
        pq = ParsedQuery(raw=raw_query, normalized=normalized, corrected=corrected,
                         corrections=corrections, constraints=constraints, core_tokens=core,
                         intent=intent, intent_confidence=round(conf, 3), intent_source=source,
                         route=route)
        if corrections:
            pq.steps.append("spelling_correction")
        return pq

    # ======================================================================= retrieval
    def _filter_mask(self, c: Constraints) -> np.ndarray:
        p = self.products
        mask = np.ones(len(p), dtype=bool)
        if c.brand:
            mask &= (p["brand"].str.lower() == c.brand).to_numpy()
        if c.color:
            mask &= (p["color"].str.lower() == c.color).to_numpy()
        if c.gender and (p["gender"] == c.gender).any():
            mask &= (p["gender"] == c.gender).to_numpy()
        if c.price_min is not None:
            mask &= (p["price"] >= c.price_min).to_numpy()
        if c.price_max is not None:
            mask &= (p["price"] <= c.price_max).to_numpy()
        return mask

    def _qdrant_filter(self, c: Constraints):
        must = []
        if c.brand:
            must.append(models.FieldCondition(key="brand_lc", match=models.MatchValue(value=c.brand)))
        if c.color:
            must.append(models.FieldCondition(key="color_lc", match=models.MatchValue(value=c.color)))
        if c.gender and (self.products["gender"] == c.gender).any():
            must.append(models.FieldCondition(key="gender", match=models.MatchValue(value=c.gender)))
        if c.price_min is not None or c.price_max is not None:
            must.append(models.FieldCondition(key="price", range=models.Range(gte=c.price_min,
                                                                               lte=c.price_max)))
        return models.Filter(must=must) if must else None

    def vector_search(self, query_vec, constraints: Constraints, limit: int = CANDIDATE_POOL):
        """Dense retrieval in Qdrant.

        Against a Qdrant server the constraints are pushed down as payload filters (evaluated in
        Rust, ~1 ms). Qdrant's embedded ":memory:" mode evaluates filters in pure Python (~15 ms on
        this catalog), so there we search unfiltered and apply the same constraints in NumPy.
        """
        qfilter = self._qdrant_filter(constraints) if self.qdrant_server_mode else None
        hits = self.qdrant.query_points(collection_name=COLLECTION, query=query_vec.tolist(),
                                        query_filter=qfilter, limit=limit).points
        return {h.id: float(h.score) for h in hits}

    def _expand(self, core_tokens):
        """Controlled synonym expansion: each core token -> {token} U synonyms (incl. 2-word terms)."""
        groups = []
        i = 0
        while i < len(core_tokens):
            two = " ".join(core_tokens[i:i + 2])
            if i + 1 < len(core_tokens) and two in self.synonym_map:
                groups.append({two} | self.synonym_map[two])
                i += 2
                continue
            t = core_tokens[i]
            groups.append({t} | self.synonym_map.get(t, set()))
            i += 1
        return groups

    def keyword_scores(self, core_tokens, use_synonyms: bool = True):
        """Returns (coverage, bm25, head_hit) arrays. coverage = share of query terms found in a
        product's title/brand/type/category/colour (a term also matches via its synonyms);
        head_hit = the query's head noun (last non-numeric term) matched."""
        n = self.n_products
        if not core_tokens:
            return np.ones(n), np.zeros(n), np.ones(n, dtype=bool)
        groups = self._expand(core_tokens) if use_synonyms else [{t} for t in core_tokens]
        coverage = np.zeros(n)
        head_hit = np.ones(n, dtype=bool)
        head_idx = max((i for i, g in enumerate(groups) if not any(t.isdigit() for t in g)), default=None)
        for i, g in enumerate(groups):
            g_tokens = [set(_tokens(term)) for term in g]
            hit = np.array([any(gt <= toks for gt in g_tokens) for toks in self.match_token_sets])
            coverage += hit
            if i == head_idx:
                head_hit = hit
        coverage /= len(groups)
        bm25_terms = sorted({t for g in groups for term in g for t in _tokens(term)})
        bm25 = self.bm25.get_scores(bm25_terms)
        return coverage, bm25, head_hit

    def keyword_search(self, query: str, top_k: int = 10) -> pd.DataFrame:
        """Legacy-style lexical baseline: BM25 on the raw normalized query, no understanding."""
        scores = self.bm25.get_scores(_tokens(normalize_text(query)))
        idx = [i for i in np.argsort(-scores)[:top_k] if scores[i] > 0]
        out = self.products.iloc[idx][["product_id", "title", "category", "brand", "price", "in_stock"]].copy()
        out["score"] = scores[idx]
        return out.reset_index(drop=True)

    def _strict_lexical_hits(self, raw_query: str) -> int:
        """How many products a strict keyword engine (all words must match, no typo fixing, no
        synonyms) would return for the raw query. 0 here = a classic zero-result search."""
        c, core = self.extract_constraints(normalize_text(raw_query))
        coverage, _, _ = self.keyword_scores(core, use_synonyms=False)
        return int(((coverage >= 1.0) & self._filter_mask(c)).sum())

    def _retrieve(self, pq: ParsedQuery, constraints: Constraints, query_vec, price_target=None,
                  f: Features = ALL_FEATURES):
        mask = self._filter_mask(constraints)
        if not mask.any():
            return None
        coverage, bm25, head_hit = self.keyword_scores(pq.core_tokens, use_synonyms=f.synonyms)
        if f.dense:
            sem = np.full(self.n_products, np.nan)
            for pid, score in self.vector_search(query_vec, constraints).items():
                sem[pid] = score
            # exact cosine for every candidate not returned by the ANN call (vectors are in memory)
            missing = np.isnan(sem)
            sem[missing] = self.product_embeddings[missing] @ query_vec
            sem = np.clip(sem, 0, 1)
        else:
            sem = np.zeros(self.n_products)

        if pq.core_tokens and f.relevance_gate:
            # the head noun (last word: "electric *scooter*") must match, not just a modifier
            lexical_ok = (coverage >= MIN_KEYWORD_COVERAGE) & head_hit
            semantic_ok = (sem >= self.semantic_threshold) if f.dense else np.zeros(self.n_products, bool)
            candidates = mask & (lexical_ok | semantic_ok)
        elif pq.core_tokens:
            # no gate: anything with any lexical or semantic signal is shown (legacy behaviour)
            candidates = mask & ((bm25 > 0) | (sem > 0))
        else:
            candidates = mask.copy()       # pure filter query: "nike", "red", "under 3000"
        if not candidates.any():
            return None

        bm25_max = bm25[candidates].max() if bm25[candidates].max() > 0 else 1.0
        keyword = coverage * (0.5 + 0.5 * bm25 / bm25_max)
        relevance = W_SEMANTIC * sem + W_KEYWORD * keyword if f.dense else keyword
        final = W_RELEVANCE * relevance + W_AVAILABILITY * self.products["in_stock"].to_numpy()
        if f.behavior:
            final = final + W_BEHAVIOR * self.behavior
        if price_target is not None:
            # price filter was relaxed: prefer items closest to the requested range
            lo, hi = price_target
            price = self.products["price"].to_numpy()
            gap = np.maximum(0, np.maximum((lo or 0) - price, price - (hi if hi is not None else np.inf)))
            scale = hi or lo or 1.0
            final = final + 0.5 / (1.0 + gap / scale)
        idx = np.where(candidates)[0]
        df = self.products.iloc[idx][["product_id", "title", "category", "brand", "color", "price",
                                      "in_stock"]].copy()
        df["semantic_score"] = sem[idx]
        df["keyword_score"] = keyword[idx]
        df["relevance"] = relevance[idx]
        df["final_score"] = final[idx]
        df["_semantic_only"] = ~((coverage[idx] >= MIN_KEYWORD_COVERAGE) & head_hit[idx])
        return df.sort_values("final_score", ascending=False)

    # ======================================================================= main entry point
    def search(self, raw_query: str, top_k: int = 10, features: Optional[Features] = None) -> dict:
        if not self._indexed:
            raise RuntimeError("Call build_index() first")
        f = features or ALL_FEATURES
        pq = self.parse(raw_query, f)
        base = {
            "normalized_query": pq.normalized, "corrected_query": pq.corrected,
            "corrections": pq.corrections, "intent": pq.intent,
            "intent_confidence": pq.intent_confidence, "intent_source": pq.intent_source,
            "constraints": pq.constraints.as_dict(), "relaxed_constraints": [],
            "redirect": None, "zero_result_reason": None, "recovery_applied": False,
            "recovery_steps": [], "result_count": 0, "products": [],
        }
        if pq.intent == "non_product_service_query":
            base.update(redirect=pq.route, zero_result_reason="service_query")
            return base

        # Constraints are enforced as filters, so the dense model only has to match the *product*
        # part of the query ("red saree" -> "saree"); otherwise colour/brand words inflate similarity.
        semantic_text = " ".join(pq.core_tokens) or pq.corrected or pq.normalized
        query_vec = self.embed(semantic_text)[0] if f.dense else None
        steps = list(pq.steps)

        # Recovery chain: strict constraints -> relax price -> colour -> brand -> gender
        constraints = Constraints(**pq.constraints.__dict__)
        results = self._retrieve(pq, constraints, query_vec, f=f)
        relaxed, price_target = [], None
        for attr in ("price", "color", "brand", "gender") if f.relaxation else ():
            if results is not None and len(results):
                break
            if attr == "price":
                if constraints.price_min is None and constraints.price_max is None:
                    continue
                price_target = (constraints.price_min, constraints.price_max)
                constraints.price_min = constraints.price_max = None
            else:
                if getattr(constraints, attr) is None:
                    continue
                setattr(constraints, attr, None)
            relaxed.append(attr)
            results = self._retrieve(pq, constraints, query_vec, price_target, f=f)
        if relaxed:
            steps.append("constraint_relaxation")

        if results is None or len(results) == 0:
            base.update(zero_result_reason="out_of_catalog", relaxed_constraints=relaxed,
                        recovery_steps=steps)
            return base

        top = results.head(top_k)
        if len(pq.core_tokens) and top["_semantic_only"].all():
            steps.append("semantic_match")
        if any(t in BRAND_ALIASES for t in pq.corrected.split()):
            steps.append("brand_alias")
        if any(len(self.synonym_map.get(t, ())) for t in pq.core_tokens):
            steps.append("synonym_expansion")

        strict_hits = self._strict_lexical_hits(raw_query)
        base.update(
            relaxed_constraints=relaxed,
            recovery_applied=bool(strict_hits == 0),
            recovery_steps=steps,
            result_count=len(top),
            products=[{
                "product_id": str(r.product_id), "title": r.title, "category": r.category,
                "brand": r.brand, "color": r.color, "price": float(r.price), "in_stock": int(r.in_stock),
                "relevance": round(float(r.relevance), 4), "score": round(float(r.final_score), 4),
            } for r in top.itertuples(index=False)],
        )
        return base

    # convenience for notebooks/evaluation: ranked product_id list
    def search_ids(self, raw_query: str, top_k: int = 10, features: Optional[Features] = None):
        return [p["product_id"] for p in self.search(raw_query, top_k=top_k, features=features)["products"]]
