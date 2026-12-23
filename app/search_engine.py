"""
SearchEngine: the production pipeline behind app/main.py.

    raw query
      -> normalize (lowercase, "women's" -> "womens", split glued numbers like "under50")
      -> SymSpell typo correction + word segmentation ("runningshoes" -> "running shoes")
      -> intent classification (FastText, with rule overrides for help questions)
      -> constraint extraction (brand, colour, gender, price) -> hard filters
      -> hybrid retrieval
           * dense:   Sentence-Transformers bi-encoder (DPR-style) embeddings in Qdrant,
                      queried with the constraint filters as Qdrant payload filters
           * lexical: BM25 + keyword coverage, with controlled synonym expansion
      -> relevance gate (semantic similarity threshold / keyword coverage)
      -> zero-result recovery chain (constraint relaxation, out-of-catalog detection)
      -> ranking: 0.70 relevance + 0.15 in stock + 0.15 popularity (real Amazon sales signal)

The vocabulary (brands, colours, product words) is learned from the catalog, not typed in.
Every step is reported back in the response so the API, the notebook and the dashboard can
show *why* a result set looks the way it does.
"""
import hashlib
import logging
import os
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient, models
from scipy import sparse
from symspellpy import SymSpell, Verbosity

from app.legacy_search import LegacyKeywordSearch

logger = logging.getLogger("search-engine")

# ----------------------------------------------------------------------------- configuration
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "sentence-transformers")   # or "tfidf"
# multi-qa-MiniLM is a bi-encoder trained on query->passage pairs, i.e. the DPR retrieval setup,
# small enough for sub-30ms CPU inference.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/multi-qa-MiniLM-L6-cos-v1")
EMBEDDING_CACHE_DIR = os.getenv("EMBEDDING_CACHE_DIR", os.path.join(PROJECT_ROOT, "models", "embeddings"))
INTENT_MODEL_PATH = os.getenv("INTENT_MODEL_PATH", os.path.join(PROJECT_ROOT, "models", "fasttext_intent.ftz"))
QDRANT_HOST = os.getenv("QDRANT_HOST")    # e.g. "qdrant" under docker-compose; unset -> in-memory
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_GRPC_PORT = int(os.getenv("QDRANT_GRPC_PORT", "6334"))
# gRPC is faster than REST per call (~6 ms vs ~9 ms in Docker), which matters for the 30 ms budget
QDRANT_PREFER_GRPC = os.getenv("QDRANT_PREFER_GRPC", "true").lower() == "true"
# A small bi-encoder on one short query gains nothing from intra-op parallelism; extra threads
# only add contention (measured in Docker: 8 threads p95 90 ms, 1 thread 29 ms).
TORCH_THREADS = int(os.getenv("TORCH_NUM_THREADS", "1"))
COLLECTION = os.getenv("QDRANT_COLLECTION", "products")

MAX_VALID_PRICE = 10_000
# Minimum cosine similarity for a dense-only hit to count as relevant. Below this the query is
# treated as out-of-catalog demand instead of returning unrelated products. Tuned on the dev split
# of the evaluation set (evaluation/tune_threshold.py). Rule: at most 1% of answerable dev queries
# may come back empty; within that, the most honest empty pages for products we do not sell.
SEMANTIC_THRESHOLD = float(os.getenv("SEMANTIC_THRESHOLD", "0.55"))
# Share of the query's words a product must contain to count as a keyword match (the head noun is
# always required). Tuned together with SEMANTIC_THRESHOLD.
MIN_KEYWORD_COVERAGE = float(os.getenv("MIN_KEYWORD_COVERAGE", "0.67"))
CANDIDATE_POOL = 100

W_SEMANTIC, W_KEYWORD = 0.6, 0.4                            # hybrid relevance fusion
W_RELEVANCE, W_AVAILABILITY, W_POPULARITY = 0.7, 0.15, 0.15  # final ranking

GENDER_WORDS = {"men": "men", "mens": "men", "man": "men", "male": "men", "boys": "men", "gents": "men",
                "women": "women", "womens": "women", "woman": "women", "ladies": "women", "lady": "women",
                "female": "women", "girls": "women"}
COLOR_ALIASES = {"gray": "grey", "multicolor": "multicolour", "maroon": "burgundy", "wine": "burgundy",
                 "cream": "ivory", "charcoal": "grey"}
# Grammar words never meant as a correction ("wath" is "watch", not "with"). Unlike STOPWORDS this leaves
# out words a shopper does misspell on purpose: "dollars", "good", "cheap".
FILLER_WORDS = {"a", "an", "and", "for", "i", "in", "me", "my", "of", "on", "some", "the", "to", "with"}
STOPWORDS = {"for", "with", "and", "the", "of", "in", "a", "an", "to", "on", "best", "new", "buy",
             "cheap", "online", "latest", "good", "top", "price", "dollars", "dollar", "usd", "bucks",
             "me", "my", "i", "some"}
PRICE_WORDS = {"under", "below", "less", "than", "upto", "up", "within", "max", "maximum",
               "above", "over", "more", "min", "minimum", "starting", "from", "between", "budget"}

# Help questions are routed to help pages instead of the product index. First match wins.
SERVICE_ROUTES = [
    ({"refund", "refunds"}, "/help/refunds"),
    ({"return", "returns", "policy", "warranty"}, "/help/returns"),
    ({"track", "tracking", "order", "orders", "cancel", "cancellation", "status", "package", "arrived"},
     "/help/orders"),
    ({"payment", "payments", "billing", "charged", "balance", "declined", "promo", "coupon"}, "/help/payments"),
    ({"shipping", "delivery", "deliver", "address"}, "/help/delivery"),
    ({"exchange"}, "/help/exchange"),
    ({"account", "login", "password"}, "/help/account"),
    ({"customer", "service", "support", "helpline", "contact", "us"}, "/help/contact"),
]
SERVICE_TOKENS = set().union(*(toks for toks, _ in SERVICE_ROUTES))
# words that often appear in help questions and also in product titles ("free", "card")
SERVICE_FILLER = {"how", "to", "is", "where", "what", "when", "can", "an", "item", "items", "free", "cost",
                  "change", "gift", "card", "failed", "number", "options", "charges", "check", "help", "get",
                  "has", "not", "does", "long", "take", "time", "start", "window", "damaged", "wrong",
                  "received", "phone", "talk", "late", "update", "method", "apply", "code", "working",
                  "different", "size", "reset", "problem", "claim", "do", "does", "did", "i", "my", "me",
                  "you", "your", "the", "a", "on", "for"}
BRAND_PLACEHOLDER = "brandname"   # what the intent classifier sees instead of a specific brand

# Corpus count in symspellpy's bundled English frequency list. A word at least this common ("crib",
# "blower", "router") is a real word: the shopper meant it, so it is never "corrected" into a catalog
# word one letter away ("rib", "flower", "outer"). Costs 0.5 points of typo accuracy, because a few
# typos happen to be real words, but stops unsold products from being turned into unrelated ones.
COMMON_ENGLISH_MIN_COUNT = 1_000_000
# A word shoppers search for often (10+ times in the logs) that is also a real English word ("mower")
# is real demand, not a typo, even when it is one letter away from a catalog word ("power").
LOG_WORD_ENGLISH_MIN_COUNT = 100_000
# A one-word brand is used as a brand *filter* only if most catalog titles containing the word belong
# to that brand. "Women" or "Method" as a brand fails this ("women" is in thousands of other titles),
# so the word stays an ordinary keyword. "LEGO" and "JBL" pass.
BRAND_FILTER_MIN_SHARE = 0.5


def _english_counts() -> dict:
    import symspellpy
    path = os.path.join(os.path.dirname(symspellpy.__file__), "frequency_dictionary_en_82_765.txt")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return {w: int(c) for w, c in (line.split() for line in fh)}


@lru_cache(maxsize=1)
def common_english_words() -> frozenset:
    """Common English words ("card", "crib", "router"). A shopper who types one of these meant it,
    so it is never "corrected" into a catalog word one edit away ("card" -> "car")."""
    return frozenset(w for w, c in _english_counts().items() if c >= COMMON_ENGLISH_MIN_COUNT)


def normalize_text(s) -> str:
    if not isinstance(s, str):
        return ""
    # fold accents: "Fjällräven" -> "fjallraven"
    s = "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = re.sub(r"[’‘`´]", "'", s)
    s = re.sub(r"(?<=[a-z])'s\b", "s", s)                    # "women's" -> "womens"
    s = re.sub(r"[^a-z0-9&\s\-\.]", " ", s)
    s = re.sub(r"(?<=[a-z])\.(?=\s|$)", " ", s)              # trailing dots, keep "2.5"
    # split glued words and numbers ("under50" -> "under 50"); keep "5g", "9kg", "m5"
    s = re.sub(r"\b(under|below|upto|over|above)(\d)", r"\1 \2", s)
    s = re.sub(r"([a-z]{3,})(\d{3,})", r"\1 \2", s)
    s = re.sub(r"(\d{3,})([a-z]{3,})", r"\1 \2", s)
    s = re.sub(r"[\-\s]+", " ", s)
    return s.strip()


IRREGULAR_FORMS = {"clothes": "clothing", "clothe": "clothing"}   # plural rule can't see these


def category_heads(category: str) -> str:
    """The head word of each part of a category name: "Laptop Accessories" -> "accessories",
    "Toys & Games" -> "toys games", "Men's Clothing" -> "clothing"."""
    parts = re.split(r"\s*(?:&|\band\b)\s*", str(category))
    return " ".join(part.split()[-1] for part in parts if part.split())


def stem(token: str) -> str:
    """Plural-insensitive matching: "sandals" and "sandal" are the same word."""
    if token in IRREGULAR_FORMS:
        return IRREGULAR_FORMS[token]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _tokens(s: str):
    return re.findall(r"[a-z0-9&]+", s.lower())


def _stems(s: str):
    return [stem(t) for t in _tokens(s)]


class BM25Index:
    """BM25 keyword relevance, precomputed as a sparse (products x words) matrix so one query
    costs a column lookup instead of a loop over every product (needed for the 30 ms budget)."""

    def __init__(self, docs, k1: float = 1.5, b: float = 0.75):
        self.vocab = {}
        rows, cols, vals = [], [], []
        lengths = np.array([len(d) for d in docs], dtype=float)
        for i, doc in enumerate(docs):
            counts = {}
            for t in doc:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(t, len(self.vocab)))
                vals.append(c)
        n = len(docs)
        tf = sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(self.vocab)), dtype=float)
        df = np.bincount(cols, minlength=len(self.vocab))
        idf = np.log((n - df + 0.5) / (df + 0.5) + 1.0)
        norm = k1 * (1 - b + b * lengths / max(lengths.mean(), 1e-9))
        tf = tf.tocoo()
        w = idf[tf.col] * tf.data * (k1 + 1) / (tf.data + norm[tf.row])
        self.weights = sparse.csc_matrix((w, (tf.row, tf.col)), shape=tf.shape)
        self.n = n

    def scores(self, terms) -> np.ndarray:
        ids = [self.vocab[t] for t in set(terms) if t in self.vocab]
        if not ids:
            return np.zeros(self.n)
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()


@dataclass(frozen=True)
class Features:
    """Pipeline switches, used for ablation studies (all on in production)."""
    spelling: bool = True          # SymSpell correction + word segmentation
    intent_routing: bool = True    # help questions -> help-centre redirect
    filters: bool = True           # brand/colour/gender/price constraints as hard filters
    synonyms: bool = True          # controlled synonym expansion (lexical side)
    dense: bool = True             # Sentence-Transformers / Qdrant semantic retrieval
    relevance_gate: bool = True    # refuse weak matches -> "out_of_catalog" instead of junk
    relaxation: bool = True        # drop filters one by one when nothing matches
    behavior: bool = True          # popularity signal (bought last month, reviews, stars) in ranking


ALL_FEATURES = Features()


@dataclass
class Constraints:
    brand: Optional[str] = None          # normalized lowercase brand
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
                 embedding_backend: str = EMBEDDING_BACKEND):
        self.data_dir = data_dir or os.getenv("DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
        self.embedding_backend = embedding_backend
        self.products = self._clean_products(products)
        self.n_products = len(self.products)
        self.semantic_threshold = SEMANTIC_THRESHOLD
        self.min_keyword_coverage = MIN_KEYWORD_COVERAGE
        # With QDRANT_HOST set (docker-compose) dense retrieval runs in the Qdrant server. Without it
        # (laptop, notebook, tests) the same exact cosine search runs in NumPy: qdrant-client's
        # embedded mode is a pure-Python loop (~25 ms per query at 16,000 products) with identical results.
        self.qdrant_server_mode = bool(QDRANT_HOST)
        self.qdrant = (QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, grpc_port=QDRANT_GRPC_PORT,
                                    prefer_grpc=QDRANT_PREFER_GRPC) if QDRANT_HOST else None)
        self.intent_model = None
        self._st_model = None
        self._indexed = False

    # ======================================================================= catalog preparation
    def _clean_products(self, products: pd.DataFrame) -> pd.DataFrame:
        """The catalog arrives cleaned by data/prepare_catalog.py; here we only guard against bad
        rows and build the text fields and vocabularies the search needs."""
        p = products.copy()
        for col, default in [("description", ""), ("brand", "Unbranded"), ("color", "Unknown"),
                             ("gender", "any"), ("product_type", ""), ("popularity", 0.5), ("in_stock", 1)]:
            if col not in p:
                p[col] = default
        for col in ["title", "description", "category", "brand", "color", "gender", "product_type"]:
            p[col] = p[col].fillna("").astype(str).str.strip()
        p.loc[p["brand"] == "", "brand"] = "Unbranded"
        p.loc[p["color"] == "", "color"] = "Unknown"
        p.loc[p["gender"] == "", "gender"] = "any"
        p["price"] = pd.to_numeric(p["price"], errors="coerce")
        p = p[(p["price"] > 0) & (p["price"] <= MAX_VALID_PRICE) & (p["title"] != "")]
        p["in_stock"] = pd.to_numeric(p["in_stock"], errors="coerce").fillna(1).astype(int)
        p["popularity"] = pd.to_numeric(p["popularity"], errors="coerce").fillna(0.5)
        p = p.drop_duplicates(subset=["product_id"]).reset_index(drop=True)

        brand_txt = p["brand"].where(p["brand"] != "Unbranded", "")
        color_txt = p["color"].where(p["color"] != "Unknown", "")
        p["match_text"] = (p["title"] + " " + brand_txt + " " + p["product_type"] + " " + p["category"]
                           + " " + color_txt).apply(normalize_text)
        p["product_text"] = p["match_text"] + " " + p["description"].apply(normalize_text)
        p["embed_text"] = [f"{t}. {pt}" + (f" by {b}" if b else "") + f". Category: {c}."
                           for t, pt, b, c in zip(p["title"], p["product_type"], brand_txt, p["category"])]

        # --- vocabularies learned from the catalog
        self.colors = {c.lower() for c in p["color"].unique() if c != "Unknown"}
        self.color_words = sorted(self.colors | set(COLOR_ALIASES), key=len, reverse=True)  # "rose gold" first
        brands = {normalize_text(b): b for b in p["brand"].unique() if b != "Unbranded"}
        self.brand_canonical = brands
        title_words = [set(_tokens(normalize_text(t))) for t in p["title"]]
        brand_lc = p["brand"].map(normalize_text).to_numpy()

        first_words = np.array([(_tokens(normalize_text(t)) or [""])[0] for t in p["title"]])
        reserved = set(GENDER_WORDS) | STOPWORDS | PRICE_WORDS | self.colors

        def distinctive(b):
            if " " in b:
                return True
            if b in reserved:
                return False
            has_word = np.fromiter((b in w for w in title_words), bool, len(title_words))
            if not has_word.any():
                return True
            # brand-like: mostly the learned brand, or mostly the first word of the title (where
            # sellers put the brand even when the brand rule did not learn it)
            return max((brand_lc[has_word] == b).mean(),
                       (first_words[has_word] == b).mean()) >= BRAND_FILTER_MIN_SHARE

        self.detectable_brands = sorted((b for b in brands if len(b) > 1 and distinctive(b)),
                                        key=len, reverse=True)
        self._brand_res = [(b, re.compile(rf"(?<![a-z0-9&]){re.escape(b)}(?![a-z0-9&])"))
                           for b in self.detectable_brands]
        # brand as typed without spaces -> brand ("oxogoodgrips" -> "oxo good grips")
        self.glued_brands = {b.replace(" ", ""): b for b in self.detectable_brands if len(b) >= 3}
        self.title_vocab = set(_tokens(" ".join(p["match_text"])))

        # --- arrays for fast filtering
        self._brand_lc = p["brand"].map(normalize_text).to_numpy()
        self._color_lc = p["color"].str.lower().to_numpy()
        self._gender = p["gender"].to_numpy()
        self._price = p["price"].to_numpy(dtype=float)
        self._in_stock = p["in_stock"].to_numpy()

        # --- inverted index of word stems (keyword coverage) and BM25 over title + description
        self._postings = {}
        for i, text in enumerate(p["match_text"]):
            for s in set(_stems(text)):
                self._postings.setdefault(s, []).append(i)
        self._postings = {s: np.array(ix, dtype=np.int32) for s, ix in self._postings.items()}
        # what each product IS: its product type and the head word of its category ("laptop stand" is a
        # stand; "Laptop Accessories" are accessories, not laptops). The query's head noun must match here
        # for a keyword match.
        self._type_postings = {}
        for i, text in enumerate((p["product_type"] + " " + p["category"].map(category_heads)).map(normalize_text)):
            for s in set(_stems(text)):
                self._type_postings.setdefault(s, []).append(i)
        self._type_postings = {s: np.array(ix, dtype=np.int32) for s, ix in self._type_postings.items()}
        return p

    # ======================================================================= index building
    def build_index(self):
        self._build_synonyms()
        self._build_symspell()
        self._load_intent_model()
        self._build_embeddings()
        self.bm25 = BM25Index([_stems(t) for t in self.products["product_text"]])
        if self.qdrant_server_mode:
            self._build_qdrant()
        self._build_popularity()
        self.legacy = LegacyKeywordSearch(self.products)
        self._indexed = True

    def _build_symspell(self):
        """Dictionary = catalog vocabulary + query/price/service words + *clean* query-log vocabulary.

        Query-log words are only added when they are frequent and are NOT one edit away from a catalog
        word (otherwise they are typos, e.g. "wathc"). This teaches SymSpell real but out-of-catalog
        demand words ("guitar", "mower") so they are not "corrected" into catalog words.
        """
        self.sym_spell = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        # Title/brand/type/category words outweigh templated description words, so ties between
        # equally-distant candidates go to product words.
        freq = (pd.Series(_tokens(" ".join(self.products["match_text"]))).value_counts() * 10).add(
            pd.Series(_tokens(" ".join(self.products["description"].map(normalize_text)))).value_counts(),
            fill_value=0)
        for term, count in freq.items():
            if len(term) > 1 or term.isdigit():
                self.sym_spell.create_dictionary_entry(term, int(count))
        # Seller titles contain typos too ("headphnes"). A word seen in only one or two titles that is
        # one edit away from a word at least 20x as common is a typo, not vocabulary.
        brand_words = {w for b in self.brand_canonical for w in b.split()}
        rare = [t for t, c in freq.items() if c <= 20 and len(t) >= 5 and not re.search(r"\d", t)
                and t not in brand_words]
        for term in rare:
            count = self.sym_spell.words.get(term, 0)
            if any(h.term != term and h.count >= 20 * count
                   for h in self.sym_spell.lookup(term, Verbosity.ALL, max_edit_distance=1)):
                self.sym_spell.delete_dictionary_entry(term)

        self.known_vocab = set(self.sym_spell.words)
        english = _english_counts()
        logs_path = os.path.join(self.data_dir, "search_logs.csv")
        if os.path.exists(logs_path):
            logs = pd.read_csv(logs_path, usecols=["query"])
            log_freq = pd.Series(_tokens(" ".join(logs["query"].dropna().astype(str).map(normalize_text))))
            for term, count in log_freq.value_counts().items():
                if count < 10 or term in self.known_vocab or term.isdigit() or len(term) < 3:
                    continue
                # a log word one edit away from a catalog word or a glued pair of known words is a typo
                _, kind = self._correct_token(term, allow_far=False)
                if kind is None or english.get(term, 0) >= LOG_WORD_ENGLISH_MIN_COUNT:
                    self.sym_spell.create_dictionary_entry(term, int(count))
                    self.known_vocab.add(term)

        # Query/service/price words must exist so they're never "corrected", but with a low count so
        # they don't win ties against catalog words.
        protected = (STOPWORDS | PRICE_WORDS | SERVICE_TOKENS | SERVICE_FILLER | set(GENDER_WORDS)
                     | set(self.color_words))
        for term in self.synonym_map:
            protected |= set(_tokens(term))
        for t in protected:
            for w in _tokens(t):
                if w not in self.sym_spell.words:
                    self.sym_spell.create_dictionary_entry(w, 5)
        self.known_vocab = set(self.sym_spell.words)

    @staticmethod
    def _max_ed(token: str) -> int:
        # Short words get edit distance 1 only: at distance 2 too many short words collide.
        return 1 if len(token) <= 5 else 2

    def _build_synonyms(self):
        self.synonym_map = {}
        path = os.path.join(self.data_dir, "synonym_dictionary.csv")
        if os.path.exists(path):
            syn = pd.read_csv(path)
            for a, b in zip(syn["term"], syn["canonical_synonym"]):
                a, b = normalize_text(str(a)), normalize_text(str(b))
                if a and b and a != b:
                    self.synonym_map.setdefault(a, set()).add(b)
                    self.synonym_map.setdefault(b, set()).add(a)

    def _load_intent_model(self):
        self.intent_model = None
        for path in [INTENT_MODEL_PATH, os.path.join(PROJECT_ROOT, "models", "fasttext_intent.bin")]:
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
                self._st_model = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
                self._st_model.max_seq_length = 128          # titles are short; keeps encoding fast
                self.embedding_model_name = EMBEDDING_MODEL
                self.product_embeddings = self._cached_embeddings(texts, torch)
                torch.set_num_threads(TORCH_THREADS)          # single-query inference: 1 thread is fastest
                return
            except Exception as exc:
                logger.warning("Sentence-Transformers unavailable (%s); falling back to TF-IDF+SVD.", exc)
                self.embedding_backend = "tfidf"
                self._st_model = None
        # Offline fallback (no model download possible): LSA embeddings.
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize as sk_normalize
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        m = self._tfidf.fit_transform([normalize_text(t) for t in texts])
        self._svd = TruncatedSVD(n_components=min(128, m.shape[1] - 1), random_state=42)
        self.product_embeddings = sk_normalize(self._svd.fit_transform(m))
        self.embedding_model_name = "tfidf-svd-128"

    def _cached_embeddings(self, texts, torch):
        """Product embeddings are cached on disk (keyed by model + texts): encoding 16,000 products
        takes a few minutes on a laptop CPU, loading the cache takes a second."""
        key = hashlib.sha1((EMBEDDING_MODEL + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:16]
        path = os.path.join(EMBEDDING_CACHE_DIR, f"products_{key}.npy")
        if os.path.exists(path):
            emb = np.load(path)
            if emb.shape[0] == len(texts):
                return emb
        torch.set_num_threads(max(1, os.cpu_count() or 1))   # batch encoding benefits from threads
        emb = self._st_model.encode(texts, batch_size=64, normalize_embeddings=True,
                                    show_progress_bar=False).astype(np.float32)
        try:
            os.makedirs(EMBEDDING_CACHE_DIR, exist_ok=True)
            np.save(path, emb)
        except OSError as exc:  # read-only file system (e.g. a locked-down container)
            logger.warning("Could not cache embeddings: %s", exc)
        return emb

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        if self._st_model is not None:
            return self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        from sklearn.preprocessing import normalize as sk_normalize
        return sk_normalize(self._svd.transform(self._tfidf.transform([normalize_text(t) for t in texts])))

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
                    "brand": r.brand, "brand_lc": self._brand_lc[i], "color_lc": self._color_lc[i],
                    "gender": r.gender, "price": float(r.price), "in_stock": int(r.in_stock),
                },
            )
            for i, r in enumerate(self.products.itertuples(index=False))
        ]
        for start in range(0, len(points), 1000):
            self.qdrant.upsert(collection_name=COLLECTION, points=points[start:start + 1000], wait=True)

    def _build_popularity(self):
        """Popularity ranking signal from the real catalog data (prepare_catalog.py: units bought last
        month, number of reviews and star rating, ranked within the category), scaled to 0-1."""
        pop = self.products["popularity"].to_numpy(dtype=float)
        lo, hi = pop.min(), pop.max()
        self.behavior = (pop - lo) / (hi - lo) if hi > lo else np.zeros_like(pop)

    # ======================================================================= query understanding
    def _correct_token(self, tok: str, _depth: int = 0, allow_far: bool = True):
        if tok in self.known_vocab or tok.isdigit() or len(tok) <= 2 or re.search(r"\d", tok):
            return tok, None
        if tok in common_english_words():
            return tok, None
        # A shopper never misspells a filler word on purpose, so "wath" means "watch", not "with" (filler
        # words are frequent in titles and would otherwise win). Closest candidates, best count first.
        hits = [h for h in self.sym_spell.lookup(tok, Verbosity.CLOSEST, max_edit_distance=self._max_ed(tok))
                if h.term not in FILLER_WORDS]
        if hits and hits[0].distance <= 1:
            return hits[0].term, "spelling"
        if tok in self.glued_brands:                 # multi-word brand typed without spaces
            return self.glued_brands[tok], "segmentation"
        # brand glued to the next word: "sonyheadphones"
        if _depth == 0:
            for glued, b in sorted(self.glued_brands.items(), key=lambda kv: -len(kv[0])):
                if tok.startswith(glued) and len(tok) - len(glued) >= 3:
                    rest, _ = self._correct_token(tok[len(glued):], _depth=1)
                    if all(w in self.known_vocab for w in rest.split()):
                        return f"{b} {rest}", "segmentation"
        # other glued words: "runningshoes" -> "running shoes"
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

        m = re.search(r"\bbetween\s+(\d+(?:\.\d+)?)\s+(?:and|to)\s+(\d+(?:\.\d+)?)\b", text)
        if m:
            c.price_min, c.price_max = float(m.group(1)), float(m.group(2))
            text = text.replace(m.group(0), " ")
        m = re.search(r"\b(?:under|below|less than|upto|up to|within|max|maximum|budget)\s+(\d+(?:\.\d+)?)\b",
                      text)
        if m:
            c.price_max = float(m.group(1))
            text = text.replace(m.group(0), " ")
        m = re.search(r"\b(?:above|over|more than|min|minimum|starting|from)\s+(\d+(?:\.\d+)?)\b", text)
        if m:
            c.price_min = float(m.group(1))
            text = text.replace(m.group(0), " ")
        if c.price_min is not None and c.price_max is not None and c.price_min > c.price_max:
            c.price_min, c.price_max = c.price_max, c.price_min      # "between 100 and 10"

        for b, pattern in self._brand_res:
            if pattern.search(text):
                c.brand = b
                text = pattern.sub(" ", text, count=1)
                break

        for col in self.color_words:                     # multi-word colours first ("rose gold")
            if re.search(rf"\b{re.escape(col)}\b", text):
                c.color = COLOR_ALIASES.get(col, col)
                text = re.sub(rf"\b{re.escape(col)}\b", " ", text)      # every repeat: "black black"
                break

        core = []
        for t in text.split():
            if t in GENDER_WORDS and c.gender is None:
                c.gender = GENDER_WORDS[t]
            elif t in STOPWORDS or t in PRICE_WORDS or t in GENDER_WORDS:
                continue
            else:
                core.append(t)
        return c, core

    def _service_route(self, tokens):
        toks = set(tokens)
        if not toks & SERVICE_TOKENS:
            return None
        # Only a help question if it has no product content (brand / product word).
        product_words = {t for t in toks if t in self.title_vocab and t not in SERVICE_TOKENS
                         and t not in STOPWORDS and t not in SERVICE_FILLER}
        if product_words:
            return None
        for keys, route in SERVICE_ROUTES:
            if toks & keys:
                return route
        return "/help"

    def intent_text(self, q: str, constraints: Constraints) -> str:
        """The text the intent classifier sees: the corrected query with the brand replaced by a
        placeholder, so "fintie" and "sony" look the same to it (it cannot know every brand name,
        the brand list can)."""
        if constraints.brand:
            q = re.sub(rf"(?<![a-z0-9&]){re.escape(constraints.brand)}(?![a-z0-9&])", BRAND_PLACEHOLDER, q,
                       count=1)
        return q

    def predict_intent(self, q: str, constraints: Constraints, core_tokens):
        route = self._service_route(_tokens(q))
        if route:
            return "non_product_service_query", 1.0, "rules", route
        label, conf, source = None, 0.0, "rules"
        if self.intent_model is not None:
            labels, probs = self.intent_model.predict(self.intent_text(q, constraints))
            label, conf, source = labels[0].replace("__label__", ""), float(min(probs[0], 1.0)), "fasttext"
            # never send a query with product content away from the catalog on the model's word alone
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
            elif constraints.color or constraints.gender:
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
        mask = np.ones(self.n_products, dtype=bool)
        if c.brand:
            mask &= self._brand_lc == c.brand
        if c.color:
            mask &= self._color_lc == c.color
        if c.gender:
            mask &= np.isin(self._gender, [c.gender, "unisex", "any"])
        if c.price_min is not None:
            mask &= self._price >= c.price_min
        if c.price_max is not None:
            mask &= self._price <= c.price_max
        return mask

    def _qdrant_filter(self, c: Constraints):
        must = []
        if c.brand:
            must.append(models.FieldCondition(key="brand_lc", match=models.MatchValue(value=c.brand)))
        if c.color:
            must.append(models.FieldCondition(key="color_lc", match=models.MatchValue(value=c.color)))
        if c.gender:
            must.append(models.FieldCondition(key="gender",
                                              match=models.MatchAny(any=[c.gender, "unisex", "any"])))
        if c.price_min is not None or c.price_max is not None:
            must.append(models.FieldCondition(key="price", range=models.Range(gte=c.price_min,
                                                                               lte=c.price_max)))
        return models.Filter(must=must) if must else None

    def vector_search(self, query_vec, constraints: Constraints, limit: int = CANDIDATE_POOL,
                      mask: Optional[np.ndarray] = None):
        """Dense retrieval: the `limit` products most similar to the query that pass the filters.

        In the Qdrant server the constraints are pushed down as payload filters. Without a server
        the identical exact search runs in NumPy over the filtered products.
        Returns {row index: cosine similarity}.
        """
        if self.qdrant_server_mode:
            # only ids and scores are used: fetching 100 payloads took longer than the search itself
            hits = self.qdrant.query_points(collection_name=COLLECTION, query=query_vec.tolist(),
                                            query_filter=self._qdrant_filter(constraints), limit=limit,
                                            with_payload=False).points
            return {h.id: float(h.score) for h in hits}
        idx = np.where(self._filter_mask(constraints) if mask is None else mask)[0]
        sims = self.product_embeddings[idx] @ query_vec
        top = np.argsort(-sims, kind="stable")[:limit]
        return {int(idx[i]): float(sims[i]) for i in top}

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

    def _term_hits(self, term: str) -> np.ndarray:
        """Products whose title/brand/type/category/colour contain every word of `term`."""
        hit = None
        for s in _stems(term):
            ix = self._postings.get(s)
            if ix is None:
                return np.array([], dtype=np.int32)
            hit = ix if hit is None else np.intersect1d(hit, ix, assume_unique=True)
        return hit if hit is not None else np.array([], dtype=np.int32)

    def keyword_scores(self, core_tokens, use_synonyms: bool = True):
        """Returns (coverage, bm25, head_hit) arrays. coverage = share of query terms found in a
        product's title/brand/type/category/colour (a term also matches via its synonyms);
        head_hit = the query's head noun (last non-numeric word) is what the product IS: its product
        type or category. "laptop" matches laptops, not a "Laptop Stand" (a stand)."""
        n = self.n_products
        if not core_tokens:
            return np.ones(n), np.zeros(n), np.ones(n, dtype=bool)
        groups = self._expand(core_tokens) if use_synonyms else [{t} for t in core_tokens]
        coverage = np.zeros(n)
        head_hit = np.ones(n, dtype=bool)
        head_idx = max((i for i, g in enumerate(groups) if not any(t.isdigit() for t in g)), default=None)
        for i, g in enumerate(groups):
            hit = np.zeros(n, dtype=bool)
            for term in g:
                hit[self._term_hits(term)] = True
            coverage += hit
            if i == head_idx:
                head_hit = np.zeros(n, dtype=bool)
                for term in g:
                    ix = self._type_postings.get(stem(term.split()[-1]))
                    if ix is not None:
                        head_hit[ix] = True
                head_hit &= hit
        coverage /= len(groups)
        bm25 = self.bm25.scores([s for g in groups for term in g for s in _stems(term)])
        return coverage, bm25, head_hit

    def keyword_search(self, query: str, top_k: int = 10) -> pd.DataFrame:
        """The old keyword search (app/legacy_search.py): the "before" baseline."""
        _, idx = self.legacy.search(query, top_k=top_k)
        out = self.products.iloc[idx][["product_id", "title", "category", "brand", "price", "in_stock"]].copy()
        return out.reset_index(drop=True)

    def baseline_search(self, query: str, top_k: int = 10) -> dict:
        """The old keyword search, in the same product format as search(), for side-by-side comparisons."""
        n, idx = self.legacy.search(query, top_k=top_k)
        cols = ["product_id", "title", "category", "brand", "price", "in_stock", "image_url", "product_url"]
        rows = self.products.iloc[idx].reindex(columns=cols)
        products = [{**{k: r[k] for k in cols[:6]}, "price": float(r["price"]), "in_stock": int(r["in_stock"]),
                     "image_url": r["image_url"] or None, "product_url": r["product_url"] or None}
                    for _, r in rows.fillna("").iterrows()]
        return {"result_count": int(n), "products": products}

    def _retrieve(self, pq: ParsedQuery, constraints: Constraints, query_vec, price_target=None,
                  f: Features = ALL_FEATURES):
        """Returns None (nothing relevant) or a dict of arrays for the candidates, best first."""
        mask = self._filter_mask(constraints)
        if not mask.any():
            return None
        coverage, bm25, head_hit = self.keyword_scores(pq.core_tokens, use_synonyms=f.synonyms)
        dense_hit = np.zeros(self.n_products, dtype=bool)
        if f.dense:
            # Dense retrieval (Qdrant) proposes the nearest products; keyword matches are scored with
            # the same cosine similarity (one matrix product, the vectors are in memory) so both
            # kinds of candidate are ranked on one scale.
            sem = self.product_embeddings @ query_vec
            for pid, score in self.vector_search(query_vec, constraints, mask=mask).items():
                sem[pid] = score
                dense_hit[pid] = True
            sem = np.clip(sem, 0, 1)
        else:
            sem = np.zeros(self.n_products)

        # the head noun (last word: "running *shoes*") must match, not just a modifier
        lexical_ok = (coverage >= self.min_keyword_coverage - 1e-9) & head_hit
        if pq.core_tokens and f.relevance_gate:
            # a product found only by meaning must be among the nearest and clear the threshold
            semantic_ok = dense_hit & (sem >= self.semantic_threshold)
            candidates = mask & (lexical_ok | semantic_ok)
        elif pq.core_tokens:
            # no gate: anything with any lexical or semantic signal is shown (legacy behaviour)
            candidates = mask & ((bm25 > 0) | dense_hit)
        else:
            candidates = mask.copy()       # pure filter query: "lego", "black", "under 30"
        if not candidates.any():
            return None

        idx = np.where(candidates)[0]
        bm25_max = bm25[idx].max() if bm25[idx].max() > 0 else 1.0
        keyword = coverage[idx] * (0.5 + 0.5 * bm25[idx] / bm25_max)
        relevance = W_SEMANTIC * sem[idx] + W_KEYWORD * keyword if f.dense else keyword
        final = W_RELEVANCE * relevance + W_AVAILABILITY * self._in_stock[idx]
        if f.behavior:
            final = final + W_POPULARITY * self.behavior[idx]
        if price_target is not None:
            # price filter was relaxed: prefer items closest to the requested range
            lo, hi = price_target
            price = self._price[idx]
            gap = np.maximum(0, np.maximum((lo or 0) - price, price - (hi if hi is not None else np.inf)))
            scale = hi or lo or 1.0
            final = final + 0.5 / (1.0 + gap / scale)
        order = np.argsort(-final, kind="stable")
        return {"idx": idx[order], "semantic": sem[idx][order], "keyword": keyword[order],
                "relevance": relevance[order], "final": final[order],
                "semantic_only": ~lexical_ok[idx][order]}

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
        if not pq.core_tokens and not any(pq.constraints.as_dict().values()):
            # nothing to search for ("the", "$$$", emoji): an empty page that says so, not the whole catalog
            base.update(zero_result_reason="no_search_terms")
            return base

        # Constraints are enforced as filters, so the dense model only has to match the *product*
        # part of the query ("black backpack" -> "backpack"); otherwise colour/brand words inflate
        # similarity.
        semantic_text = " ".join(pq.core_tokens) or pq.corrected or pq.normalized
        query_vec = self.embed(semantic_text)[0] if f.dense else None
        steps = list(pq.steps)

        # Recovery chain: strict constraints -> relax price -> colour -> brand -> gender
        constraints = Constraints(**pq.constraints.__dict__)
        results = self._retrieve(pq, constraints, query_vec, f=f)
        relaxed, price_target = [], None
        for attr in ("price", "color", "brand", "gender") if f.relaxation else ():
            if results is not None:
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

        if results is None:
            base.update(zero_result_reason="out_of_catalog", relaxed_constraints=relaxed,
                        recovery_steps=steps)
            return base

        k = min(top_k, len(results["idx"]))
        if pq.core_tokens and results["semantic_only"][:k].all():
            steps.append("semantic_match")
        if f.synonyms and any(len(g) > 1 for g in self._expand(pq.core_tokens)):
            steps.append("synonym_expansion")

        rows = self.products.iloc[results["idx"][:k]]
        base.update(
            relaxed_constraints=relaxed,
            # a "recovered" search: the old keyword search would have shown nothing
            recovery_applied=bool(self.legacy.matches(raw_query).size == 0),
            recovery_steps=steps,
            result_count=k,
            products=[{
                "product_id": str(r.product_id), "title": r.title, "category": r.category,
                "brand": r.brand, "color": r.color, "price": float(r.price), "in_stock": int(r.in_stock),
                "relevance": round(float(rel), 4), "score": round(float(sc), 4),
                "image_url": getattr(r, "image_url", "") or None, "product_url": getattr(r, "product_url", "") or None,
            } for r, rel, sc in zip(rows.itertuples(index=False), results["relevance"][:k],
                                    results["final"][:k])],
        )
        return base

    # convenience for notebooks/evaluation: ranked product_id list
    def search_ids(self, raw_query: str, top_k: int = 10, features: Optional[Features] = None):
        return [p["product_id"] for p in self.search(raw_query, top_k=top_k, features=features)["products"]]
