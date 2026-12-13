"""
The "before" system: a basic keyword search, like the default search box of many online stores.

How it works:
  - Every word of the query must appear in the product's title, brand or category
    (AND matching). Description text is not searched.
  - Words are compared almost literally: lower-cased, and a trailing plural "s" is ignored
    ("sandals" finds "sandal"). There is no spelling correction, no synonyms and no understanding
    of meaning, so "trainers", "womens" (without the apostrophe) or "headphnes" find nothing.
  - Price phrases are understood ("under 50", "below $50", "less than 50 dollars") and applied
    as a price filter, as most store searches do.
  - Matches are ranked by BM25, the standard keyword relevance score.

It is used twice: to replay the simulated search logs (data/generate_search_logs.py), which is
where the baseline zero-result rate comes from, and as the baseline in the evaluation.
"""
import re

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = {"a", "an", "the", "for", "and", "with", "in", "of", "to", "on", "my", "by"}
PRICE_RE = re.compile(r"\b(?:under|below|less than|cheaper than|upto|up to)\s*\$?\s*(\d+(?:\.\d+)?)"
                      r"\s*(?:dollars?|usd|bucks)?")


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9][a-z0-9'&+.-]*[a-z0-9]|[a-z0-9]", str(text).lower())


def stem(token: str) -> str:
    """'sandals' -> 'sandal', 'boxes' stays 'boxe' on both sides, so matching is still consistent."""
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def parse_query(query: str):
    """Split a query into keyword stems and an optional maximum price."""
    q = str(query).lower()
    price_max = None
    m = PRICE_RE.search(q)
    if m:
        price_max = float(m.group(1))
        q = q[:m.start()] + " " + q[m.end():]
    words = [stem(t) for t in tokenize(q) if t not in STOPWORDS]
    return words, price_max


class LegacyKeywordSearch:
    def __init__(self, products):
        self.products = products.reset_index(drop=True)
        self.prices = self.products["price"].to_numpy(dtype=float)
        docs = (self.products["title"].astype(str) + " " + self.products["brand"].astype(str) + " "
                + self.products["category"].astype(str))
        self.doc_tokens = [[stem(t) for t in tokenize(d)] for d in docs]
        self.index = {}
        for i, toks in enumerate(self.doc_tokens):
            for t in set(toks):
                self.index.setdefault(t, set()).add(i)
        self.bm25 = BM25Okapi(self.doc_tokens)

    def matches(self, query: str) -> np.ndarray:
        """Row numbers of every product that matches all query words (and the price limit)."""
        words, price_max = parse_query(query)
        if not words:
            return np.array([], dtype=int)
        hits = set.intersection(*(self.index.get(w, set()) for w in words))
        idx = np.array(sorted(hits), dtype=int)
        if price_max is not None and len(idx):
            idx = idx[self.prices[idx] <= price_max]
        return idx

    def search(self, query: str, top_k: int = 10):
        """Returns (number of matching products, row numbers of the top_k ranked matches)."""
        idx = self.matches(query)
        if len(idx) == 0:
            return 0, []
        words, _ = parse_query(query)
        scores = self.bm25.get_batch_scores(words, idx.tolist())
        order = np.argsort(-np.asarray(scores), kind="stable")[:top_k]
        return len(idx), idx[order].tolist()
