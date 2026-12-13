"""
Regenerates data/click_logs.csv with a realistic, query-aware click model (v2).

Why: in the original generator (generate_data.py, section 4) every click went to a product sampled
at random from the whole catalog, independent of the query. That made click logs useless as a
relevance or ranking signal (a "Nike shoes" search could "click" a rice cooker).

v2 keeps search_logs.csv exactly as it is (including each search's clicked/purchased flags, so all
EDA funnel numbers are unchanged) and only decides *which* products were clicked:

  1. Re-create what the legacy engine showed for the query: keyword OR-match ranked by BM25
     (the same matching rule generate_data.py used to compute result_count).
  2. Grade those results with the engine-independent oracle (evaluation/oracle.py).
  3. Sample clicks with a position-based click model:
        P(click at rank r) ∝ examination(r) × attractiveness(grade)
     examination(r) = 0.85^(r-1); attractiveness = {0: 0.05, 1: 0.35, 2: 0.80}
  4. Add-to-cart and purchase follow the grade; if the search has purchased == 1, exactly one
     clicked product is purchased (the best-graded one is most likely).

Run:  python data/generate_click_logs.py
"""
import os
import random
import re
import sys

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluation.oracle import LogQueryParser, catalog_attributes, grade  # noqa: E402

SEED = 7
EXAMINATION = 0.85
ATTRACT = {0: 0.05, 1: 0.35, 2: 0.80}
CART = {0: 0.10, 1: 0.30, 2: 0.45}
BUY_WEIGHT = {0: 0.2, 1: 1.0, 2: 3.0}


def tokens(s):
    return re.findall(r"[a-z0-9&]+", str(s).lower())


def main():
    rng = random.Random(SEED)
    products = pd.read_csv(os.path.join(ROOT, "data", "products.csv"))
    logs = pd.read_csv(os.path.join(ROOT, "data", "search_logs.csv"))

    # the catalog as the legacy engine saw it (same filter as generate_data.py's clean_products)
    catalog = products.drop_duplicates(subset=["title", "brand", "category"]).dropna(subset=["brand"])
    catalog = catalog[catalog["price"] > 0].reset_index(drop=True)
    attrs = catalog_attributes(catalog)
    parser = LogQueryParser(attrs)
    docs = (catalog["title"].astype(str) + " " + catalog["brand"].astype(str) + " " +
            catalog["category"].astype(str)).map(tokens).tolist()
    bm25 = BM25Okapi(docs)

    cache = {}
    def legacy_results(q):
        if q not in cache:
            qt = [t for t in tokens(q.replace("under", " ")) if not t.isdigit()]
            scores = bm25.get_scores(qt) if qt else np.zeros(len(catalog))
            idx = [i for i in np.argsort(-scores, kind="stable")[:10] if scores[i] > 0]
            spec = parser.parse(q)
            g = grade(attrs, spec) if spec else np.zeros(len(catalog), dtype=int)
            cache[q] = (idx, g)
        return cache[q]

    rows, cid = [], 1
    clicked_searches = logs[(logs["clicked"] == 1) & logs["query"].notna()]
    for _, s in clicked_searches.iterrows():
        idx, g = legacy_results(s["query"])
        if not idx:
            continue
        weights = [EXAMINATION ** r * ATTRACT[int(g[i])] for r, i in enumerate(idx)]
        n_clicks = min(len(idx), rng.choice([1, 1, 1, 2, 2, 3]))
        chosen, pool, w = [], list(idx), list(weights)
        for _ in range(n_clicks):
            k = rng.choices(range(len(pool)), weights=w)[0]
            chosen.append(pool.pop(k))
            w.pop(k)
        buyer = None
        if s["purchased"] == 1:
            buyer = rng.choices(chosen, weights=[BUY_WEIGHT[int(g[i])] for i in chosen])[0]
        for i in chosen:
            bought = int(i == buyer)
            cart = 1 if bought else int(rng.random() < CART[int(g[i])])
            rows.append({"click_id": f"C{cid:07d}", "search_id": s["search_id"],
                         "product_id": catalog.loc[i, "product_id"], "clicked": 1,
                         "add_to_cart": cart, "purchased": bought})
            cid += 1

    clicks = pd.DataFrame(rows)
    out = os.path.join(ROOT, "data", "click_logs.csv")
    clicks.to_csv(out, index=False)

    # sanity: clicked products should now be relevant to their query far more often than chance
    rel = []
    for _, r in clicks.merge(logs[["search_id", "query"]], on="search_id").iterrows():
        _, g = legacy_results(r["query"])
        rel.append(int(g[catalog.index[catalog["product_id"] == r["product_id"]][0]]))
    rel = np.array(rel)
    print(f"wrote {out}: {clicks.shape}")
    print(f"clicked product relevant (grade>=1): {np.mean(rel >= 1):.1%}  exact (grade 2): {np.mean(rel == 2):.1%}")
    print(f"purchases: {clicks['purchased'].sum()} (search-level purchases: {int(logs['purchased'].sum())})")


if __name__ == "__main__":
    main()
