"""
Builds data/eval_queries.csv: the labelled evaluation set.

Each row is a query, the hidden spec of what the shopper wanted (see evaluation/oracle.py), its query
family and what the right answer looks like:
    expected = "results"   a product query: graded by the oracle
    expected = "zero"      a product the store does not sell: the right answer is an honest empty page
    expected = "redirect"  a help question: the right answer is the help page, no products

Two sources:
1. Logged queries (data/simulation_truth/query_specs.csv): a stratified sample of every family of
   the simulated search log (type, phrase, brand, price, typo, glued, synonym, ...), plus all the
   out-of-catalog products and help questions.
2. Held-out queries that appear in NO log and NO dictionary, to test generalisation:
       synonym_heldout   everyday words for products we sell, missing from data/synonym_dictionary.csv
                         ("sneaks", "trousers"); only the meaning-based (dense) search can help
       ooc_heldout       more products we do not sell ("microwave oven", "piano")
       service_heldout   new help-question phrasings ("where is my refund")

The set is split 50/50 into dev and test within each family: settings are tuned on dev only and
results are reported on test only, so the reported numbers are not tuned to the questions.

Run:  python -m evaluation.build_test_set
"""
import json
import os
import re

import numpy as np
import pandas as pd

from evaluation.oracle import RelevanceJudge, canon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
SEED = 2026

# queries sampled per family from the log (all of them if the family is smaller)
N_PER_FAMILY = {"type": 40, "phrase": 40, "category": 37, "gender_type": 40, "brand": 40, "brand_type": 40,
                "color_type": 40, "price": 40, "combo": 40, "synonym": 52, "typo": 80, "glued": 40,
                "out_of_catalog": 40, "service": 42}

SYNONYM_HELDOUT = [
    ("sneaks", "sneaker"), ("kicks", "sneaker"), ("runners", "running shoe"), ("cans", "headphone"),
    ("earphones", "earbud"), ("trousers", "pant"), ("yoga pants", "legging"), ("parka", "jacket"),
    ("pullover", "sweater"), ("suitcase", "luggage"), ("carry on bag", "luggage"), ("weekender bag", "duffel"),
    ("billfold wallet", "wallet"), ("phone charger", "charger"), ("power brick", "portable charger"),
    ("skillet", "pan"), ("face cream", "moisturizer"), ("stuffed animal", "plush"), ("soft toy", "plush"),
    ("lego bricks", "building set"), ("jump rope", "jump rope"), ("exercise mat", "yoga mat"),
    ("hand weights", "dumbbell"), ("sports watch", "watch"), ("ladies handbag", "handbag"),
    ("school bag", "backpack"), ("tote", "tote bag"), ("phone case", "case"), ("noise canceling headset", "headphone"),
    ("cooking pot", "pot"),
]
OOC_HELDOUT = [
    "microwave oven", "ceiling fan", "dishwasher", "piano", "golf cart", "bed frame", "bookshelf",
    "refrigerator", "power drill", "aquarium", "bird cage", "car battery", "motor oil", "red wine",
    "printer ink", "wifi router", "nintendo switch", "projector", "smart thermostat", "baby crib",
    "diapers", "cat tree", "chainsaw", "snow blower", "air purifier", "space heater", "sewing machine",
    "electric scooter", "hot tub", "kitchen sink",
]
SERVICE_HELDOUT = [
    "where is my refund", "how do i track my package", "change my password", "talk to an agent",
    "my package is late", "how to get a refund", "delivery status", "payment options",
    "update billing address", "order not received", "print a return label", "cancel my subscription",
    "customer service hours", "my order arrived damaged", "can i change my order",
]


def _title_words(products):
    words = {}
    for i, t in enumerate(products["title"].str.lower()):
        for w in set(re.findall(r"[a-z0-9]+", t)):
            w = w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            words.setdefault(w, []).append(i)
    return words


def heldout_rows(products, logged_queries, synonym_terms):
    judge = RelevanceJudge(products)
    words = _title_words(products)
    rows = []
    for q, t in SYNONYM_HELDOUT:
        if q in logged_queries or q in synonym_terms:
            continue
        spec = {"type": t}
        if (judge.grade(spec) == 2).sum() >= 5:            # we really sell this product
            rows.append({"query": q, "family": "synonym_heldout", "expected": "results", "spec": spec})
    for q in OOC_HELDOUT:
        head = q.split()[-1]
        head = head[:-1] if len(head) > 3 and head.endswith("s") else head
        # really not sold: the head word is (almost) absent from the catalog titles
        if q not in logged_queries and len(words.get(head, [])) < 3:
            rows.append({"query": q, "family": "ooc_heldout", "expected": "zero", "spec": {"out_of_catalog": True}})
    for q in SERVICE_HELDOUT:
        if q not in logged_queries:
            rows.append({"query": q, "family": "service_heldout", "expected": "redirect", "spec": {"service": True}})
    return rows


def build(products: pd.DataFrame, truth: pd.DataFrame, logs: pd.DataFrame, synonyms: pd.DataFrame,
          seed: int = SEED) -> pd.DataFrame:
    traffic = logs["query"].value_counts()
    truth = truth.copy()
    truth["searches"] = truth["query"].map(traffic).fillna(0).astype(int)
    rows = []
    for family, n in N_PER_FAMILY.items():
        d = truth[truth["family"] == family]
        d = d.sample(n=min(n, len(d)), random_state=seed)
        for r in d.itertuples(index=False):
            spec = json.loads(r.spec)
            expected = "zero" if spec.get("out_of_catalog") else "redirect" if spec.get("service") else "results"
            rows.append({"query": r.query, "family": family, "expected": expected, "spec": spec})
    rows += heldout_rows(products, set(truth["query"]), set(synonyms["term"]))

    df = pd.DataFrame(rows).drop_duplicates(subset=["query"]).reset_index(drop=True)
    df["spec"] = df["spec"].map(lambda s: json.dumps(s, sort_keys=True))
    df["searches_in_log"] = df["query"].map(traffic).fillna(0).astype(int)
    df.insert(0, "query_id", [f"Q{i:04d}" for i in range(len(df))])

    # answerable queries must have at least one exactly right product, otherwise they test nothing
    judge = RelevanceJudge(products)
    answerable = df["expected"] != "results"
    answerable |= df["spec"].map(lambda s: bool((judge.grade(json.loads(s)) == 2).any()))
    df = df[answerable].reset_index(drop=True)

    rng = np.random.default_rng(seed)
    df["split"] = ""
    for _, idx in df.groupby("family").groups.items():
        idx = rng.permutation(list(idx))
        df.loc[idx[: len(idx) // 2], "split"] = "dev"
        df.loc[idx[len(idx) // 2:], "split"] = "test"
    return df


def main():
    products = pd.read_csv(os.path.join(DATA, "products.csv"), keep_default_na=False)
    truth = pd.read_csv(os.path.join(DATA, "simulation_truth", "query_specs.csv"))
    logs = pd.read_csv(os.path.join(DATA, "search_logs.csv"))
    synonyms = pd.read_csv(os.path.join(DATA, "synonym_dictionary.csv"))
    df = build(products, truth, logs, synonyms)
    out = os.path.join(DATA, "eval_queries.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} queries")
    print(df.pivot_table(index="family", columns="split", values="query", aggfunc="count", fill_value=0).to_string())
    held = df[df["family"].str.endswith("heldout")]
    print("\nheld-out queries:", ", ".join(held["query"]))


if __name__ == "__main__":
    main()
