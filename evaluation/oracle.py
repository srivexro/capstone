"""
The relevance judge ("oracle"): how well does a product fit what the shopper wanted?

A shopper's need is written as a *spec*, e.g. {"type": "sandal", "gender": "women", "price_max": 40}.
Each product gets a grade from its catalog attributes, never from any search engine's output:

    2 = exactly right   the right kind of product AND every stated condition holds
                        (brand, colour, gender, price, extra words such as "waterproof")
    1 = partly right    the right kind of product but a condition fails (wrong colour, over budget ...),
                        or a closely related product (earbuds for "headphones")
    0 = wrong           anything else; everything for help questions and products we don't sell

Because the judge never looks at a search engine, it can grade the old keyword search and the new
system fairly. Used by data/generate_search_logs.py (who clicks what) and by the evaluation.

Spec keys (all optional): type, category, brand, color, gender, price_max, keywords (list),
out_of_catalog (bool), service (bool).
"""
import re

import numpy as np
import pandas as pd

# Different names for the same product type.
TYPE_ALIASES = {"crossbody": "crossbody bag", "tote": "tote bag", "jeans": "jean", "flip-flop": "flip flop",
                "tee": "t-shirt", "duffle": "duffel", "flash card": "flashcard", "watch strap": "watch band",
                "dollhouse": "doll house", "power bank": "portable charger", "building toy set": "building set",
                "building toy": "building set", "building kit": "building set", "plushie": "plush",
                "stuffed animal": "plush", "jigsaw puzzle": "puzzle", "dock": "docking station",
                "bicycle": "bike", "trouser": "pant", "sweatpant": "jogger"}

# Closely related types: a product of a related type is "partly right" (grade 1).
RELATED_GROUPS = [
    {"headphone", "earbud", "earphone", "headset"},
    {"shoe", "sneaker", "running shoe", "walking shoe"},
    {"handbag", "purse", "bag", "tote bag", "crossbody bag", "shoulder bag", "satchel", "hobo", "clutch"},
    {"wallet", "wristlet", "clutch"},
    {"backpack", "laptop backpack", "daypack"},
    {"luggage", "suitcase", "spinner", "carry-on", "luggage set"},
    {"laptop sleeve", "laptop bag", "sleeve"},
    {"charger", "portable charger", "adapter", "power supply"},
    {"screen protector", "privacy screen"},
    {"t-shirt", "shirt", "top", "tank top", "polo"},
    {"sweater", "cardigan", "pullover", "sweatshirt", "hoodie"},
    {"jacket", "coat", "parka", "vest"},
    {"pant", "jean", "legging", "jogger"},
    {"underwear", "boxer brief", "boxer", "brief", "panty"},
    {"dress", "gown", "romper", "jumpsuit"},
    {"cream", "moisturizer", "lotion", "body butter"},
    {"cleanser", "face wash", "soap", "body wash"},
    {"mask", "face mask"},
    {"coffee maker", "espresso machine"},
    {"pan", "skillet", "pot", "cookware set"},
    {"toy", "playset", "building set", "doll", "plush", "action figure", "figure", "vehicle", "rc car"},
    {"game", "board game", "card game", "puzzle"},
    {"ball", "soccer ball", "football", "basketball", "volleyball", "baseball", "golf ball"},
    {"watch band", "band", "strap"},
]


def canon(t: str) -> str:
    t = str(t).lower().strip()
    return TYPE_ALIASES.get(t, t)


RELATED = {}
for _group in RELATED_GROUPS:
    _g = {canon(x) for x in _group}
    for _x in _g:
        RELATED.setdefault(_x, set()).update(_g - {_x})


def _words(text: str) -> set:
    toks = re.findall(r"[a-z0-9][a-z0-9'-]*", str(text).lower())
    return {t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks}


class RelevanceJudge:
    def __init__(self, products: pd.DataFrame):
        p = products.reset_index(drop=True)
        self.products = p
        self.ptype = p["product_type"].map(canon).to_numpy()
        self.head = np.array([t.split()[-1] for t in self.ptype])
        self.category = p["category"].to_numpy()
        self.brand = p["brand"].str.lower().to_numpy()
        self.color = p["color"].str.lower().to_numpy()
        self.gender = p["gender"].to_numpy()
        self.price = p["price"].to_numpy(dtype=float)
        self.title_lower = p["title"].str.lower().to_numpy()
        self.title_words = [_words(t) for t in p["title"]]

    def _has_words(self, rows: np.ndarray, words: set) -> np.ndarray:
        return np.array([words <= self.title_words[i] for i in rows], dtype=bool)

    def grade(self, spec: dict) -> np.ndarray:
        n = len(self.products)
        grades = np.zeros(n, dtype=np.int8)
        if not spec or spec.get("service") or spec.get("out_of_catalog"):
            return grades

        # --- what kind of product: exact (can reach 2) and related (at most 1)
        if spec.get("type"):
            t = canon(spec["type"])
            t_words = _words(t)
            exact = self.ptype == t
            same_head = (self.head == t.split()[-1]) & ~exact
            if same_head.any():                            # "running shoes" vs a "shoe" titled "Running ..."
                rows = np.where(same_head)[0]
                exact[rows] = self._has_words(rows, t_words)
            related = np.isin(self.ptype, list(RELATED.get(t, set()))) & ~exact
        elif spec.get("category"):
            exact = self.category == spec["category"]
            related = np.zeros(n, dtype=bool)
        elif spec.get("brand"):
            exact = np.ones(n, dtype=bool)                 # brand-only query: the brand check below decides
            related = np.zeros(n, dtype=bool)
        else:
            return grades
        if spec.get("category") and spec.get("type"):     # "phone case" must be a phone case, not a laptop case
            in_cat = self.category == spec["category"]
            exact &= in_cat
            related &= in_cat

        # --- conditions stated in the query
        ok = np.ones(n, dtype=bool)
        if spec.get("brand"):
            b = spec["brand"].lower()
            brand_ok = (self.brand == b) | np.char.startswith(self.title_lower.astype(str), b + " ")
            if not spec.get("type") and not spec.get("category"):
                exact &= brand_ok                          # brand-only: other brands are simply wrong
            ok &= brand_ok
        if spec.get("color"):
            ok &= self.color == spec["color"].lower()
        if spec.get("gender"):
            ok &= np.isin(self.gender, [spec["gender"], "unisex", "any"])
        if spec.get("price_max") is not None:
            ok &= self.price <= float(spec["price_max"])
        if spec.get("keywords"):
            rows = np.where(exact | related)[0]
            kw_ok = np.zeros(n, dtype=bool)
            kw_ok[rows] = self._has_words(rows, _words(" ".join(spec["keywords"])))
            ok &= kw_ok

        grades[exact & ok] = 2
        grades[exact & ~ok] = 1
        grades[related & ok] = 1
        return grades
