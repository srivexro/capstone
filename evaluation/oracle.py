"""
Ground-truth relevance oracle, independent of the search system.

Relevance is decided from the catalog's *structured attributes* (brand, product type, colour,
category/gender, price), never from the search engine's text processing, embeddings or ranking.
Every evaluation query carries a structured spec, e.g.
    {"type": "Running Shoes", "brand": "Nike", "price_max": 3000}
and the oracle grades each product:
    2 = exact match (right product type / category, every constraint satisfied)
    1 = acceptable substitute (same product family, every constraint satisfied),
        e.g. "Sports Shoes" for a "Running Shoes" query
    0 = not relevant

`parse_log_query` additionally maps free-text *historical* queries to a spec with plain
substring / difflib matching against the catalog vocabulary. It is used only to simulate
historical click behaviour (data/generate_click_logs.py) and business KPIs on real traffic mix.
"""
import difflib
import re

import numpy as np
import pandas as pd

# Product families: a different type from the same family is an acceptable substitute (grade 1).
FAMILIES = [
    {"Running Shoes", "Sneakers", "Sports Shoes", "Casual Shoes", "Formal Shoes"},
    {"Sandals", "Flip Flops"},
    {"Ballerinas", "Heels"},
    {"Smartphone", "5G Smartphone", "Budget Smartphone", "Flagship Phone"},
    {"Laptop", "Gaming Laptop", "Ultrabook", "2-in-1 Laptop"},
    {"Bluetooth Earbuds", "Wireless Headphones", "Neckband"},
    {"Backpack", "Laptop Bag", "Sling Bag"},
    {"Trolley Bag", "Duffel Bag", "Gym Bag"},
    {"Moisturizer", "Face Cream"},
    {"T-Shirt", "Top", "Formal Shirt"},
    {"Jacket", "Hoodie"},
    {"Jeans", "Leggings", "Shorts"},
    {"Kurti", "Dress"},
    {"Yoga Mat", "Resistance Band", "Skipping Rope"},
]
FAMILY_OF = {t: i for i, fam in enumerate(FAMILIES) for t in fam}

CATEGORY_WORDS = {  # what a shopper calls each category
    "Footwear-Men": ["footwear", "shoes"], "Footwear-Women": ["footwear", "shoes"],
    "Apparel-Men": ["clothing", "apparel"], "Apparel-Women": ["clothing", "apparel"],
    "Electronics-Mobile": ["mobile", "phones"], "Electronics-Laptop": ["laptop", "laptops"],
    "Electronics-Audio": ["audio"], "Home-Kitchen": ["kitchen appliances", "kitchen"],
    "Beauty-Skincare": ["skincare"], "Sports-Fitness": ["fitness", "sports"],
    "Bags-Luggage": ["bags", "luggage"],
}


def catalog_attributes(products: pd.DataFrame) -> pd.DataFrame:
    """Structured attributes straight from the raw catalog columns and the generator's title
    format "{Brand} {Type} - {Colour}" (no search-engine code involved)."""
    p = products.copy()
    p["category"] = p["category"].astype(str).apply(
        lambda c: "-".join(w.capitalize() for w in re.split(r"[\s\-]+", c.strip()) if w))
    head = p["title"].astype(str).str.split(" - ").str[0]
    brands = sorted(p["brand"].dropna().astype(str).unique(), key=len, reverse=True)

    def brand_of(row, h):
        if isinstance(row["brand"], str) and row["brand"]:
            return row["brand"]
        return next((b for b in brands if h.startswith(b + " ")), "Unknown")

    p["a_brand"] = [brand_of(r, h) for (_, r), h in zip(p.iterrows(), head)]
    p["a_type"] = [h[len(b) + 1:] if h.startswith(b + " ") else h for h, b in zip(head, p["a_brand"])]
    title_color = p["title"].astype(str).str.extract(r" - ([A-Za-z]+)$", expand=False)
    p["a_color"] = p["color"].where(p["color"].notna() & (p["color"] != ""), title_color).fillna("")
    p["a_gender"] = p["category"].str.extract(r"-(Men|Women)$", expand=False).fillna("")
    return p


def grade(attrs: pd.DataFrame, spec: dict) -> np.ndarray:
    """Graded relevance (0/1/2) of every catalog row for a structured query spec."""
    a = attrs
    ok = np.ones(len(a), dtype=bool)
    if spec.get("brand"):
        ok &= (a["a_brand"].str.lower() == spec["brand"].lower()).to_numpy()
    if spec.get("color"):
        ok &= (a["a_color"].str.lower() == spec["color"].lower()).to_numpy()
    if spec.get("gender"):
        ok &= (a["a_gender"].str.lower() == spec["gender"].lower()).to_numpy()
    if spec.get("price_max") is not None:
        ok &= (a["price"] <= spec["price_max"]).to_numpy()
    if spec.get("price_min") is not None:
        ok &= (a["price"] >= spec["price_min"]).to_numpy()
    if spec.get("category"):
        ok &= (a["category"] == spec["category"]).to_numpy()

    if spec.get("types"):           # one of several acceptable exact types
        exact = a["a_type"].isin(spec["types"]).to_numpy()
        fams = {FAMILY_OF.get(t) for t in spec["types"]} - {None}
        family = a["a_type"].map(FAMILY_OF).isin(fams).to_numpy() if fams else np.zeros(len(a), bool)
        g = np.where(exact, 2, np.where(family, 1, 0))
    elif spec.get("type"):
        exact = (a["a_type"] == spec["type"]).to_numpy()
        fam = FAMILY_OF.get(spec["type"])
        family = (a["a_type"].map(FAMILY_OF) == fam).to_numpy() if fam is not None else np.zeros(len(a), bool)
        g = np.where(exact, 2, np.where(family, 1, 0))
    else:
        g = np.full(len(a), 2)      # brand / category / colour-only query: every match is exact
    return np.where(ok, g, 0)


# --------------------------------------------------------------------------- free-text parsing
class LogQueryParser:
    """Maps a historical free-text query to a spec using only catalog vocabulary + difflib."""

    def __init__(self, attrs: pd.DataFrame):
        self.brands = sorted({b.lower() for b in attrs["a_brand"] if b != "Unknown"}, key=len, reverse=True)
        self.types = sorted({t.lower() for t in attrs["a_type"]}, key=len, reverse=True)
        self.type_canon = {t.lower(): t for t in attrs["a_type"]}
        self.brand_canon = {b.lower(): b for b in attrs["a_brand"]}
        self.colors = {c.lower() for c in attrs["a_color"] if c}
        self.cat_words = {}
        for cat in attrs["category"].unique():
            for w in CATEGORY_WORDS.get(cat, []) + [cat.split("-")[-1].lower()]:
                self.cat_words.setdefault(w, set()).add(cat)
        self.vocab = sorted(set(self.brands) | {w for t in self.types for w in t.split()} |
                            self.colors | set(self.cat_words) | {"under"})

    def _fuzzy_tokens(self, q):
        out = []
        for tok in q.split():
            if tok.isdigit() or tok in self.vocab:
                out.append(tok)
                continue
            m = difflib.get_close_matches(tok, self.vocab, n=1, cutoff=0.8)
            if m:
                out.append(m[0])
                continue
            # glued brand + word, e.g. "nikemen"
            for b in self.brands:
                if tok.startswith(b.replace(" ", "")) and len(tok) > len(b):
                    rest = tok[len(b.replace(" ", "")):]
                    m2 = difflib.get_close_matches(rest, self.vocab, n=1, cutoff=0.75)
                    out.extend([b] + (m2 or [rest]))
                    break
            else:
                out.append(tok)
        return " ".join(out)

    def parse(self, query: str):
        q = re.sub(r"([a-z])(\d)", r"\1 \2", str(query).lower())
        q = " " + self._fuzzy_tokens(re.sub(r"[^a-z0-9&\s\-]", " ", q)) + " "
        spec = {}
        m = re.search(r"under\s+(\d+)", q)
        if m:
            spec["price_max"] = int(m.group(1))
            q = q.replace(m.group(0), " ")
        for b in self.brands:
            if f" {b} " in q:
                spec["brand"] = self.brand_canon[b]
                q = q.replace(f" {b} ", " ")
                break
        for t in self.types:
            if f" {t} " in q:
                spec["type"] = self.type_canon[t]
                q = q.replace(f" {t} ", " ")
                break
        for w in q.split():
            if w in self.colors and "color" not in spec:
                spec["color"] = w
            if w in ("men", "women") and "gender" not in spec:
                spec["gender"] = w
            if w in self.cat_words and "type" not in spec and "category" not in spec:
                cats = self.cat_words[w]
                if len(cats) == 1:
                    spec["category"] = next(iter(cats))
        return spec if spec else None
