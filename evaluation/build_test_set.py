"""
Builds data/eval_queries.csv: a labeled, engine-independent evaluation set.

Each row = a query string + the structured spec it was generated from + how it was perturbed.
Ground truth comes from evaluation/oracle.py (catalog attributes), so neither the old nor the new
search system influences what counts as relevant.

Query families (from catalog attributes): type, brand+type, type+price, brand+type+price,
colour+type, gender+type, brand only, brand+category.
Perturbations (what real shoppers do):
    clean            - as written
    typo             - one character error in one word (swap/delete/duplicate/substitute)
    glued            - missing space between brand and the next word ("nikesneakers")
    synonym_dict     - colloquial word that IS in data/synonym_dictionary.csv
    synonym_heldout  - colloquial word NOT in any dictionary ("trainers", "rucksack"): tests
                       whether the dense model generalises beyond hand-written synonyms
    brand_alias      - product-line name instead of brand ("iphone")
Negative sets:
    out_of_catalog   - products the store does not sell (correct answer: zero results)
    service          - help questions (correct answer: redirect, no products)

Run:  python -m evaluation.build_test_set
"""
import json
import os
import random

import numpy as np
import pandas as pd

from evaluation.oracle import CATEGORY_WORDS, catalog_attributes, grade

SEED = 2026
N_PER_FAMILY = 45

# colloquial words that ARE in the synonym dictionary -> catalog type
SYNONYM_DICT = {
    "Smartphone": ["mobile", "phone"], "5G Smartphone": ["5g phone"], "Budget Smartphone": ["budget phone"],
    "Bluetooth Earbuds": ["wireless earbuds", "earphones"], "Wireless Headphones": ["wireless headset"],
    "T-Shirt": ["tshirt", "tee"], "Sunscreen": ["sunblock"], "Moisturizer": ["moisturiser"],
    "Kurti": ["kurta"], "Bluetooth Speaker": ["speaker"], "Mixer Grinder": ["mixer"],
    "Induction Cooktop": ["cooktop"], "Duffel Bag": ["gym bag"],
}
# colloquial words in NO dictionary (held out from every component)
SYNONYM_HELDOUT = {
    "Sneakers": ["trainers"], "Running Shoes": ["jogging shoes"], "Backpack": ["rucksack"],
    "Trolley Bag": ["suitcase"], "Laptop": ["notebook computer"], "Sunscreen": ["sun cream"],
    "Skipping Rope": ["jump rope"], "Yoga Mat": ["workout mat", "exercise mat"],
    "Dumbbells": ["hand weights"], "Dress": ["frock"], "Flip Flops": ["slippers", "chappals"],
    "Heels": ["stilettos"], "Smartphone": ["cellphone"], "Face Wash": ["face cleanser"],
    "Hoodie": ["sweatshirt"], "Jeans": ["denims"], "Ballerinas": ["flats"],
    "Bluetooth Earbuds": ["earpods", "tws earbuds"], "Bluetooth Speaker": ["portable speaker"],
    "Electric Kettle": ["water boiler"], "Air Fryer": ["oil free fryer"], "Formal Shirt": ["office shirt"],
    "Gaming Laptop": ["gaming notebook"], "Neckband": ["neckband earphones"],
}
BRAND_ALIAS_QUERIES = [
    ("iphone", {"brand": "Apple", "types": ["Smartphone", "5G Smartphone", "Budget Smartphone", "Flagship Phone"]}),
    ("iphone under 100000", {"brand": "Apple", "price_max": 100000,
                             "types": ["Smartphone", "5G Smartphone", "Budget Smartphone", "Flagship Phone"]}),
    ("macbook", {"brand": "Apple", "types": ["Laptop", "Gaming Laptop", "Ultrabook", "2-in-1 Laptop"]}),
    ("macbook ultrabook", {"brand": "Apple", "type": "Ultrabook"}),
    ("galaxy phone", {"brand": "Samsung", "types": ["Smartphone", "5G Smartphone", "Budget Smartphone", "Flagship Phone"]}),
    ("galaxy 5g smartphone", {"brand": "Samsung", "type": "5G Smartphone"}),
    ("thinkpad laptop", {"brand": "Lenovo", "types": ["Laptop", "Gaming Laptop", "Ultrabook", "2-in-1 Laptop"]}),
    ("inspiron laptop", {"brand": "Dell", "types": ["Laptop", "Gaming Laptop", "Ultrabook", "2-in-1 Laptop"]}),
]
OUT_OF_CATALOG = [
    # from the historical zero-result log
    "ps7 console", "vr headset pro max", "drone with 8k camera", "electric scooter", "smartwatch series 12",
    "gaming chair rgb", "air conditioner 1.5 ton", "solar panel for home", "washing machine 9kg",
    "bluetooth car charger fast", "gaming console ps6", "graphics card rtx 6090", "electric bike",
    # never seen in any log
    "electric toothbrush", "office chair", "power bank 20000mah", "smart tv 55 inch", "saree",
    "wrist watch", "perfume for men", "baby diapers", "double door refrigerator", "printer ink",
    "football", "tennis racket", "lipstick", "sofa set", "camera lens", "microwave oven",
    "ceiling fan", "dog food", "school stationery", "guitar", "mattress queen size",
]
SERVICE = [
    # from the historical log
    "return policy", "track my order", "how to cancel order", "customer care number",
    "refund status", "delivery charges", "exchange offer", "emi options",
    # unseen phrasings
    "where is my order", "cancel my order", "how do i return a product", "refund not received",
    "cash on delivery available", "contact support", "shipping charges", "order tracking",
    "return window", "payment failed",
]


def inject_typo(word: str, rng: random.Random) -> str:
    if len(word) < 4:
        return word
    w = list(word)
    i = rng.randint(1, len(w) - 2)
    op = rng.choice(["swap", "delete", "dup", "sub"])
    if op == "swap":
        w[i], w[i + 1] = w[i + 1], w[i]
    elif op == "delete":
        del w[i]
    elif op == "dup":
        w.insert(i, w[i])
    else:
        w[i] = rng.choice([c for c in "abcdefghijklmnopqrstuvwxyz" if c != w[i]])
    return "".join(w)


def typo_query(q: str, rng: random.Random) -> str:
    words = q.split()
    idx = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha() and w not in ("under", "for")]
    if not idx:
        return q
    i = rng.choice(idx)
    words[i] = inject_typo(words[i], rng)
    return " ".join(words)


def price_cap(attrs, mask, rng):
    """A realistic 'under X' that some but not all matching products satisfy."""
    prices = np.sort(attrs.loc[mask, "price"].to_numpy())
    if len(prices) == 0:
        return None
    p = prices[min(len(prices) - 1, int(len(prices) * rng.uniform(0.3, 0.8)))]
    return int(round(p * 1.05, -2)) or int(p) + 100


def build(products: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    attrs = catalog_attributes(products)
    attrs = attrs[(attrs["price"] > 0) & (attrs["price"] <= 300000) & (attrs["a_brand"] != "Unknown")]
    rows = []

    def add(query, spec, family, perturbation, expected="results"):
        rows.append({"query": query.lower().strip(), "family": family, "perturbation": perturbation,
                     "expected": expected, "spec": json.dumps(spec, sort_keys=True)})

    types = sorted(attrs["a_type"].unique())
    sample_rows = attrs.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def gen_specs(family):
        specs = []
        for _, r in sample_rows.iterrows():
            t, b, c = r["a_type"], r["a_brand"], r["a_color"]
            if family == "type":
                specs.append(({"type": t}, t))
            elif family == "brand_type":
                specs.append(({"brand": b, "type": t}, f"{b} {t}"))
            elif family == "type_price":
                cap = price_cap(attrs, (attrs["a_type"] == t).to_numpy(), rng)
                specs.append(({"type": t, "price_max": cap}, f"{t} under {cap}"))
            elif family == "brand_type_price":
                m = ((attrs["a_type"] == t) & (attrs["a_brand"] == b)).to_numpy()
                cap = price_cap(attrs, m, rng)
                specs.append(({"brand": b, "type": t, "price_max": cap}, f"{b} {t} under {cap}"))
            elif family == "color_type" and c:
                specs.append(({"color": c, "type": t}, f"{c} {t}"))
            elif family == "gender_type" and r["a_gender"]:
                g = r["a_gender"].lower()
                text = rng.choice([f"{t} for {g}", f"{g} {t}", f"{g}s {t}"])
                specs.append(({"gender": g, "type": t}, text))
            elif family == "brand_only":
                specs.append(({"brand": b}, b))
            elif family == "brand_category":
                word = rng.choice(CATEGORY_WORDS[r["category"]])
                specs.append(({"brand": b, "category": r["category"]}, f"{b} {word}"))
        seen, out = set(), []
        for spec, text in specs:
            key = json.dumps(spec, sort_keys=True)
            if key not in seen and (grade(attrs, spec) == 2).any():
                seen.add(key)
                out.append((spec, text))
        return out[:N_PER_FAMILY]

    for family in ["type", "brand_type", "type_price", "brand_type_price", "color_type",
                   "gender_type", "brand_only", "brand_category"]:
        for spec, text in gen_specs(family):
            add(text, spec, family, "clean")
            add(typo_query(text.lower(), rng), spec, family, "typo")
            if spec.get("brand") and family != "brand_only":
                b = spec["brand"].lower()
                rest = text.lower()[len(b):].strip() if text.lower().startswith(b) else None
                if rest:
                    add(b.replace(" ", "") + rest.split()[0] + " " + " ".join(rest.split()[1:]),
                        spec, family, "glued")
            t = spec.get("type")
            if t in SYNONYM_DICT and family in ("type", "brand_type", "type_price", "color_type"):
                add(text.lower().replace(t.lower(), rng.choice(SYNONYM_DICT[t])), spec, family, "synonym_dict")
            if t in SYNONYM_HELDOUT and family in ("type", "brand_type", "type_price", "color_type", "gender_type"):
                add(text.lower().replace(t.lower(), rng.choice(SYNONYM_HELDOUT[t])), spec, family,
                    "synonym_heldout")

    for q, spec in BRAND_ALIAS_QUERIES:
        add(q, spec, "brand_alias", "brand_alias")
    for q in OUT_OF_CATALOG:
        add(q, {}, "out_of_catalog", "clean", expected="zero")
    for q in SERVICE:
        add(q, {}, "service", "clean", expected="redirect")

    df = pd.DataFrame(rows).drop_duplicates(subset=["query"]).reset_index(drop=True)
    df.insert(0, "query_id", [f"Q{i:04d}" for i in range(len(df))])
    # Stratified 50/50 dev/test split: thresholds are tuned on dev only, results reported on test.
    split_rng = np.random.default_rng(seed)
    df["split"] = ""
    for _, idx in df.groupby(["family", "perturbation"]).groups.items():
        idx = split_rng.permutation(list(idx))
        df.loc[idx[: len(idx) // 2], "split"] = "dev"
        df.loc[idx[len(idx) // 2:], "split"] = "test"
    return df


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    products = pd.read_csv(os.path.join(root, "data", "products.csv"))
    df = build(products)
    logs = pd.read_csv(os.path.join(root, "data", "search_logs.csv"))
    seen = set(logs["query"].dropna().str.lower())
    df["in_search_logs"] = df["query"].isin(seen)
    out = os.path.join(root, "data", "eval_queries.csv")
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} queries")
    print(df.groupby(["family", "perturbation"]).size().unstack(fill_value=0))
    print(f"overlap with historical search logs: {df['in_search_logs'].mean():.1%}")
    print(df["split"].value_counts().to_string())
