"""
Synthetic Data Generator - Dynamic E-Commerce Search & Zero-Result Query Resolution System
All data below is SYNTHETIC, generated programmatically for this MBA capstone project.
No real customer, transaction, or catalog data is used anywhere in this project.
"""
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

import os
OUT = os.path.dirname(os.path.abspath(__file__))   # writes next to this script (data/)

# ---------------------------------------------------------------------------
# 1. CATALOG DEFINITION
# ---------------------------------------------------------------------------
CATALOG = {
    "Footwear-Men": {
        "brands": ["Nike", "Adidas", "Puma", "Reebok", "Woodland", "Bata"],
        "types": ["Running Shoes", "Sneakers", "Sports Shoes", "Casual Shoes", "Sandals", "Formal Shoes"],
        "colors": ["Black", "White", "Blue", "Red", "Grey"],
        "price": (999, 6999),
    },
    "Footwear-Women": {
        "brands": ["Nike", "Adidas", "Puma", "Bata", "Metro"],
        "types": ["Running Shoes", "Sneakers", "Ballerinas", "Heels", "Sandals", "Flip Flops"],
        "colors": ["Black", "White", "Pink", "Beige", "Gold"],
        "price": (699, 5999),
    },
    "Apparel-Men": {
        "brands": ["Levis", "H&M", "Roadster", "Zara", "Allen Solly", "US Polo"],
        "types": ["T-Shirt", "Jeans", "Formal Shirt", "Jacket", "Hoodie", "Shorts"],
        "colors": ["Black", "Navy", "White", "Grey", "Olive"],
        "price": (399, 3999),
    },
    "Apparel-Women": {
        "brands": ["Zara", "H&M", "Vero Moda", "Biba", "W", "Only"],
        "types": ["Kurti", "Dress", "Top", "Jeans", "Jacket", "Leggings"],
        "colors": ["Black", "Pink", "Maroon", "White", "Yellow"],
        "price": (399, 4499),
    },
    "Electronics-Mobile": {
        "brands": ["Samsung", "Apple", "OnePlus", "Xiaomi", "Realme", "Vivo"],
        "types": ["Smartphone", "5G Smartphone", "Budget Smartphone", "Flagship Phone"],
        "colors": ["Black", "Blue", "Silver", "Green"],
        "price": (7999, 129999),
    },
    "Electronics-Laptop": {
        "brands": ["Dell", "HP", "Lenovo", "Asus", "Apple", "Acer"],
        "types": ["Laptop", "Gaming Laptop", "Ultrabook", "2-in-1 Laptop"],
        "colors": ["Silver", "Black", "Grey"],
        "price": (28999, 189999),
    },
    "Electronics-Audio": {
        "brands": ["JBL", "Boat", "Sony", "Bose", "Noise", "OnePlus"],
        "types": ["Bluetooth Earbuds", "Wireless Headphones", "Neckband", "Bluetooth Speaker"],
        "colors": ["Black", "White", "Blue", "Red"],
        "price": (799, 24999),
    },
    "Home-Kitchen": {
        "brands": ["Prestige", "Philips", "Bajaj", "Pigeon", "Butterfly"],
        "types": ["Mixer Grinder", "Induction Cooktop", "Air Fryer", "Electric Kettle", "Rice Cooker"],
        "colors": ["Black", "Silver", "Red", "White"],
        "price": (699, 8999),
    },
    "Beauty-Skincare": {
        "brands": ["Nivea", "Lakme", "Mamaearth", "Ponds", "The Ordinary", "Garnier"],
        "types": ["Face Wash", "Moisturizer", "Sunscreen", "Serum", "Face Cream"],
        "colors": [],
        "price": (149, 1999),
    },
    "Sports-Fitness": {
        "brands": ["Decathlon", "Cosco", "Nivia", "Nike", "Boldfit"],
        "types": ["Yoga Mat", "Dumbbells", "Resistance Band", "Gym Bag", "Skipping Rope", "Cricket Bat"],
        "colors": ["Black", "Blue", "Green"],
        "price": (299, 5999),
    },
    "Bags-Luggage": {
        "brands": ["Wildcraft", "American Tourister", "Skybags", "Safari", "Puma"],
        "types": ["Backpack", "Trolley Bag", "Duffel Bag", "Laptop Bag", "Sling Bag"],
        "colors": ["Black", "Blue", "Grey", "Red"],
        "price": (499, 7999),
    },
}

DESC_TEMPLATES = [
    "{brand} {type} in {color}. Designed for everyday use with durable material and comfortable fit.",
    "Premium quality {type} from {brand}, available in {color}. Ideal for daily wear and long-lasting performance.",
    "{brand} presents this {type} ({color}) combining style, comfort and durability at an affordable price.",
    "Shop the {brand} {type} in {color} - trusted quality, great value, and modern design.",
    "{type} by {brand}, {color} edition. Built for performance, comfort, and everyday reliability.",
]

rows = []
pid = 1
for category, cfg in CATALOG.items():
    n_products = random.randint(55, 75)
    for _ in range(n_products):
        brand = random.choice(cfg["brands"])
        ptype = random.choice(cfg["types"])
        color = random.choice(cfg["colors"]) if cfg["colors"] else ""
        lo, hi = cfg["price"]
        price = int(round(random.randint(lo, hi), -1))
        title = f"{brand} {ptype}" + (f" - {color}" if color else "")
        desc = random.choice(DESC_TEMPLATES).format(brand=brand, type=ptype, color=color if color else "Standard")
        rows.append({
            "product_id": f"P{pid:05d}",
            "title": title,
            "description": desc,
            "category": category,
            "brand": brand,
            "price": price,
            "color": color,
            "in_stock": random.choices([1, 0], weights=[0.92, 0.08])[0],
        })
        pid += 1

products = pd.DataFrame(rows)
# inject a few duplicates and missing values deliberately for the cleaning phase
dupes = products.sample(12, random_state=1).copy()
products = pd.concat([products, dupes], ignore_index=True)
products.loc[products.sample(15, random_state=2).index, "brand"] = None
products.loc[products.sample(10, random_state=3).index, "description"] = ""
bad_price_idx = products.sample(8, random_state=4).index
products.loc[bad_price_idx, "price"] = [-1, 0, 99999999, -500, 0, -10, 123456789, -1]
# inconsistent category casing/spacing for standardization exercise
messy_idx = products.sample(20, random_state=5).index
products.loc[messy_idx, "category"] = products.loc[messy_idx, "category"].str.lower().str.replace("-", " ")

products.to_csv(f"{OUT}/products.csv", index=False)
print("products.csv:", products.shape)

# ---------------------------------------------------------------------------
# 2. QUERY VOCABULARY (correct queries derived from catalog + known failure queries)
# ---------------------------------------------------------------------------
clean_products = products.drop_duplicates(subset=["title", "brand", "category"]).dropna(subset=["brand"])
clean_products = clean_products[clean_products["price"] > 0]

good_queries = []
for _, r in clean_products.sample(min(400, len(clean_products)), random_state=6).iterrows():
    templates = [
        f"{r['brand'].lower()} {r['title'].split(' - ')[0].split(r['brand'])[-1].strip().lower()}",
        f"{r['title'].split(' - ')[0].lower()}",
        f"{r['brand'].lower()} {r['category'].split('-')[-1].lower()}",
        f"{r['category'].split('-')[-1].lower()} under {int(r['price']*1.2)}",
        f"{r['brand'].lower()} {r['category'].split('-')[-1].lower()} under {int(r['price']*1.3)}",
    ]
    good_queries.append(random.choice(templates).strip())

# zero-result / out-of-catalog / non-product queries (genuine business failure cases)
zero_result_queries = [
    "iphone 20", "ps7 console", "vr headset pro max", "drone with 8k camera",
    "electric scooter", "smartwatch series 12", "gaming chair rgb", "air conditioner 1.5 ton",
    "return policy", "track my order", "how to cancel order", "customer care number",
    "refund status", "delivery charges", "exchange offer", "emi options",
    "macbook m5", "nike shoes size 46", "solar panel for home", "washing machine 9kg",
    "bluetooth car charger fast", "gaming console ps6", "foldable phone flip 8",
    "graphics card rtx 6090", "electric bike",
]

# typo variants of good queries (for SymSpell training/eval later) - simple char-level noise
def inject_typo(q):
    q = list(q)
    if len(q) < 4:
        return "".join(q)
    op = random.choice(["swap", "delete", "dup", "sub"])
    i = random.randint(1, len(q) - 2)
    if op == "swap":
        q[i], q[i+1] = q[i+1], q[i]
    elif op == "delete":
        del q[i]
    elif op == "dup":
        q.insert(i, q[i])
    elif op == "sub":
        q[i] = random.choice("abcdefghijklmnopqrstuvwxyz")
    return "".join(q)

typo_queries = [inject_typo(q) for q in random.sample(good_queries, 150)]

all_queries = good_queries + zero_result_queries * 3 + typo_queries
random.shuffle(all_queries)

# ---------------------------------------------------------------------------
# 3. SEARCH LOGS
# ---------------------------------------------------------------------------
def keyword_result_count(query, catalog_df):
    q_tokens = set(query.lower().replace("under", "").split())
    q_tokens = {t for t in q_tokens if not t.isdigit()}
    if not q_tokens:
        return 0
    mask = catalog_df.apply(
        lambda r: any(t in (str(r["title"]) + " " + str(r["brand"]) + " " + str(r["category"])).lower()
                      for t in q_tokens), axis=1)
    return int(mask.sum())

start_date = datetime(2026, 6, 1)
search_rows = []
sid = 1
n_sessions = 2500
for s in range(n_sessions):
    session_id = f"S{s:06d}"
    n_searches_in_session = random.randint(1, 4)
    ts = start_date + timedelta(days=random.randint(0, 89), hours=random.randint(0, 23),
                                 minutes=random.randint(0, 59))
    for _ in range(n_searches_in_session):
        query = random.choice(all_queries)
        rc = keyword_result_count(query, clean_products)
        clicked = 1 if (rc > 0 and random.random() < min(0.75, 0.25 + rc * 0.03)) else 0
        purchased = 1 if (clicked and random.random() < 0.18) else 0
        search_rows.append({
            "search_id": f"SR{sid:07d}",
            "session_id": session_id,
            "query": query,
            "timestamp": ts.isoformat(),
            "result_count": rc,
            "clicked": clicked,
            "purchased": purchased,
        })
        sid += 1
        ts += timedelta(minutes=random.randint(1, 6))

search_logs = pd.DataFrame(search_rows)
# inject a few missing/duplicate rows for cleaning exercise
search_logs = pd.concat([search_logs, search_logs.sample(20, random_state=7)], ignore_index=True)
search_logs.loc[search_logs.sample(15, random_state=8).index, "query"] = None
search_logs.to_csv(f"{OUT}/search_logs.csv", index=False)
print("search_logs.csv:", search_logs.shape, "| zero-result rate:",
      round((search_logs['result_count'] == 0).mean() * 100, 2), "%")

# ---------------------------------------------------------------------------
# 4. CLICK LOGS (only for searches with clicked == 1)
# NOTE: v1 below picks clicked products at random (unrelated to the query). It is kept so the random
# stream for sections 5-7 stays identical; data/generate_click_logs.py then overwrites click_logs.csv
# with a query-aware position-based click model (v2). Run both:
#     python data/generate_data.py && python data/generate_click_logs.py
# ---------------------------------------------------------------------------
click_rows = []
cid = 1
clicked_searches = search_logs[search_logs["clicked"] == 1].dropna(subset=["query"])
for _, r in clicked_searches.iterrows():
    candidates = clean_products.sample(min(5, len(clean_products)), random_state=random.randint(0, 9999))
    n_clicks = random.randint(1, 3)
    for _, p in candidates.head(n_clicks).iterrows():
        add_to_cart = 1 if random.random() < 0.35 else 0
        purchased = 1 if (add_to_cart and random.random() < 0.4) else 0
        click_rows.append({
            "click_id": f"C{cid:07d}",
            "search_id": r["search_id"],
            "product_id": p["product_id"],
            "clicked": 1,
            "add_to_cart": add_to_cart,
            "purchased": purchased,
        })
        cid += 1

click_logs = pd.DataFrame(click_rows)
click_logs.to_csv(f"{OUT}/click_logs.csv", index=False)
print("click_logs.csv:", click_logs.shape)

# ---------------------------------------------------------------------------
# 5. QUERY INTENT LABELS (for FastText supervised training)
# ---------------------------------------------------------------------------
def label_intent(q):
    ql = q.lower()
    if ql in [x.lower() for x in ["return policy", "track my order", "how to cancel order",
                                    "customer care number", "refund status", "delivery charges",
                                    "exchange offer", "emi options"]]:
        return "non_product_service_query"
    if "under" in ql:
        return "price_filter"
    brands_all = {b.lower() for cfg in CATALOG.values() for b in cfg["brands"]}
    types_all = {t.lower() for cfg in CATALOG.values() for t in cfg["types"]}
    has_brand = any(b in ql for b in brands_all)
    has_type = any(t.split()[-1] in ql.split() for t in types_all)
    cats_all = {c.split("-")[-1].lower() for c in CATALOG.keys()}
    if has_brand and has_type:
        return "product_search"
    if has_brand and not has_type:
        return "brand_search"
    if any(c in ql for c in cats_all) and not has_brand:
        return "category_search"
    colors_all = {c.lower() for cfg in CATALOG.values() for c in cfg["colors"]}
    if any(c in ql for c in colors_all):
        return "attribute_search"
    return "product_search"

intent_rows = []
labeled_sample = list(dict.fromkeys(good_queries))[:350] + zero_result_queries
for q in labeled_sample:
    intent_rows.append({"query": q, "intent": label_intent(q)})

query_intent_labels = pd.DataFrame(intent_rows).drop_duplicates(subset=["query"])
query_intent_labels.to_csv(f"{OUT}/query_intent_labels.csv", index=False)
print("query_intent_labels.csv:", query_intent_labels.shape)
print(query_intent_labels["intent"].value_counts())

# ---------------------------------------------------------------------------
# 6. SYNONYM DICTIONARY
# ---------------------------------------------------------------------------
synonym_rows = [
    ("shoes", "footwear"), ("shoe", "footwear"), ("sneakers", "sneaker"),
    ("mobile", "smartphone"), ("phone", "smartphone"), ("cell phone", "smartphone"),
    ("earphones", "earbuds"), ("headset", "headphones"), ("tshirt", "t-shirt"),
    ("tee", "t-shirt"), ("pant", "jeans"), ("trousers", "jeans"),
    ("laptop bag", "laptop bag"), ("backpack", "bag"), ("moisturiser", "moisturizer"),
    ("sunblock", "sunscreen"), ("gym bag", "duffel bag"), ("mixer", "mixer grinder"),
    ("cooktop", "induction cooktop"), ("speaker", "bluetooth speaker"),
    ("wireless earbuds", "bluetooth earbuds"), ("kurta", "kurti"), ("specs", "sunglasses"),
]
synonym_dictionary = pd.DataFrame(synonym_rows, columns=["term", "canonical_synonym"])
synonym_dictionary.to_csv(f"{OUT}/synonym_dictionary.csv", index=False)
print("synonym_dictionary.csv:", synonym_dictionary.shape)

# ---------------------------------------------------------------------------
# 7. TYPO TEST SET (labeled: misspelled -> correct) for SymSpell evaluation
# ---------------------------------------------------------------------------
base_terms = sorted(set(
    [b.lower() for cfg in CATALOG.values() for b in cfg["brands"]] +
    [t.lower() for cfg in CATALOG.values() for t in cfg["types"]] +
    [c.lower() for cfg in CATALOG.values() for c in cfg["colors"] if c] +
    ["shoes", "under", "price", "smartphone", "earbuds", "headphones"]
))
typo_test_rows = []
for term in base_terms:
    if len(term.split()) == 1 and len(term) > 3:
        typo_test_rows.append({"misspelled": inject_typo(term), "correct": term})
typo_test_set = pd.DataFrame(typo_test_rows).drop_duplicates(subset=["misspelled"])
typo_test_set.to_csv(f"{OUT}/typo_test_set.csv", index=False)
print("typo_test_set.csv:", typo_test_set.shape)

print("\nAll synthetic datasets generated successfully in", OUT)
