"""
Phase 2 - Simulated search behaviour on the real catalog.

No retailer publishes its search logs, so we simulate them. The simulation is built from the real
catalog (data/products.csv) and every number that matters for the business case *emerges* from it
instead of being typed in:

  1. QUERY UNIVERSE  Thousands of distinct English queries written the way shoppers type them,
                     built from real product types, brands, colours and prices: "running shoes",
                     "sony headphones", "black backpack", "sandals for women under 40" ...
                     Plus realistic problems: typos ("headphnes"), words run together
                     ("runningshoes"), everyday words the catalog doesn't use ("trainers"),
                     products the store doesn't sell ("gaming chair") and help questions
                     ("track my order").
  2. TRAFFIC         A few queries are very common and most are rare (a Zipf "long tail"),
                     as in every real store. Popular product types are searched more.
  3. SESSIONS        ~50,000 searches over 90 days, with evening peaks and busier weekends.
                     After a zero-result search, some shoppers retype the query correctly.
  4. REPLAY          Every search is run through the OLD keyword search (app/legacy_search.py).
                     The result count in the logs is what that search really returns, so the
                     baseline zero-result rate is measured, not assumed.
  5. CLICKS          Shoppers look at the top results (attention falls with position) and click
                     relevant, popular, in-stock products more often (a position-based click
                     model). Relevance comes from the independent judge (evaluation/oracle.py).

Outputs (data/):
  search_logs.csv            one row per search (what a store would log)
  click_logs.csv             one row per clicked product, with position, add-to-cart and purchase
  query_intent_labels.csv    query -> intent, training data for the FastText intent classifier
  synonym_dictionary.csv     everyday word -> catalog word
  typo_test_set.csv          misspelled word -> correct word, to test spelling correction
  simulation_truth/query_specs.csv   what each simulated shopper actually wanted (used only for
                                     evaluation; the search engine never sees it)

Run:  python data/generate_search_logs.py      (fixed seed: same output every time)
"""
import json
import os
import random
import re
import sys
from collections import Counter
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from app.legacy_search import LegacyKeywordSearch  # noqa: E402
from evaluation.oracle import RelevanceJudge  # noqa: E402

SEED = 42
N_SEARCHES = 50_000
START = datetime(2023, 6, 1)        # the catalog was scraped in September 2023
DAYS = 90
ZIPF_EXPONENT = 1.0
POPULARITY_NOISE = 1.0      # spread of the random factor that reorders query popularity

# Share of all searches per kind of query (sums to 1). Stated assumptions, shown in the report.
FAMILY_SHARE = {
    "type": 0.15,           # "running shoes"
    "phrase": 0.11,         # "wireless earbuds", "ankle boots"
    "category": 0.04,       # "womens clothing", "toys"
    "gender_type": 0.09,    # "sandals for women"
    "brand": 0.05,          # "lego"
    "brand_type": 0.08,     # "sony headphones"
    "color_type": 0.07,     # "black backpack"
    "price": 0.08,          # "backpack under 40"
    "combo": 0.06,          # "black boots for women", "mens watch under 100"
    "synonym": 0.07,        # "trainers", "rucksack"
    "typo": 0.09,           # "headphnes"
    "glued": 0.02,          # "runningshoes"
    "out_of_catalog": 0.06,  # "gaming chair"
    "service": 0.03,        # "track my order"
}


def intent_of(spec: dict) -> str:
    """The intent label follows from what the shopper wanted."""
    if spec.get("service"):
        return "non_product_service_query"
    if spec.get("price_max") is not None:
        return "price_filter"
    if spec.get("brand") and not spec.get("type"):
        return "brand_search"
    if spec.get("color") or spec.get("gender"):
        return "attribute_search"
    if spec.get("category", "").startswith(("Men's", "Women's")):
        return "attribute_search"        # "womens shoes" is the same kind of search as "womens sandals"
    return "product_search"     # incl. brand + type and products we don't sell

# Click model (position-based): P(click) = EXAMINATION^(position-1) x ATTRACTIVENESS[grade]
#   x popularity factor x stock factor. Values chosen to give plausible overall levels
#   (about 6 in 10 searches with a click, about 1 in 10 with a purchase).
EXAMINATION = 0.82
ATTRACTIVENESS = {0: 0.03, 1: 0.12, 2: 0.30}
ADD_TO_CART = {0: 0.04, 1: 0.15, 2: 0.25}
PURCHASE_GIVEN_CART = {0: 0.10, 1: 0.30, 2: 0.45}
OUT_OF_STOCK_FACTOR = 0.4           # out-of-stock items are clicked less and never bought
MIN_GENDER_SHARE = 0.2             # gendered queries only where >= 20% of the type is for that gender
RETRY_AFTER_ZERO = {"typo": 0.40, "glued": 0.40, "synonym": 0.30}

# ---------------------------------------------------------------------------------------------
# Vocabulary written by hand (checked against the catalog when the script runs)
# ---------------------------------------------------------------------------------------------
# Types too vague to be searched on their own ("case" of what?) or catch-all labels.
VAGUE_TYPES = {"case", "cover", "glass", "stand", "holder", "strap", "sleeve", "pad", "mat", "stick",
               "block", "powder", "skin", "maker", "tool", "pump", "flat", "band", "tray", "rack",
               "cushion", "mount", "brush", "spray", "patch", "oil", "gel", "balm", "mist", "card",
               "pod", "cap", "net", "lock", "bag", "kitchen item", "fitness item", "skin care product",
               "phone accessory", "laptop accessory", "clothing", "vehicle", "figure", "cable",
               "adapter", "battery", "lens", "basket", "ball", "game", "short", "top", "slide", "oxford",
               "pullover", "suit", "robe", "brief", "tights", "tea", "coffee", "watch band", "sticker"}
# Searched in the plural ("running shoes"); everything else in the singular ("backpack").
PLURAL = {"shoe", "running shoe", "walking shoe", "sneaker", "boot", "sandal", "slipper", "loafer",
          "clog", "heel", "pump", "mule", "flip flop", "jean", "pant", "legging", "jogger", "sock",
          "compression sock", "earbud", "headphone", "earphone", "glove", "sweatpant", "goggle", "dart",
          "pajama", "boxer brief", "tights", "stocking", "trouser", "short"}
CATEGORY_QUERIES = {
    "Men's Shoes": ["mens shoes", "men's shoes", "shoes for men"],
    "Women's Shoes": ["womens shoes", "women's shoes", "shoes for women"],
    "Men's Clothing": ["mens clothing", "men's clothes", "clothes for men"],
    "Women's Clothing": ["womens clothing", "women's clothes", "clothes for women"],
    "Women's Handbags": ["handbags", "womens handbags"],
    "Backpacks": ["backpacks"],
    "Luggage": ["luggage", "travel luggage"],
    "Headphones & Earbuds": ["headphones and earbuds", "audio"],
    "Cell Phones & Accessories": ["phone accessories", "cell phone accessories"],
    "Laptop Accessories": ["laptop accessories", "computer accessories"],
    "Men's Watches": ["mens watches", "men's watches"],
    "Women's Watches": ["womens watches", "women's watches", "ladies watches"],
    "Kitchen & Dining": ["kitchen", "kitchen and dining", "kitchen gadgets"],
    "Skin Care Products": ["skin care", "skincare products"],
    "Sports & Fitness": ["sports and fitness", "fitness equipment"],
    "Toys & Games": ["toys", "toys and games", "toys for kids"],
}
# Everyday words that the catalog titles rarely use -> the catalog's product type (and category).
SYNONYMS = [
    ("trainers", "sneaker", None), ("tennis shoes", "sneaker", None),
    ("gym shoes", "sneaker", None), ("rucksack", "backpack", None), ("knapsack", "backpack", None),
    ("bookbag", "backpack", None), ("trolley bag", "luggage", None), ("roller bag", "luggage", None),
    ("check in bag", "luggage", None), ("pocketbook", "purse", None), ("billfold", "wallet", None),
    ("phone cover", "case", "Cell Phones & Accessories"),
    ("mobile cover", "case", "Cell Phones & Accessories"),
    ("cellphone case", "case", "Cell Phones & Accessories"),
    ("screen guard", "screen protector", None), ("battery pack", "portable charger", None),
    ("notebook sleeve", "laptop sleeve", None), ("jumper", "sweater", None), ("hoody", "hoodie", None),
    ("sweats", "jogger", None), ("slacks", "pant", None), ("tee shirt", "t-shirt", None),
    ("undies", "underwear", None), ("bathing suit", "swimsuit", None),
    ("swimming costume", "swimsuit", None), ("nightie", "nightgown", None), ("pjs", "pajama", None),
    ("sliders", "slide", None), ("wellies", "boot", None), ("gumboots", "boot", None),
    ("stilettos", "heel", None), ("wristwatch", "watch", None), ("timepiece", "watch", None),
    ("watch bracelet", "watch band", None), ("moisturiser", "moisturizer", None),
    ("sunblock", "sunscreen", None), ("sun cream", "sunscreen", None), ("face cleanser", "cleanser", None),
    ("frying pan", "pan", None), ("fry pan", "pan", None), ("coffee machine", "coffee maker", None),
    ("smoothie maker", "blender", None), ("chopping board", "cutting board", None),
    ("teddy bear", "plush", None), ("soft toy", "plush", None), ("stuffie", "plush", None),
    ("building bricks", "building set", None), ("jigsaw", "puzzle", None),
    ("remote control car", "rc car", None), ("knee support", "brace", None),
    ("ankle support", "brace", None), ("cycle", "bike", None), ("in ear headphones", "earbud", None),
    ("earpods", "earbud", None), ("purse for women", "purse", None),
]
# Products the store does not sell (checked against the catalog below).
OUT_OF_CATALOG = [
    "laptop", "gaming laptop", "iphone 15", "samsung galaxy s23", "ipad", "tv", "smart tv",
    "gaming chair", "office chair", "lawn mower", "mattress", "sofa", "coffee table", "dog food",
    "cat litter", "car tires", "printer", "ps5", "xbox series x", "guitar", "vacuum cleaner",
    "baby stroller", "car seat", "perfume", "vitamins", "wedding ring", "desk lamp", "air conditioner",
    "washing machine", "electric toothbrush", "hair dryer", "monitor 27 inch", "graphics card",
    "kindle", "camping stove", "fishing kayak", "treadmill", "garden hose", "paint brush set",
    "rtx 4090",
]
SERVICE = [
    "track my order", "where is my order", "order status", "track package", "where is my package",
    "my order has not arrived", "cancel my order", "cancel order", "order cancellation",
    "return policy", "how to return an item", "start a return", "return window", "return a damaged item",
    "wrong item received return", "refund status", "refund not received", "how long does a refund take",
    "customer service", "contact customer service", "customer support phone number", "contact us",
    "talk to customer support", "shipping cost", "free shipping", "how long does shipping take",
    "delivery time", "change delivery address", "change shipping address", "late delivery",
    "gift card balance", "payment failed", "payment declined", "update payment method",
    "apply promo code", "coupon not working", "exchange an item", "exchange for a different size",
    "my account", "reset password", "login problem", "warranty claim",
]
GENDER_FORMS = {"women": ["womens {t}", "women's {t}", "{t} for women", "ladies {t}"],
                "men": ["mens {t}", "men's {t}", "{t} for men"]}
PRICE_FORMS = ["{t} under {p}", "{t} under ${p}", "{t} below {p}", "{t} less than {p} dollars",
               "{t} under {p} dollars"]
PRICE_STEPS = [10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300]
MODIFIER_STOP = {"for", "with", "and", "the", "set", "pack", "pcs", "piece", "pieces", "new", "inch",
                 "women's", "men's", "womens", "mens", "women", "men", "kids", "girls", "boys",
                 "ladies", "unisex", "size", "one", "replacement", "compatible", "fit", "fits",
                 "large", "small", "medium", "mini", "cute", "premium", "upgraded", "adult", "classic",
                 # brands named only as "compatible with ..." (the store doesn't sell them)
                 "apple", "iphone", "samsung", "galaxy", "macbook", "ipad", "airpods", "pixel",
                 # model-name words ("MacBook Pro Charger" is not a "pro charger")
                 "pro", "air", "max", "plus", "ultra", "lite", "series",
                 # halves of longer phrases ("steel toe", "no-show", "day-date")
                 "toe", "show", "any", "date"}
GLUE_SKIP = {"under", "below", "less", "than", "dollars", "for", "and"}   # words shoppers don't run together
KEYBOARD = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm",
            ["wa", "qes", "wrd", "etf", "ryg", "tuh", "yij", "uok", "ipl", "ol", "qsz", "awdxz", "sefxc",
             "drgcv", "fthvb", "gyjbn", "hukmn", "jilm", "kop", "zsxc", "xdcv", "cfvb", "vgbn", "bhnm",
             "njm", "mk"])}


def plural(t: str) -> str:
    if t not in PLURAL:
        return t
    if t.endswith(("s", "x", "ch", "sh")):
        return t + "es"
    return t + "s"


def zipf_weights(n: int) -> np.ndarray:
    w = 1.0 / np.arange(1, n + 1) ** ZIPF_EXPONENT
    return w / w.sum()


# =============================================================================================
# 1. Query universe
# =============================================================================================
def build_queries(p: pd.DataFrame, judge: RelevanceJudge, rng: random.Random):
    """Returns {family: [(query, spec, popularity), ...]} for the clean families."""
    fam = {k: [] for k in FAMILY_SHARE}
    type_counts = p["product_type"].value_counts()
    searchable = [t for t, c in type_counts.items() if c >= 8 and t not in VAGUE_TYPES]

    for t in searchable:
        fam["type"].append((plural(t), {"type": t}, type_counts[t]))

    for cat, forms in CATEGORY_QUERIES.items():
        for f in forms:
            fam["category"].append((f, {"category": cat}, (p["category"] == cat).sum() / len(forms)))

    gendered = p[p["gender"].isin(["men", "women"])]
    # a gendered query only where that gender is a real part of the type (no "men's dress")
    gender_share = gendered.groupby(["product_type", "gender"]).size() / type_counts.reindex(
        gendered.groupby(["product_type", "gender"]).size().index.get_level_values(0)).to_numpy()
    real_gender = lambda t, g: gender_share.get((t, g), 0) >= MIN_GENDER_SHARE
    for (t, g), c in gendered.groupby(["product_type", "gender"]).size().items():
        if c >= 5 and t in searchable and real_gender(t, g):
            for form in GENDER_FORMS[g]:
                fam["gender_type"].append((form.format(t=plural(t)), {"type": t, "gender": g},
                                           c / len(GENDER_FORMS[g])))

    branded = p[p["brand"] != "Unbranded"]
    brand_counts = branded["brand"].value_counts()
    good_brands = [b for b, c in brand_counts.items() if c >= 5 and re.fullmatch(r"[A-Za-z&'+. -]+", b)]
    for b in good_brands:
        fam["brand"].append((b.lower(), {"brand": b}, brand_counts[b]))
    for (b, t), c in branded.groupby(["brand", "product_type"]).size().items():
        if b in good_brands and c >= 2 and t not in VAGUE_TYPES:
            fam["brand_type"].append((f"{b.lower()} {plural(t)}", {"brand": b, "type": t}, c))

    coloured = p[p["color"] != "Unknown"]
    for (col, t), c in coloured.groupby(["color", "product_type"]).size().items():
        if c >= 3 and t in searchable:
            fam["color_type"].append((f"{col.lower()} {plural(t)}", {"type": t, "color": col}, c))

    for t in searchable:
        prices = p.loc[p["product_type"] == t, "price"]
        lo, hi = prices.quantile(0.3), prices.quantile(0.7)
        steps = [s for s in PRICE_STEPS if lo <= s <= hi] or [min(PRICE_STEPS, key=lambda s: abs(s - prices.median()))]
        for s in steps[:2]:
            form = rng.choice(PRICE_FORMS)
            fam["price"].append((form.format(t=plural(t), p=s), {"type": t, "price_max": s},
                                 type_counts[t] / len(steps[:2])))

    # combinations: colour + gender + type, gender + type + price, brand + type + price
    for (col, t, g), c in coloured[coloured["gender"].isin(["men", "women"])].groupby(
            ["color", "product_type", "gender"]).size().items():
        if c >= 3 and t in searchable and real_gender(t, g):
            q = f"{col.lower()} {plural(t)} for {g}"
            fam["combo"].append((q, {"type": t, "color": col, "gender": g}, c))
    for (t, g), c in gendered.groupby(["product_type", "gender"]).size().items():
        if c >= 10 and t in searchable and real_gender(t, g):
            s = min(PRICE_STEPS, key=lambda x: abs(x - p.loc[p["product_type"] == t, "price"].median()))
            fam["combo"].append((f"{g}s {plural(t)} under {s}", {"type": t, "gender": g, "price_max": s}, c / 2))
    for (b, t), c in branded.groupby(["brand", "product_type"]).size().items():
        if b in good_brands and c >= 4 and t not in VAGUE_TYPES:
            s = min(PRICE_STEPS, key=lambda x: abs(x - p.loc[(p["brand"] == b) & (p["product_type"] == t), "price"].median()))
            fam["combo"].append((f"{b.lower()} {plural(t)} under {s}", {"brand": b, "type": t, "price_max": s}, c / 2))

    # phrases: describing words that come right before a product type in real titles
    # ("Wireless Earbuds", "Ankle Boots"). One word, or two when that pair is how it is usually said
    # ("bone conduction headphones").
    brand_words = {b.lower() for b in good_brands}
    colours = {c.lower() for c in p["color"].unique()}
    head_nouns = {t.split()[-1] for t in p["product_type"].unique()}
    head_nouns |= {h + "s" for h in head_nouns} | {h + "es" for h in head_nouns}
    bad_word = lambda w: (len(w) < 3 or not w.isalpha() or w in MODIFIER_STOP or w in brand_words
                          or w in colours or w in head_nouns)
    one, two = Counter(), Counter()
    for title, t in zip(p["title"], p["product_type"]):
        if t in VAGUE_TYPES:
            continue
        m = re.search(r"\b(?:([a-z-]+) )?([a-z-]+) " + re.escape(t) + r"(?:s|es)?\b", title.lower())
        if not m or bad_word(m.group(2)):
            continue
        one[(m.group(2), t)] += 1
        if m.group(1) and not bad_word(m.group(1)):
            two[(m.group(1) + " " + m.group(2), t)] += 1
    pairs = {(mod, t): c for (mod, t), c in two.items() if c >= 5 and c >= 0.5 * one[(mod.split()[1], t)]}
    half_phrases = {(mod.split()[1], t) for mod, t in pairs}       # "cancelling" of "noise cancelling"
    for (mod, t), c in one.items():
        if c >= 4 and (mod, t) not in half_phrases:
            fam["phrase"].append((f"{mod} {plural(t)}", {"type": t, "keywords": mod.split()}, c))
    for (mod, t), c in pairs.items():
        fam["phrase"].append((f"{mod} {plural(t)}", {"type": t, "keywords": mod.split()}, c))

    for word, t, cat in SYNONYMS:
        if (p["product_type"] == t).sum() == 0:
            continue
        spec = {"type": t, **({"category": cat} if cat else {})}
        fam["synonym"].append((word, spec, (p["product_type"] == t).sum()))

    for q in OUT_OF_CATALOG:
        fam["out_of_catalog"].append((q, {"out_of_catalog": True}, 1.0))
    for q in SERVICE:
        fam["service"].append((q, {"service": True}, 1.0))

    # keep only queries with at least one right answer in the catalog (except OOC and help questions)
    for f in list(fam):
        if f in ("out_of_catalog", "service", "typo", "glued"):
            continue
        seen, kept = set(), []
        for q, spec, pop in sorted(fam[f], key=lambda x: -x[2]):
            if q in seen:
                continue
            if (judge.grade(spec) == 2).any():
                kept.append((q, spec, pop))
                seen.add(q)
        fam[f] = kept
    return fam


def make_typo(word: str, rng: random.Random) -> str:
    """One realistic slip: neighbouring key, missing letter, doubled letter or swapped letters."""
    w = list(word)
    i = rng.randint(1, len(w) - 2)
    op = rng.choices(["neighbour", "delete", "double", "swap"], weights=[4, 3, 2, 3])[0]
    if op == "neighbour" and w[i] in KEYBOARD:
        w[i] = rng.choice(KEYBOARD[w[i]])
    elif op == "delete":
        del w[i]
    elif op == "double":
        w.insert(i, w[i])
    else:
        w[i], w[i + 1] = w[i + 1], w[i]
    return "".join(w)


def add_noisy_variants(fam: dict, traffic: dict, vocab: set, rng: random.Random):
    """Typos and glued words, made from queries in proportion to how often those are searched."""
    pool = [(q, spec, f) for f in ("type", "phrase", "gender_type", "brand", "brand_type",
                                   "color_type", "price", "combo", "category")
            for (q, spec, _), w in zip(fam[f], traffic[f])]
    weights = [w for f in ("type", "phrase", "gender_type", "brand", "brand_type", "color_type",
                           "price", "combo", "category") for w in traffic[f]]
    typo_seen, glued_seen = {}, {}
    for _ in range(6000):
        q, spec, f = rng.choices(pool, weights=weights)[0]
        words = q.split()
        cand = [i for i, w in enumerate(words) if len(w) >= 4 and w.isalpha()]
        if cand:
            i = rng.choice(cand)
            bad = make_typo(words[i], rng)
            if bad not in vocab and bad != words[i]:
                tq = " ".join(words[:i] + [bad] + words[i + 1:])
                typo_seen.setdefault(tq, [tq, spec, q, f, 0])[4] += 1
        alpha = [i for i in range(len(words) - 1) if words[i].isalpha() and words[i + 1].isalpha()
                 and not {words[i], words[i + 1]} & GLUE_SKIP]
        if alpha and rng.random() < 0.25:
            i = rng.choice(alpha)
            gq = " ".join(words[:i] + [words[i] + words[i + 1]] + words[i + 2:])
            glued_seen.setdefault(gq, [gq, spec, q, f, 0])[4] += 1
    return list(typo_seen.values()), list(glued_seen.values())


# =============================================================================================
# Review sheet for the team (docs/review/phase2_queries.md)
# =============================================================================================
REVIEW_KIND = {"type": "product type", "phrase": "described product", "category": "category",
               "gender_type": "for men/women", "brand": "brand", "brand_type": "brand + product",
               "color_type": "colour + product", "price": "price limit", "combo": "several conditions",
               "synonym": "everyday word", "typo": "typo", "glued": "words run together",
               "out_of_catalog": "not sold here", "service": "help question"}


def in_words(spec: dict) -> str:
    """A spec in plain words: {"type": "sandal", "gender": "women"} -> "sandal, for women"."""
    if spec.get("service"):
        return "help with an order or account"
    if spec.get("out_of_catalog"):
        return "a product the store doesn't sell"
    if spec.get("brand") and not spec.get("type") and not spec.get("category"):
        out = f"anything by {spec['brand']}"
    else:
        parts = [spec[k] if k != "color" else spec[k].lower() for k in ("color", "brand") if spec.get(k)]
        parts += [" ".join(spec.get("keywords", [])), spec.get("type") or spec.get("category")]
        out = " ".join(x for x in parts if x)
    if spec.get("gender"):
        out += f", for {spec['gender']}"
    if spec.get("category") and spec.get("type"):
        out += f" (in {spec['category']})"
    if spec.get("price_max") is not None:
        out += f", max ${spec['price_max']}"
    return out


def write_review_sheet(logs: pd.DataFrame, truth: pd.DataFrame, path: str):
    t = truth.set_index("query")
    sample = logs.sample(30, random_state=2026).sort_values("timestamp")
    rows = ["| # | Shopper typed | Kind | What they wanted | Old search found |", "|---|---|---|---|---|"]
    for i, r in enumerate(sample.itertuples(), 1):
        rows.append(f"| {i} | `{r.query}` | {REVIEW_KIND[t.at[r.query, 'family']]} | "
                    f"{in_words(json.loads(t.at[r.query, 'spec']))} | {r.result_count:,} |")
    syn = ["| Shopper says | Catalog word |", "|---|---|"] + [f"| {a} | {b} |" for a, b, _ in SYNONYMS]
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"""# Phase 2 review: do these look like real searches?

**Who:** any team member · **Time:** about 15 minutes · **What to do:** read the two tables and note anything a
real shopper would *not* type, or a synonym pair that is wrong. Write notes at the bottom or tell Claude.
(This file is rebuilt by `python data/generate_search_logs.py`, so copy notes elsewhere before re-running.)

## 30 random searches from the simulated logs

Picked at random from the {len(logs):,} logged searches, so common queries show up more often, as they would in a
real store. "Old search found" is how many products the old keyword search returned (0 = a zero-result search).

{chr(10).join(rows)}

## Synonym list ({len(SYNONYMS)} pairs)

Everyday words shoppers use that product titles rarely contain. The new search system uses this list; the old
one doesn't.

{chr(10).join(syn)}

## Your notes

-
""")


# =============================================================================================
# 2-5. Traffic, sessions, replay, clicks
# =============================================================================================
def main():
    rng = random.Random(SEED)
    np_rng = np.random.default_rng(SEED)
    products = pd.read_csv(os.path.join(HERE, "products.csv"), keep_default_na=False)
    judge = RelevanceJudge(products)
    legacy = LegacyKeywordSearch(products)
    vocab = {w for t in products["title"] for w in re.findall(r"[a-z]+", t.lower())}

    print("Building the query universe ...")
    fam = build_queries(products, judge, rng)

    # out-of-catalog check: none of these may have a matching product type in the catalog
    types = set(products["product_type"])
    for q, _, _ in fam["out_of_catalog"]:
        assert q not in types and q.rstrip("s") not in types, f"{q!r} is sold in the catalog"

    # traffic share within each family: Zipf over queries ranked by how popular they are
    # (popularity x random noise, so the biggest product type does not top every list)
    traffic = {}
    for f, items in fam.items():
        if items:
            noisy = [x[2] * np_rng.lognormal(0, POPULARITY_NOISE) for x in items]
            order = np.argsort(-np.array(noisy), kind="stable")
            w = np.empty(len(items))
            w[order] = zipf_weights(len(items))
            traffic[f] = w * FAMILY_SHARE[f]

    typos, glued = add_noisy_variants(fam, traffic, vocab, rng)
    universe = []   # (query, spec, family, clean query)
    weights = []
    for f, items in fam.items():
        if f in ("typo", "glued") or not items:
            continue
        for (q, spec, _), w in zip(items, traffic[f]):
            universe.append((q, spec, f, q))
            weights.append(w)
    # each misspelling gets traffic in proportion to how often it was produced, i.e. typos of
    # popular queries are common but spread over many different misspellings
    for f, items in (("typo", typos), ("glued", glued)):
        w = np.array([x[4] for x in items], dtype=float)
        w = w / w.sum() * FAMILY_SHARE[f]
        for (q, spec, clean, base_f, _), wi in zip(items, w):
            universe.append((q, spec, f, clean))
            weights.append(wi)
    # a query can come from two families ("luggage" is a type and a category): keep it once
    first = {}
    for i, u in enumerate(universe):
        first.setdefault(u[0], i)
    merged_w = Counter()
    for i, u in enumerate(universe):
        merged_w[first[u[0]]] += weights[i]
    keep = sorted(first.values())
    universe = [universe[i] for i in keep]
    weights = np.array([merged_w[i] for i in keep])
    weights = weights / weights.sum()
    base_family = {q: f for f, items in fam.items() for q, _, _ in items}
    for q, _, clean, bf, _ in typos + glued:
        base_family[q] = bf

    # --- sessions
    print(f"Simulating {N_SEARCHES:,} searches ...")
    day_w = np.array([(1.15 if (START + timedelta(d)).weekday() >= 5 else 1.0) * (1 + 0.1 * d / DAYS)
                      for d in range(DAYS)])
    hour_w = np.array([2, 1, 1, 1, 1, 2, 3, 5, 6, 6, 6, 7, 8, 7, 6, 6, 7, 8, 9, 11, 12, 12, 9, 5], dtype=float)
    q_index = {u[0]: i for i, u in enumerate(universe)}
    rows = []
    sess = 0
    while len(rows) < N_SEARCHES:
        sess += 1
        day = np_rng.choice(DAYS, p=day_w / day_w.sum())
        hour = np_rng.choice(24, p=hour_w / hour_w.sum())
        ts = START + timedelta(days=int(day), hours=int(hour), minutes=int(np_rng.integers(60)))
        n = int(np_rng.choice([1, 2, 3, 4], p=[0.45, 0.30, 0.15, 0.10]))
        pending = None
        for _ in range(n):
            if pending is not None:
                i, pending = pending, None
            else:
                i = int(np_rng.choice(len(universe), p=weights))
            q, spec, f, clean = universe[i]
            rows.append({"session_id": f"S{sess:06d}", "query": q, "timestamp": ts, "_i": i})
            ts += timedelta(seconds=int(np_rng.integers(20, 240)))
            if f in RETRY_AFTER_ZERO and legacy.matches(q).size == 0 and rng.random() < RETRY_AFTER_ZERO[f]:
                if clean in q_index:
                    pending = q_index[clean]
            if len(rows) >= N_SEARCHES:
                break

    # --- replay through the old keyword search, and clicks
    print("Replaying through the old keyword search and simulating clicks ...")
    cache = {}
    search_rows, click_rows = [], []
    rows.sort(key=lambda r: r["timestamp"])
    pop = products["popularity"].to_numpy()
    stock = products["in_stock"].to_numpy()
    for k, r in enumerate(rows, 1):
        q, spec, f, clean = universe[r["_i"]]
        if q not in cache:
            count, top = legacy.search(q, top_k=10)
            cache[q] = (count, top, judge.grade(spec))
        count, top, grades = cache[q]
        sid = f"SR{k:07d}"
        clicked_any = bought_any = 0
        for pos, idx in enumerate(top, 1):
            g = int(grades[idx])
            p_click = EXAMINATION ** (pos - 1) * ATTRACTIVENESS[g] * (0.5 + pop[idx])
            if not stock[idx]:
                p_click *= OUT_OF_STOCK_FACTOR
            if np_rng.random() >= p_click:
                continue
            cart = int(np_rng.random() < ADD_TO_CART[g])
            bought = int(cart and stock[idx] and np_rng.random() < PURCHASE_GIVEN_CART[g])
            click_rows.append({"click_id": f"C{len(click_rows) + 1:07d}", "search_id": sid,
                               "product_id": products.at[idx, "product_id"], "position": pos,
                               "clicked": 1, "add_to_cart": cart, "purchased": bought})
            clicked_any, bought_any = 1, max(bought_any, bought)
        search_rows.append({"search_id": sid, "session_id": r["session_id"], "query": q,
                            "timestamp": r["timestamp"].isoformat(timespec="seconds"),
                            "result_count": count, "clicked": clicked_any, "purchased": bought_any})

    logs = pd.DataFrame(search_rows)
    clicks = pd.DataFrame(click_rows)
    logs.to_csv(os.path.join(HERE, "search_logs.csv"), index=False)
    clicks.to_csv(os.path.join(HERE, "click_logs.csv"), index=False)

    # --- ground truth (for evaluation only)
    os.makedirs(os.path.join(HERE, "simulation_truth"), exist_ok=True)
    truth = pd.DataFrame([{"query": q, "clean_query": clean, "family": f,
                           "base_family": base_family.get(q, f),
                           "intent": intent_of(spec),
                           "spec": json.dumps(spec, sort_keys=True)} for q, spec, f, clean in universe])
    truth.to_csv(os.path.join(HERE, "simulation_truth", "query_specs.csv"), index=False)

    # --- intent labels (FastText training data): every distinct query with its intent
    truth[["query", "intent"]].to_csv(os.path.join(HERE, "query_intent_labels.csv"), index=False)

    # --- synonym dictionary
    pd.DataFrame([{"term": w, "canonical_synonym": t} for w, t, _ in SYNONYMS
                  if (products["product_type"] == t).any()]).to_csv(
        os.path.join(HERE, "synonym_dictionary.csv"), index=False)

    # --- typo test set: one realistic typo of each catalog word people search for
    words = set()
    for f in ("type", "phrase", "brand", "color_type", "category"):
        for q, _, _ in fam[f]:
            words.update(w for w in q.split() if len(w) >= 5 and w.isalpha())
    typo_rows, seen = [], set()
    for w in sorted(words):
        bad = make_typo(w, rng)
        if bad != w and bad not in vocab and bad not in seen:
            typo_rows.append({"misspelled": bad, "correct": w})
            seen.add(bad)
    pd.DataFrame(typo_rows).to_csv(os.path.join(HERE, "typo_test_set.csv"), index=False)

    os.makedirs(os.path.join(ROOT, "docs", "review"), exist_ok=True)
    write_review_sheet(logs, truth, os.path.join(ROOT, "docs", "review", "phase2_queries.md"))

    # --- summary
    logs["family"] = logs["query"].map(truth.set_index("query")["family"])
    zero = logs["result_count"] == 0
    print(f"\nsearch_logs.csv: {len(logs):,} searches, {logs['query'].nunique():,} distinct queries, "
          f"{logs['session_id'].nunique():,} sessions")
    print(f"click_logs.csv:  {len(clicks):,} clicks")
    print(f"Zero-result rate (old keyword search): {zero.mean():.1%}")
    print(f"Searches with a click: {logs['clicked'].mean():.1%} | with a purchase: {logs['purchased'].mean():.1%}")
    print("\nBy kind of query:")
    print(logs.groupby("family").agg(share=("query", lambda s: len(s) / len(logs)),
                                     zero_rate=("result_count", lambda s: (s == 0).mean()),
                                     ctr=("clicked", "mean"), conversion=("purchased", "mean"))
          .round(3).sort_values("share", ascending=False).to_string())
    print(f"\nquery_intent_labels.csv: {len(truth):,} | synonym_dictionary.csv: {len(SYNONYMS)} | "
          f"typo_test_set.csv: {len(typo_rows)}")


if __name__ == "__main__":
    main()
