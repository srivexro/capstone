"""
Phase 1 - Build the product catalog from the Amazon US 2023 dataset.

Input : data/raw/amazon_products.csv and data/raw/amazon_categories.csv (Kaggle, ODC-By licence;
        see data/raw/README.md for where to download them).
Output: data/products.csv               the catalog the search engine indexes (about 16,000 products)
        data/catalog_cleaning_log.csv   how many rows each cleaning rule removed (used in the EDA)
        data/brand_vocabulary.csv       the brand list learned from product titles

What the script does, in plain words:
  1. Load the 1.4M products and attach each product's category name.
  2. Keep the 16 everyday categories the team chose.
  3. Clean: drop products with no price, duplicate titles, very short titles and extreme prices.
  4. Learn a brand list from the titles (a word that starts many titles is probably a brand).
  5. Take a random sample of 1,000 products per category.
  6. Add derived fields: brand, product type, colour, gender, discount, popularity, stock status
     and a short description written from those fields.

Run:  python data/prepare_catalog.py
Every random step uses a fixed seed, so the output is the same on every computer.
"""
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
SEED = 42
PER_CATEGORY = 1000
IN_STOCK_RATE = 0.92          # simulated: the dataset has no stock information

# ---------------------------------------------------------------------------------------------
# The 16 categories, grouped into four departments (the grouping is only used for reporting).
# ---------------------------------------------------------------------------------------------
DEPARTMENTS = {
    "Fashion": ["Men's Shoes", "Women's Shoes", "Men's Clothing", "Women's Clothing"],
    "Bags & Travel": ["Women's Handbags", "Backpacks", "Luggage"],
    "Electronics & Watches": ["Headphones & Earbuds", "Cell Phones & Accessories", "Laptop Accessories",
                              "Men's Watches", "Women's Watches"],
    "Home & Personal": ["Kitchen & Dining", "Skin Care Products"],
    "Toys & Leisure": ["Toys & Games", "Sports & Fitness"],
}
CATEGORY_DEPARTMENT = {c: d for d, cats in DEPARTMENTS.items() for c in cats}
# Kaggle's "Cell Phones & Accessories" holds no phones (3 refurbished phones in 1.4M products, none of them
# sampled), only cases, chargers and screen protectors. Shown under an honest name so nobody expects phones.
DISPLAY_NAMES = {"Cell Phones & Accessories": "Phone Accessories"}
CATEGORIES = list(CATEGORY_DEPARTMENT)

# ---------------------------------------------------------------------------------------------
# Brand learning settings.
# A first word is treated as a brand when it starts at least BRAND_MIN_TITLES titles AND, of all the
# titles containing that word, at least BRAND_MIN_FIRST_SHARE have it as the first word.
# "Sony" passes (it is almost always the first word); "Black" fails (it appears all over titles).
# ---------------------------------------------------------------------------------------------
BRAND_MIN_TITLES = 5
BRAND_MIN_FIRST_SHARE = 0.6
# If one second word follows a brand in at least this share of its titles, the brand has two words
# ("Kate" -> "Kate Spade", "Pagani" -> "Pagani Design").
BRAND_SECOND_WORD_SHARE = 0.7

# Words that often start titles but are not brands (found by reading the learned list).
NOT_BRANDS = {
    "men's", "women's", "mens", "womens", "men", "women", "ladies", "ladies'", "lady's", "womens'",
    "unisex", "unisex-adult", "unisex-adult's", "unisex's", "gents", "boys", "girls", "kids",
    "originals", "contemporary", "fancy", "collections", "since", "artist", "image", "reaction",
    "final", "mad", "glacier", "irish", "australian", "nordic", "venture", "alliance", "duke", "los",
    "wc", "sst", "dr", "dr.", "mrs.", "peter", "anna", "jason", "lauren", "carmen", "charlotte",
    "betty", "bella", "staci", "majestic", "goldtone", "supplying", "drunk", "sol", "ultimate",
    "upgraded", "new", "the", "for", "compatible", "replacement", "genuine", "premium", "original",
    "power", "ami", "kpop", "mount-it!", "london", "general", "bluetooth", "wireless", "usb",
}
# Well-known two-word brands written in full. Checked before the learned list.
KNOWN_MULTIWORD_BRANDS = [
    "Under Armour", "Calvin Klein", "Tommy Hilfiger", "New Balance", "Michael Kors", "Kate Spade",
    "Hamilton Beach", "Black Diamond", "Ralph Lauren", "Polo Ralph Lauren", "Steve Madden",
    "Dr. Martens", "Dr. Scholl's", "Kenneth Cole", "Estee Lauder", "La Roche-Posay", "Amazon Basics",
    "Amazon Essentials", "Burt's Bees", "Paula's Choice", "Franklin Sports", "Harley-Davidson",
    "Armani Exchange", "Vera Bradley", "Tory Burch", "Lucky Brand", "Levi's", "The North Face",
    "Lone Peak", "Black+Decker", "Bath & Body Works", "OXO Good Grips", "Peter Thomas Roth",
    "Taylors of Harrogate", "Joyce Chen", "Park Tool", "Melissa & Doug", "London Fog", "Mrs. Anderson's",
]
# A first word written in capitals (AGPTEK, BISSELL) is also a brand, unless it is an abbreviation
# or an everyday English word (TREATMENT, NEW).
CAPS_NOT_BRANDS = {
    "usb", "led", "lcd", "hd", "uv", "ac", "dc", "pu", "pvc", "rfid", "tpu", "spf", "bts", "nfl", "nba",
    "mlb", "ncaa", "usa", "xl", "xxl", "pc", "tv", "gps", "oem", "ecwcs", "diy", "rgb", "ipx", "hepa",
    "anc", "enc", "tws", "oled", "mag", "pcs", "pack", "set", "kit", "mini", "pro", "max", "plus",
}

# ---------------------------------------------------------------------------------------------
# Product type vocabulary: the head nouns shoppers search for. Singular form; plurals match too.
# Longer phrases win over shorter ones ("screen protector" beats "protector").
# ---------------------------------------------------------------------------------------------
PRODUCT_TYPES = [
    # footwear
    "sneaker", "running shoe", "walking shoe", "shoe", "boot", "sandal", "slipper", "loafer", "clog",
    "mule", "heel", "pump", "flat", "oxford", "moccasin", "flip flop", "flip-flop", "slide", "cleat",
    "espadrille", "wedge", "chukka",
    # clothing
    "t-shirt", "tee", "shirt", "polo", "blouse", "top", "tank top", "sweater", "cardigan", "hoodie",
    "sweatshirt", "jacket", "coat", "vest", "blazer", "suit", "dress", "skirt", "jeans", "pant",
    "trouser", "short", "legging", "jogger", "sweatpant", "jumpsuit", "romper", "swimsuit", "bikini",
    "sock", "underwear", "boxer brief", "boxer", "brief", "bra", "sports bra", "pajama", "robe",
    "lingerie", "bodysuit", "shapewear", "kimono", "tunic", "overall", "scrub", "uniform", "costume", "jean", "pantyhose", "panty", "stocking", "tights",
    "corset", "body shaper", "nightgown", "gown", "parka", "peacoat", "windbreaker", "anorak",
    "pullover", "bathrobe", "boardshort", "swim trunk", "tracksuit", "beanie", "hat", "cap", "scarf",
    "belt", "tie", "glove",
    # bags & travel
    "handbag", "purse", "tote", "tote bag", "crossbody", "crossbody bag", "shoulder bag", "clutch",
    "wallet", "wristlet", "satchel", "hobo", "bag", "backpack", "daypack", "sling bag", "duffel",
    "duffle", "luggage", "suitcase", "spinner", "carry-on", "garment bag", "luggage set",
    "packing cube", "luggage tag", "pouch",
    # audio, phone, laptop
    "headphone", "earbud", "earphone", "headset", "earpiece", "speaker", "microphone",
    "screen protector", "camera lens protector", "lens protector", "phone case", "case", "cover",
    "charger", "charging cable", "cable", "power bank", "portable charger", "adapter", "power supply",
    "battery", "stand", "mount", "holder", "phone grip", "stylus", "laptop sleeve", "sleeve",
    "laptop bag", "laptop backpack", "keyboard", "mouse", "mouse pad", "docking station", "dock",
    "hub", "cooling pad", "privacy screen", "privacy filter", "skin", "keyboard cover", "lcd screen",
    "screen replacement", "replacement screen",
    "sticker", "decal", "lens", "camera lens", "ring light", "selfie stick", "tripod", "gimbal",
    "repair kit", "tool kit", "laptop desk", "lap desk", "desk", "tray", "ear pad", "ear tip",
    # watches
    "watch", "smartwatch", "pocket watch", "watch band", "watch strap", "band", "strap",
    # kitchen & home appliances
    "knife", "cutting board", "pan", "pot", "skillet", "cookware set", "bakeware", "baking sheet",
    "mug", "cup", "glass", "tumbler", "water bottle", "bottle", "plate", "bowl", "utensil", "spatula",
    "whisk", "slicer", "peeler", "grater", "can opener", "strainer", "colander", "kettle", "teapot",
    "coffee maker", "espresso machine", "coffee grinder", "grinder", "blender", "mixer", "toaster",
    "air fryer", "fryer", "microwave", "oven", "cooker", "rice cooker", "slow cooker",
    "pressure cooker", "food processor", "juicer", "scale", "thermometer", "timer", "container",
    "storage container", "lunch box", "apron", "tea", "coffee", "k-cup", "pod", "filter",
    "water filter", "air filter", "refrigerator", "freezer", "ice maker", "cooler", "dishwasher",
    "washer", "dryer", "vacuum", "humidifier", "dehumidifier", "air purifier", "heater", "fan",
    "air conditioner", "iron", "steamer", "sewing machine", "hose", "basket", "organizer", "rack",
    "hamper", "tongs", "saucepan", "scoop", "maker", "waffle maker", "scissors", "squeezer", "tamper",
    "cleaner", "descaler", "receptacle", "vent", "range hood", "heating element", "thermostat",
    "valve", "gasket", "knob", "drip pan", "burner",
    # skin care
    "moisturizer", "cream", "lotion", "serum", "cleanser", "face wash", "toner", "sunscreen", "mask",
    "face mask", "eye cream", "eye patch", "scrub", "exfoliator", "body wash", "soap", "lip balm",
    "oil", "gel", "balm", "mist", "peel", "retinol", "deodorant", "shaving cream", "razor",
    "body butter", "butter", "hand wash", "conditioner", "shampoo", "self tanner", "mousse", "lip tint",
    "facial pad", "patch", "spray", "powder", "foundation", "primer", "stick",
    # sports & fitness
    "dumbbell", "kettlebell", "resistance band", "yoga mat", "mat", "jump rope", "foam roller",
    "glove", "helmet", "ball", "racket", "paddle", "pickleball paddle", "golf ball", "golf club",
    "tent", "sleeping bag", "headlamp", "flashlight", "knee brace", "brace", "compression sleeve",
    "compression sock", "goggle", "swim cap", "bike light", "lock", "pump", "tracker", "net",
    "ear plug", "dart", "dartboard", "football", "basketball", "soccer ball", "volleyball", "baseball",
    "knee pad", "pad", "brush", "wrench", "tool", "grease", "carrier", "mirror", "cushion", "whistle",
    "skateboard", "scooter", "fishing rod", "reel", "lure", "bat", "hammock",
    # bike parts: the catalog has no bicycles (only toddler balance bikes), so "bike" is never a type here
    "inner tube", "bike tube", "replacement tube", "tire", "chain", "pedal", "toe clip", "horn", "bell", "saddle", "kickstand", "shift kit",
    "bike rack", "valve", "seat", "handle grip", "handlebar grip", "bar grip", "bike grip", "brake", "tail light", "lube", "lubricant",
    "ear pad", "earpad", "ear cushion", "wheel", "caster",
    # toys & games
    "toy", "building set", "building toy set", "building toy", "building kit", "doll house",
    "flashcard", "flash card", "airplane", "toy kitchen", "kitchen playset", "building block", "block", "brick", "doll", "dollhouse",
    "action figure", "figure", "figurine", "playset", "play set", "puzzle", "jigsaw puzzle",
    "board game", "card game", "game", "trading card", "plush", "stuffed animal", "plushie",
    "toy car", "remote control car", "rc car", "drone", "train set", "kite", "slime", "play dough",
    "stem kit", "science kit", "craft kit", "magnetic tile", "fidget toy", "squishy", "water gun",
    "bubble machine", "ride-on", "tricycle", "balance bike", "rocking horse", "teether", "rattle",
    "stacking toy", "vehicle", "truck", "robot", "dinosaur", "yo-yo", "card",
]
# Products that accessories are made for. After "for" / "compatible with" these name the device, not the product.
DEVICE_TYPES = {"watch", "smartwatch", "headphone", "earbud", "earphone", "headset", "laptop", "tablet", "phone",
                "luggage", "suitcase", "carry-on", "spinner", "backpack", "bag", "tote", "tote bag", "handbag",
                "purse", "shoe", "sneaker", "boot", "scooter", "coffee maker", "camera", "kayak"}
# Sticker titles list everything the sticker goes on ("Sticker for Laptop, Water Bottle"), so when one
# of these words appears in the first phrase it decides the type.
PRIORITY_TYPES = ["sticker", "decal"]
TYPE_FALLBACK = {   # used when no vocabulary word is found in the title
    "Men's Shoes": "shoe", "Women's Shoes": "shoe", "Men's Clothing": "clothing",
    "Women's Clothing": "clothing", "Women's Handbags": "handbag", "Backpacks": "backpack",
    "Luggage": "luggage", "Headphones & Earbuds": "headphone",
    "Phone Accessories": "phone accessory", "Laptop Accessories": "laptop accessory",
    "Men's Watches": "watch", "Women's Watches": "watch", "Kitchen & Dining": "kitchen item",
    "Toys & Games": "toy", "Skin Care Products": "skin care product",
    "Sports & Fitness": "fitness item",
}

COLORS = {  # colour word -> colour name used in the catalog
    "black": "Black", "white": "White", "grey": "Grey", "gray": "Grey", "silver": "Silver",
    "gold": "Gold", "rose gold": "Rose Gold", "blue": "Blue", "navy": "Navy", "red": "Red",
    "green": "Green", "olive": "Olive", "pink": "Pink", "purple": "Purple", "brown": "Brown",
    "tan": "Tan", "beige": "Beige", "khaki": "Khaki", "yellow": "Yellow", "orange": "Orange",
    "burgundy": "Burgundy", "maroon": "Burgundy", "wine": "Burgundy", "teal": "Teal",
    "ivory": "Ivory", "cream": "Ivory", "clear": "Clear", "multicolor": "Multicolour",
    "multicolour": "Multicolour", "charcoal": "Grey", "camel": "Brown",
}
NO_COLOR_CATEGORIES = {"Skin Care Products"}    # colour words there describe ingredients, not products

# Toy titles say "for boys and girls" about children; that is not a men's/women's product filter.
NO_GENDER_CATEGORIES = {"Toys & Games"}
WOMEN_WORDS = r"\b(?:women|womens|women's|woman|ladies|lady|girls?|female)\b"
MEN_WORDS = r"\b(?:men|mens|men's|man|boys?|male|gents?)\b"


# =============================================================================================
# Steps
# =============================================================================================
def load_raw() -> pd.DataFrame:
    products = pd.read_csv(os.path.join(RAW, "amazon_products.csv"))
    categories = pd.read_csv(os.path.join(RAW, "amazon_categories.csv"))
    df = products.merge(categories, left_on="category_id", right_on="id", how="left")
    return df.drop(columns=["id"])


def normalise_text(s: pd.Series) -> pd.Series:
    """Straighten curly apostrophes and collapse repeated spaces."""
    s = s.fillna("").astype(str)
    s = s.str.replace("[’‘`´]", "'", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


def clean(df: pd.DataFrame, log: list) -> pd.DataFrame:
    def step(name, before, after, why):
        log.append({"step": name, "rows_before": len(before), "rows_after": len(after),
                    "rows_removed": len(before) - len(after), "reason": why})
        return after

    df = step("all products", df, df, "Kaggle file, all 248 categories")
    df = step("keep 16 categories", df, df[df["category_name"].isin(CATEGORIES)],
              "focus on everyday categories that are easy to demo")

    df = df.copy()
    df["title"] = normalise_text(df["title"])
    df = step("drop price 0", df, df[df["price"] > 0], "no price shown on Amazon (often unavailable)")

    words = df["title"].str.split().str.len()
    df = step("drop short titles", df, df[words >= 3], "fewer than 3 words: too little to search on")

    ascii_share = df["title"].apply(lambda t: sum(ch.isascii() for ch in t) / max(len(t), 1))
    df = step("drop non-English titles", df, df[ascii_share >= 0.9], "mostly non-Latin characters")

    key = df["title"].str.lower()
    df = df.assign(_key=key).sort_values("reviews", ascending=False, kind="stable")
    df = step("drop duplicate titles", df, df.drop_duplicates(["category_name", "_key"]),
              "same title listed more than once (colour/size variants); kept the most reviewed")
    df = df.drop(columns="_key")

    cap = df.groupby("category_name")["price"].transform(lambda p: p.quantile(0.995))
    df = step("drop extreme prices", df, df[df["price"] <= cap],
              "above the 99.5th price percentile of its category (luxury outliers, bulk lots)")
    return df


def first_words(title: str) -> list:
    return [w.strip(",:;|-()[]®™") for w in title.split()]


def learn_brands(titles: pd.Series) -> pd.DataFrame:
    """Learn a brand list from the first words of titles (see BRAND_* settings at the top)."""
    first, anywhere, first_two = Counter(), Counter(), Counter()
    casing = {}
    for t in titles:
        ws = [w for w in first_words(t) if w]
        if not ws:
            continue
        low = [w.lower() for w in ws]
        anywhere.update(set(low))
        first[low[0]] += 1
        casing.setdefault(low[0], Counter())[ws[0]] += 1
        if len(ws) > 1:
            first_two[(low[0], ws[1])] += 1

    rows = []
    for word, n in first.items():
        share = n / anywhere[word]
        if (n < BRAND_MIN_TITLES or share < BRAND_MIN_FIRST_SHARE or word in NOT_BRANDS
                or not word[0].isalpha() or sum(ch.isdigit() for ch in word) >= 2):   # part numbers
            continue
        name = casing[word].most_common(1)[0][0]
        if not name[0].isupper():
            continue
        # Two-word brand? (one capitalised second word dominates)
        seconds = [(w2, c) for (w1, w2), c in first_two.items() if w1 == word]
        if seconds:
            w2, c = max(seconds, key=lambda x: x[1])
            if (c / n >= BRAND_SECOND_WORD_SHARE and w2[:1].isupper() and w2.lower() not in NOT_BRANDS
                    and not re.search(r"\d", w2) and w2.lower() not in PRODUCT_TYPE_WORDS):
                name = f"{name} {w2}"
        rows.append({"brand": name, "titles_starting_with_it": n, "first_word_share": round(share, 2)})
    learned = pd.DataFrame(rows)
    known = pd.DataFrame({"brand": KNOWN_MULTIWORD_BRANDS, "titles_starting_with_it": np.nan,
                          "first_word_share": np.nan})
    out = pd.concat([known, learned[~learned["brand"].str.lower().isin(
        [b.lower() for b in KNOWN_MULTIWORD_BRANDS])]], ignore_index=True)
    out["source"] = np.where(out["titles_starting_with_it"].isna(), "hand-checked list", "learned from titles")
    return out.sort_values("titles_starting_with_it", ascending=False, na_position="first")


PRODUCT_TYPE_WORDS = {w for t in PRODUCT_TYPES for w in t.split()}


def english_words(min_count: int = 1_000_000) -> set:
    """Everyday English words, from SymSpell's word-frequency list (the same list the search engine uses)."""
    import importlib.resources
    path = importlib.resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
    words = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            w, c = line.split()
            if int(c) >= min_count:
                words.add(w)
    return words


def make_brand_finder(brand_table: pd.DataFrame):
    brands = sorted(brand_table["brand"], key=len, reverse=True)      # longest first
    lowered = [(b.lower(), b) for b in brands]
    common = english_words()

    def find(title: str) -> str:
        t = title.lower()
        for low, brand in lowered:
            if t.startswith(low) and (len(t) == len(low) or not t[len(low)].isalnum()):
                return brand
        first = first_words(title)[0] if title else ""
        if (len(first) >= 3 and first.isalpha() and first.isupper()
                and first.lower() not in CAPS_NOT_BRANDS and first.lower() not in common
                and first.lower() not in NOT_BRANDS and first.lower() not in PRODUCT_TYPE_WORDS):
            return first
        return "Unbranded"
    return find


_TYPE_PATTERNS = [(t, re.compile(r"\b" + re.escape(t).replace(r"\ ", r"[\s-]") + r"(?:s|es)?\b"))
                  for t in PRODUCT_TYPES]
_SEGMENT_END = re.compile(r"\s(?:for|with|compatible|by|fits?|designed)\s|[,|(\[:–]| - ")
_MARKERS = r"(?:designed\s+for|compatible\s+(?:with|for)|replacement\s+for|for|fits?|compatible)"
# the title cut into phrases; "marker" is set when the phrase follows for / compatible with / fits
_PHRASE = re.compile(r"(?:^|\s(?P<marker>" + _MARKERS + r")\s|\s(?:with|by)\s|[,|(\[\]:–/]| - )"
                     r"(?P<phrase>[^,|(\[\]:–/]*?)(?=\s(?:" + _MARKERS + r"|with|by)\s|[,|(\[\]:–/]| - |$)")


def product_type(title: str, category: str) -> str:
    """The head noun: the LAST product word in the title's first phrase.
    'Refrigerator Water Filter, Replacement for Samsung ...' -> 'filter'."""
    t = re.sub(r"^\s*[\[(][^\])]*[\])]\s*", "", title.lower())   # drop a leading "[2 Pack]"
    first_phrase = _SEGMENT_END.split(t, maxsplit=1)[0]
    for word in PRIORITY_TYPES:
        if re.search(r"\b" + word + r"s?\b", first_phrase):
            return word
    # 1) the last product word of the first phrase ("... Water Filter" -> filter)
    best = None                         # (end position, length, type)
    for name, pat in _TYPE_PATTERNS:
        for m in pat.finditer(first_phrase):
            cand = (m.end(), len(name), name)
            if best is None or cand > best:
                best = cand
    if best:
        return best[2]
    # 2) otherwise the head noun of the first phrase that has a product word. A phrase that starts with
    #    "for", "compatible" or "designed for" and ends in a device ("Designed for Apple Watch") names what
    #    the product fits, not what it is, so it is skipped unless nothing else is found.
    fits_device = None
    for m in _PHRASE.finditer(t):
        phrase, after_marker = m.group("phrase"), bool(m.group("marker"))
        best = None                     # (end position, length, type): the phrase's head noun
        for name, pat in _TYPE_PATTERNS:
            for hit in pat.finditer(phrase):
                cand = (hit.end(), len(name), name)
                if best is None or cand > best:
                    best = cand
        if best and not (after_marker and best[2] in DEVICE_TYPES):
            return best[2]
        if best and fits_device is None:
            fits_device = best
    best = fits_device
    if best:
        return best[2]
    if re.search(r"\b(?:bike|bicycle|cycling)s?\b", t):
        return "bike accessory"
    return TYPE_FALLBACK[category]


_COLOR_PATTERNS = sorted(COLORS, key=len, reverse=True)
_COLOR_RE = re.compile(r"\b(" + "|".join(re.escape(c) for c in _COLOR_PATTERNS) + r")\b")


def colour(title: str, brand: str, category: str) -> str:
    if category in NO_COLOR_CATEGORIES:
        return "Unknown"
    t = title.lower()
    if brand != "Unbranded" and t.startswith(brand.lower()):
        t = t[len(brand):]                                    # "Black Diamond" is a brand, not a colour
    m = _COLOR_RE.search(t)
    return COLORS[m.group(1)] if m else "Unknown"


def gender(title: str, category: str) -> str:
    """The title wins over the category: 'Calypso Men's Watch' in Women's Watches is a men's watch."""
    if category in NO_GENDER_CATEGORIES:
        return "any"
    t = title.lower()
    if "unisex" in t:
        return "unisex"
    w, m = bool(re.search(WOMEN_WORDS, t)), bool(re.search(MEN_WORDS, t))
    if w and m:
        return "unisex"
    if w:
        return "women"
    if m:
        return "men"
    if category.startswith("Men's"):
        return "men"
    if category.startswith("Women's"):
        return "women"
    return "any"            # not aimed at a gender (headphones, kitchen items ...)


def percentile_in_category(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("category")[col].rank(pct=True)


def describe(row) -> str:
    """A short description written from the product's own data (the dataset has none)."""
    who = {"men": "Men's ", "women": "Women's ", "unisex": "Unisex "}.get(row["gender"], "")
    head = f"{who}{row['product_type']}"
    if row["brand"] != "Unbranded":
        head += f" by {row['brand']}"
    if row["color"] != "Unknown":
        head += f" in {row['color'].lower()}"
    parts = [head[0].upper() + head[1:] + f". Category: {row['category']}."]
    price = f"Priced at ${row['price']:,.2f}"
    if row["discount_pct"] >= 5:
        price += f", {row['discount_pct']:.0f}% off the list price"
    parts.append(price + ".")
    if row["reviews"] > 0:
        parts.append(f"Rated {row['stars']:.1f} out of 5 from {row['reviews']:,} reviews.")
    elif row["stars"] > 0:
        parts.append(f"Rated {row['stars']:.1f} out of 5.")
    else:
        parts.append("Not yet rated.")
    if row["is_best_seller"]:
        parts.append("Amazon best seller.")
    if row["bought_last_month"] > 0:
        parts.append(f"{row['bought_last_month']:,}+ bought in the past month.")
    return " ".join(parts)


def main():
    log = []
    print("Loading raw data ...")
    raw = load_raw()
    pool = clean(raw, log)

    print("Learning brands ...")
    brand_table = learn_brands(pool["title"])
    find_brand = make_brand_finder(brand_table)

    print("Sampling ...")
    sample = pool.groupby("category_name").sample(n=PER_CATEGORY, random_state=SEED)
    log.append({"step": f"random sample of {PER_CATEGORY} per category", "rows_before": len(pool),
                "rows_after": len(sample), "rows_removed": len(pool) - len(sample),
                "reason": "keeps the index small enough for sub-30 ms search on a laptop"})

    df = pd.DataFrame({
        "asin": sample["asin"].values,
        "title": sample["title"].values,
        "category": sample["category_name"].replace(DISPLAY_NAMES).values,
        "price": sample["price"].round(2).values,
        "list_price": sample["listPrice"].round(2).values,
        "stars": sample["stars"].values,
        "reviews": sample["reviews"].astype(int).values,
        "bought_last_month": sample["boughtInLastMonth"].astype(int).values,
        "is_best_seller": sample["isBestSeller"].astype(bool).values,
        "product_url": sample["productURL"].values,
        "image_url": sample["imgUrl"].values,
    })
    df["department"] = df["category"].map({DISPLAY_NAMES.get(c, c): d for c, d in CATEGORY_DEPARTMENT.items()})
    df["brand"] = df["title"].apply(find_brand)
    df["product_type"] = [product_type(t, c) for t, c in zip(df["title"], df["category"])]
    df["color"] = [colour(t, b, c) for t, b, c in zip(df["title"], df["brand"], df["category"])]
    df["gender"] = [gender(t, c) for t, c in zip(df["title"], df["category"])]
    df.loc[df["list_price"] <= 0, "list_price"] = df["price"]
    df["list_price"] = df[["list_price", "price"]].max(axis=1)
    df["discount_pct"] = ((df["list_price"] - df["price"]) / df["list_price"] * 100).round(1)

    # Popularity score (0-1), ranked within the category so cheap and expensive categories compare fairly:
    # 50% units bought last month, 30% number of reviews, 20% star rating.
    df["popularity"] = (0.5 * percentile_in_category(df, "bought_last_month")
                        + 0.3 * percentile_in_category(df, "reviews")
                        + 0.2 * df["stars"].fillna(0) / 5).round(3)

    rng = np.random.default_rng(SEED)
    df["in_stock"] = (rng.random(len(df)) < IN_STOCK_RATE).astype(int)   # SIMULATED
    df["description"] = df.apply(describe, axis=1)

    df = df.sort_values(["department", "category", "asin"]).reset_index(drop=True)
    df.insert(0, "product_id", [f"P{i:05d}" for i in range(1, len(df) + 1)])
    columns = ["product_id", "asin", "title", "description", "category", "department", "brand",
               "product_type", "color", "gender", "price", "list_price", "discount_pct", "stars",
               "reviews", "bought_last_month", "is_best_seller", "popularity", "in_stock",
               "product_url", "image_url"]
    df[columns].to_csv(os.path.join(HERE, "products.csv"), index=False)
    pd.DataFrame(log).to_csv(os.path.join(HERE, "catalog_cleaning_log.csv"), index=False)
    brand_table.to_csv(os.path.join(HERE, "brand_vocabulary.csv"), index=False)

    print(pd.DataFrame(log)[["step", "rows_before", "rows_after", "rows_removed"]].to_string(index=False))
    print(f"\nCatalog: {len(df):,} products, {df['category'].nunique()} categories")
    print(f"Brand found: {(df['brand'] != 'Unbranded').mean():.0%} | colour found: "
          f"{(df['color'] != 'Unknown').mean():.0%} | learned brands: {len(brand_table):,}")


if __name__ == "__main__":
    main()
