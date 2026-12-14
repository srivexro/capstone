"""Query understanding: normalization, spelling correction, constraint extraction, intent routing."""
import pytest

from app.search_engine import normalize_text


# ----------------------------------------------------------------------------- normalization (no index)
@pytest.mark.parametrize("raw, expected", [
    ("LEGO Sets", "lego sets"),
    ("  red   t-shirt!! ", "red t shirt"),      # hyphens split, like the catalog text
    ("Women's Sandals", "womens sandals"),       # possessive kept as one word
    ("Women\u2019s sandals", "womens sandals"),  # curly apostrophe from a phone keyboard
    ("Fj\u00e4llr\u00e4ven backpack", "fjallraven backpack"),   # accents folded
    ("headphones under50", "headphones under 50"),
    (None, ""),
])
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


# ----------------------------------------------------------------------------- spelling
@pytest.mark.parametrize("query, expected", [
    ("wathc", "watch"),
    ("sandlas", "sandals"),
    ("bakcpack", "backpack"),                  # transposed letters
    ("headphnes", "headphones"),               # a typo that also occurs in one seller title
    ("lgo", "lego"),
    ("runningshoes", "running shoes"),         # word segmentation
    ("jblheadphones", "jbl headphones"),       # brand glued to the next word
    ("oxogoodgrips peeler", "oxo good grips peeler"),   # multi-word brand typed without spaces
    ("wath", "watch"),                         # not "with": a typo is never meant as a filler word
    ("tte bag", "tote bag"),                   # not "the bag"
    ("wite socks", "white socks"),
    ("belt under 20 dolllars", "belt under 20 dollars"),   # query words such as "dollars" are still corrected
])
def test_corrects_typos_and_glued_words(engine, query, expected):
    assert engine.correct_query(query)[0] == expected


@pytest.mark.parametrize("word", ["guitar", "mower", "kayak", "treadmill", "card", "drone"])
def test_does_not_correct_real_words(engine, word):
    """Real words the catalog doesn't contain must survive, so they can be logged as demand
    instead of being 'corrected' into an unrelated product."""
    corrected, changes = engine.correct_query(word)
    assert corrected == word, changes


def test_typo_test_set_accuracy(engine):
    import pandas as pd
    from tests.conftest import DATA_DIR
    t = pd.read_csv(f"{DATA_DIR}/typo_test_set.csv")
    pred = t["misspelled"].map(lambda w: engine.correct_query(w)[0])
    acc = (pred == t["correct"].map(lambda w: engine.correct_query(w)[0])).mean()
    assert acc >= 0.93, f"typo accuracy dropped to {acc:.1%}"


# ----------------------------------------------------------------------------- constraints
@pytest.mark.parametrize("query, expected", [
    ("lego under 30", {"brand": "lego", "price_max": 30}),
    ("headphones between 20 and 50", {"price_min": 20, "price_max": 50}),
    ("headphones under $40", {"price_max": 40}),
    ("nike socks", {"brand": "nike"}),
    ("black backpack for men", {"color": "black", "gender": "men"}),
    ("rose gold watch", {"color": "rose gold"}),           # two-word colour
    ("gray hoodie", {"color": "grey"}),                    # US spelling -> catalog spelling
    ("womens sandals under 40", {"gender": "women", "price_max": 40}),
    ("headphones between 50 and 20", {"price_min": 20, "price_max": 50}),   # reversed range
    ("black black backpack", {"color": "black"}),          # a colour typed twice
])
def test_extracts_constraints(engine, query, expected):
    got = engine.parse(query).constraints.as_dict()
    assert set(got) == set(expected), got
    for k, v in expected.items():
        if isinstance(v, (int, float)):
            assert float(got[k]) == v, got
        else:
            assert str(got[k]).lower() == v, got


def test_filter_words_are_not_embedded(engine):
    pq = engine.parse("jbl wireless earbuds under 50")
    assert "jbl" not in pq.core_tokens and "50" not in pq.core_tokens
    assert "earbuds" in pq.core_tokens


def test_common_word_brand_is_not_a_filter(engine):
    """A learned "brand" that is mostly an ordinary title word is not used as a brand filter: in
    "womens sandals", "womens" is a gender, not the brand "Women"."""
    assert "women" in engine.brand_canonical and "women" not in engine.detectable_brands
    assert engine.parse("womens sandals").constraints.brand is None
    assert {"lego", "jbl", "nike"} <= set(engine.detectable_brands)


# ----------------------------------------------------------------------------- intent routing
@pytest.mark.parametrize("query, route", [
    ("track my order", "/help/orders"),
    ("return policy", "/help/returns"),
    ("refund status", "/help/refunds"),
    ("gift card balance", "/help/payments"),
    ("shipping cost", "/help/delivery"),
])
def test_service_questions_are_routed(engine, query, route):
    pq = engine.parse(query)
    assert pq.route == route and pq.intent == "non_product_service_query"


@pytest.mark.parametrize("query", ["black backpack for men", "gift card holder", "phone case",
                                   "shipping box", "card holder wallet"])
def test_product_queries_are_not_routed(engine, query):
    assert engine.parse(query).route is None


@pytest.mark.parametrize("query, intent", [
    ("running shoes", "product_search"),
    ("lego", "brand_search"),
    ("black backpack", "attribute_search"),
    ("headphones under 50", "price_filter"),
])
def test_intent_labels(engine, query, intent):
    assert engine.parse(query).intent == intent
