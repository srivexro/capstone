"""Query understanding: normalization, spelling correction, constraint extraction, intent routing."""
import pytest

from app.search_engine import normalize_text


# ----------------------------------------------------------------------------- normalization (no index)
@pytest.mark.parametrize("raw, expected", [
    ("Nike SHOES", "nike shoes"),
    ("  red   t-shirt!! ", "red t shirt"),      # hyphens split, like the catalog text
    ("under3000", "under 3000"),
    ("audio under11244", "audio under 11244"),
    (None, ""),
])
def test_normalize_text(raw, expected):
    assert normalize_text(raw) == expected


# ----------------------------------------------------------------------------- spelling
@pytest.mark.parametrize("query, expected", [
    ("nik shose", "nike shoes"),
    ("laptot", "laptop"),
    ("nikemen", "nike men"),               # brand glued to the next word
    ("metroosandals", "metro sandals"),    # word segmentation
    ("pondsdskincare", "ponds skincare"),
])
def test_corrects_typos_and_glued_words(engine, query, expected):
    assert engine.correct_query(query)[0] == expected


@pytest.mark.parametrize("word", ["saree", "drone", "washing", "iphone", "card", "graphics card"])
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
    acc = (pred == t["correct"].map(normalize_text)).mean()
    assert acc >= 0.95, f"typo accuracy dropped to {acc:.1%}"


# ----------------------------------------------------------------------------- constraints
@pytest.mark.parametrize("query, expected", [
    ("nike shoes under 3000", {"brand": "nike", "price_max": 3000}),
    ("phone under 3k", {"price_max": 3000}),
    ("phone between 10k and 20k", {"price_min": 10000, "price_max": 20000}),
    ("black backpack for men", {"color": "black", "gender": "men"}),
    ("iphone", {"brand": "apple"}),
])
def test_extracts_constraints(engine, query, expected):
    got = engine.parse(query).constraints.as_dict()
    for k, v in expected.items():
        if isinstance(v, (int, float)):
            assert float(got.get(k)) == v, got
        else:
            assert str(got.get(k)).lower() == v, got


def test_filter_words_are_not_embedded(engine):
    pq = engine.parse("nike running shoes under 3000")
    assert "nike" not in pq.core_tokens and "3000" not in pq.core_tokens
    assert "shoes" in pq.core_tokens


# ----------------------------------------------------------------------------- intent routing
@pytest.mark.parametrize("query, route", [
    ("track my order", "/help/orders"),
    ("return policy", "/help/returns"),
    ("cash on delivery available", "/help/payments"),
    ("delivery charges", "/help/delivery"),
])
def test_service_questions_are_routed(engine, query, route):
    pq = engine.parse(query)
    assert pq.route == route


@pytest.mark.parametrize("query", ["nike running shoes", "black backpack for men", "laptop under 50000"])
def test_product_queries_are_not_routed(engine, query):
    assert engine.parse(query).route is None
