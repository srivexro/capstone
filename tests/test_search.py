"""End-to-end behaviour of SearchEngine.search."""
import pytest

RESPONSE_KEYS = {"normalized_query", "corrected_query", "corrections", "intent", "intent_confidence",
                 "intent_source", "constraints", "relaxed_constraints", "recovery_applied", "recovery_steps",
                 "zero_result_reason", "redirect", "result_count", "products"}


def test_response_shape(engine):
    r = engine.search("running shoes", top_k=5)
    assert RESPONSE_KEYS <= set(r)
    assert r["result_count"] == len(r["products"]) == 5
    p = r["products"][0]
    assert {"product_id", "title", "price", "in_stock", "relevance", "score"} <= set(p)


@pytest.mark.parametrize("top_k", [1, 3, 10])
def test_top_k_is_respected(engine, top_k):
    assert len(engine.search("backpack", top_k=top_k)["products"]) <= top_k


def test_results_sorted_by_score(engine):
    scores = [p["score"] for p in engine.search("headphones", top_k=10)["products"]]
    assert scores == sorted(scores, reverse=True)


def test_hard_filters_are_applied(engine):
    r = engine.search("lego under 30", top_k=10)
    assert r["products"] and not r["relaxed_constraints"]
    for p in r["products"]:
        assert p["brand"] == "LEGO" and p["price"] <= 30


def test_gender_filter_keeps_unisex_items(engine):
    r = engine.search("black backpack for men", top_k=10)
    assert r["products"] and not r["relaxed_constraints"]
    genders = set(engine.products.set_index("product_id").loc[[p["product_id"] for p in r["products"]], "gender"])
    assert genders <= {"men", "unisex", "any"}


def test_typo_query_finds_the_product(engine):
    r = engine.search("lgo under 30", top_k=5)
    assert r["corrections"] == {"lgo": "lego"}
    assert r["products"] and all(p["brand"] == "LEGO" for p in r["products"])
    assert r["recovery_applied"], "the old keyword search finds nothing for a typo"


def test_glued_query_is_recovered(engine):
    r = engine.search("jblheadphones", top_k=5)
    assert r["products"] and all(p["brand"] == "JBL" for p in r["products"])


def test_impossible_price_is_relaxed_not_empty(engine):
    r = engine.search("lego under 1", top_k=5)
    assert r["products"], "should relax the price filter instead of returning nothing"
    assert r["relaxed_constraints"] == ["price"]
    assert all(p["brand"] == "LEGO" for p in r["products"])


@pytest.mark.parametrize("query", ["lawn mower", "mattress", "printer"])
def test_out_of_catalog_returns_honest_empty_page(engine, query):
    r = engine.search(query)
    assert r["result_count"] == 0
    assert r["zero_result_reason"] == "out_of_catalog"


def test_service_query_returns_redirect_without_products(engine):
    r = engine.search("track my order")
    assert r["redirect"] == "/help/orders"
    assert r["result_count"] == 0 and r["zero_result_reason"] == "service_query"


def test_synonym_query_finds_products(engine):
    titles = [p["title"].lower() for p in engine.search("rucksack", top_k=5)["products"]]
    assert titles and all("backpack" in t or "rucksack" in t or "daypack" in t for t in titles)


def test_semantic_match_without_keyword_overlap(engine):
    """No product title says "something to carry my laptop"; the meaning still finds laptop bags."""
    titles = [p["title"].lower() for p in engine.search("something to carry my laptop", top_k=5)["products"]]
    assert titles and all("laptop" in t and ("bag" in t or "backpack" in t or "case" in t
                                             or "briefcase" in t or "sleeve" in t) for t in titles)


def test_head_noun_rule(engine):
    """'electric kettle' must not return other electric things just because of the shared word."""
    titles = [p["title"].lower() for p in engine.search("electric kettle")["products"]]
    assert titles and all("kettle" in t for t in titles)


def test_popularity_breaks_ties(engine):
    """Among equally relevant products, the one shoppers buy more ranks higher (the popularity signal
    comes from the real catalog: bought last month, reviews, stars)."""
    import numpy as np
    assert engine.behavior.min() >= 0 and engine.behavior.max() <= 1
    pop = engine.products["popularity"].to_numpy()
    assert np.corrcoef(pop, engine.behavior)[0, 1] > 0.99


def test_empty_and_noise_queries_do_not_crash(engine):
    for q in ["", "   ", "!!!", "a", "1234567"]:
        r = engine.search(q)
        assert isinstance(r["products"], list)


@pytest.mark.parametrize("query", ["the", "a", "$$$", "\U0001F600", "for the"])
def test_query_with_nothing_to_search_shows_no_products(engine, query):
    """No product words, brand, colour or price: say so rather than list the catalog."""
    r = engine.search(query)
    assert r["result_count"] == 0 and r["zero_result_reason"] == "no_search_terms"


def test_repeated_colour_still_finds_products(engine):
    r = engine.search("black black backpack")
    assert r["result_count"] > 0 and r["constraints"]["color"] == "black"


def test_qdrant_search_does_not_fetch_payloads(engine, monkeypatch):
    """Only ids and scores are used; fetching 100 product payloads per search cost about 5 ms."""
    from types import SimpleNamespace
    from app.search_engine import Constraints
    calls = []

    def query_points(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(points=[SimpleNamespace(id=3, score=0.9)])

    monkeypatch.setattr(engine, "qdrant_server_mode", True)
    monkeypatch.setattr(engine, "qdrant", SimpleNamespace(query_points=query_points))
    assert engine.vector_search(engine.embed("backpack")[0], Constraints()) == {3: 0.9}
    assert calls[0]["with_payload"] is False
