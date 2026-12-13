"""End-to-end behaviour of SearchEngine.search."""
import pytest

RESPONSE_KEYS = {"normalized_query", "corrected_query", "corrections", "intent", "intent_confidence",
                 "intent_source", "constraints", "relaxed_constraints", "recovery_applied", "recovery_steps",
                 "zero_result_reason", "redirect", "result_count", "products"}


def test_response_shape(engine):
    r = engine.search("running shoes", top_k=5)
    assert RESPONSE_KEYS <= set(r)
    assert 0 < r["result_count"] <= 5 == len(r["products"]) or r["result_count"] == len(r["products"])
    p = r["products"][0]
    assert {"product_id", "title", "price", "in_stock", "relevance", "score"} <= set(p)


@pytest.mark.parametrize("top_k", [1, 3, 10])
def test_top_k_is_respected(engine, top_k):
    assert len(engine.search("shoes", top_k=top_k)["products"]) <= top_k


def test_results_sorted_by_score(engine):
    scores = [p["score"] for p in engine.search("laptop", top_k=10)["products"]]
    assert scores == sorted(scores, reverse=True)


def test_hard_filters_are_applied(engine):
    r = engine.search("nike shoes under 3000", top_k=10)
    assert r["products"] and not r["relaxed_constraints"]
    for p in r["products"]:
        assert p["brand"].lower() == "nike"
        assert p["price"] <= 3000


def test_typo_query_finds_the_product(engine):
    r = engine.search("nik shose under 3000", top_k=5)
    assert r["corrections"] and r["products"]
    assert all("nike" in p["title"].lower() and "shoes" in p["title"].lower() for p in r["products"])


def test_glued_query_is_recovered(engine):
    r = engine.search("nikemen", top_k=5)
    assert r["products"] and all(p["brand"] == "Nike" for p in r["products"])


def test_impossible_price_is_relaxed_not_empty(engine):
    r = engine.search("nike shoes under 10", top_k=5)
    assert r["products"], "should relax the price filter instead of returning nothing"
    assert "price" in " ".join(r["relaxed_constraints"])
    assert all(p["brand"] == "Nike" for p in r["products"])


@pytest.mark.parametrize("query", ["washing machine 9kg", "drone with 8k camera", "ps7 console"])
def test_out_of_catalog_returns_honest_empty_page(engine, query):
    r = engine.search(query)
    assert r["result_count"] == 0
    assert r["zero_result_reason"] == "out_of_catalog"


def test_service_query_returns_redirect_without_products(engine):
    r = engine.search("track my order")
    assert r["redirect"] == "/help/orders"
    assert r["result_count"] == 0 and r["zero_result_reason"] == "service_query"


def test_semantic_match_without_keyword_overlap(engine):
    r = engine.search("jogging shoes", top_k=5)
    assert r["products"]
    assert all("shoes" in p["title"].lower() or "sneakers" in p["title"].lower() for p in r["products"])


def test_head_noun_rule(engine):
    """'electric scooter' must not match 'Electric Kettle' just because of the shared word."""
    titles = [p["title"].lower() for p in engine.search("electric scooter")["products"]]
    assert not any("kettle" in t for t in titles)


def test_empty_and_noise_queries_do_not_crash(engine):
    for q in ["", "   ", "!!!", "a", "1234567"]:
        r = engine.search(q)
        assert isinstance(r["products"], list)
